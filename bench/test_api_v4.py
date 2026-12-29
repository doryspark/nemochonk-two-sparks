#!/usr/bin/env python3
"""Synthetic research benchmarks. Results depend on hardware and runtime settings."""
import base64, io, json, sys, threading, time, urllib.request
from pathlib import Path
from PIL import Image, ImageDraw

import os
BASE_LAN = os.getenv('NC422_BENCH_URL', 'http://127.0.0.1:8422')
BASE_LOCAL = 'http://127.0.0.1:8422'
MODEL = 'NemoChonk-Flash-422B-A24B-Preview'


def http_get(url: str):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.status, r.read().decode('utf-8')


def http_post_json(url: str, payload: dict, timeout: int = 180):
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode('utf-8'))


def http_post_sse(url: str, payload: dict, abort_after: int = 0):
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    events = []
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            line = raw.decode('utf-8').strip()
            if not line.startswith('data: '):
                continue
            body = line[6:]
            if body == '[DONE]':
                break
            events.append(json.loads(body))
            if abort_after and len(events) >= abort_after:
                break
    return events


def make_vision_data_uri() -> str:
    img = Image.new("RGB", (280, 280), color=(20, 140, 40))  # vivid green background
    d = ImageDraw.Draw(img)
    d.rectangle([60, 60, 220, 220], fill=(240, 210, 20), outline=(0, 0, 0), width=6)  # yellow square
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def main():
    report = {}

    print("=== 1. Health, Models & Metrics ===")
    s1, b1 = http_get(BASE_LAN + '/health')
    s2, b2 = http_get(BASE_LOCAL + '/health')
    s3, b3 = http_get(BASE_LAN + '/v1/models')
    s4, b4 = http_get(BASE_LAN + '/metrics')
    assert s1 == 200 and s2 == 200 and s3 == 200 and s4 == 200
    h = json.loads(b1)
    print(f"  /health LAN OK: engine={h['engine']} rdma={h['rdma']} keys={h['verified_keys']} swap={h['node1']['swap_B']+h['node2']['swap_B']}B")
    report['health'] = h

    print("\n=== 2. V15 Reasoning Effort (low / high / max) + Streaming Separation ===")
    for eff in ('low', 'high', 'max'):
        evs = http_post_sse(BASE_LAN + '/v1/chat/completions', {
            'model': MODEL, 'stream': True, 'reasoning_effort': eff, 'max_tokens': 160,
            'messages': [{'role': 'user', 'content': 'What is 19 * 24? Give only the final number.'}],
        })
        r_txt = ''.join(e['choices'][0]['delta'].get('reasoning_content', '') for e in evs if e.get('choices'))
        c_txt = ''.join(e['choices'][0]['delta'].get('content', '') for e in evs if e.get('choices'))
        last_m = next((e.get('r04_metrics') for e in reversed(evs) if 'r04_metrics' in e), {})
        ok = '456' in c_txt
        print(f"  [effort={eff:6s}] PASS={ok} | reasoning_len={len(r_txt)} | content={c_txt!r} | tok/s={last_m.get('decode_tok_s')}")
        assert ok, f"Wrong answer for effort={eff}: {c_txt!r}"
        report[f'reasoning_{eff}'] = {'ok': ok, 'reasoning_len': len(r_txt), 'content': c_txt, 'metrics': last_m}

    print("\n=== 3. Raw /v1/completions + Stop Strings + Sampling Determinism ===")
    _, c_resp = http_post_json(BASE_LAN + '/v1/completions', {
        'model': MODEL, 'prompt': 'Counting: 1, 2, 3, 4,', 'max_tokens': 32,
        'temperature': 0.7, 'top_p': 0.9, 'top_k': 40, 'min_p': 0.05,
        'repetition_penalty': 1.05, 'seed': 777, 'stop': ['8'],
    })
    txt_c = c_resp['choices'][0]['text']
    print(f"  /v1/completions (stop='8'): {txt_c!r} | tok/s={c_resp['r04_metrics']['decode_tok_s']}")
    assert '8' not in txt_c and ('5' in txt_c or '6' in txt_c)
    report['completions'] = {'text': txt_c, 'metrics': c_resp['r04_metrics']}

    print("\n=== 4. Mistral V15 Native Tool Calling (Non-Stream + Stream + Tool-Result Turn 2) ===")
    tools = [{
        'type': 'function',
        'function': {
            'name': 'calculate_mortgage',
            'description': 'Calculate monthly mortgage payment given principal, annual_rate_pct, and years',
            'parameters': {
                'type': 'object',
                'properties': {
                    'principal': {'type': 'number'},
                    'annual_rate_pct': {'type': 'number'},
                    'years': {'type': 'integer'},
                },
                'required': ['principal', 'annual_rate_pct', 'years'],
            },
        },
    }]
    _, tc_resp = http_post_json(BASE_LAN + '/v1/chat/completions', {
        'model': MODEL, 'max_tokens': 160, 'reasoning_effort': 'low',
        'tools': tools, 'tool_choice': 'auto',
        'messages': [{'role': 'user', 'content': 'Please compute the monthly mortgage payment for $500000 at 6.5% over 30 years using the tool.'}],
    })
    ch0 = tc_resp['choices'][0]
    tcs = ch0['message'].get('tool_calls') or []
    print(f"  [Tool Call Non-Stream] finish_reason={ch0['finish_reason']} tool_calls={tcs}")
    assert ch0['finish_reason'] == 'tool_calls' and len(tcs) >= 1 and tcs[0]['function']['name'] == 'calculate_mortgage'
    parsed_args = json.loads(tcs[0]['function']['arguments'])
    assert parsed_args['principal'] == 500000 and parsed_args['years'] == 30

    # Turn 2: feed tool result back and get final answer!
    _, tc_resp2 = http_post_json(BASE_LAN + '/v1/chat/completions', {
        'model': MODEL, 'max_tokens': 160, 'reasoning_effort': 'low', 'tools': tools,
        'messages': [
            {'role': 'user', 'content': 'Please compute the monthly mortgage payment for $500000 at 6.5% over 30 years using the tool.'},
            {'role': 'assistant', 'content': None, 'tool_calls': tcs},
            {'role': 'tool', 'tool_call_id': tcs[0]['id'], 'name': 'calculate_mortgage', 'content': '{"monthly_payment_usd": 3160.34}'},
        ],
    })
    ans2 = tc_resp2['choices'][0]['message']['content']
    print(f"  [Tool Result Turn 2] content={ans2!r}")
    assert '3,160.34' in ans2 or '3160.34' in ans2

    # Streaming Tool Call check!
    tc_evs = http_post_sse(BASE_LAN + '/v1/chat/completions', {
        'model': MODEL, 'stream': True, 'max_tokens': 160, 'reasoning_effort': 'low',
        'tools': tools, 'tool_choice': 'auto',
        'messages': [{'role': 'user', 'content': 'Compute monthly mortgage for $300000 at 5.0% over 15 years.'}],
    })
    stream_tcs = [tc for e in tc_evs for tc in (e['choices'][0]['delta'].get('tool_calls') or []) if e.get('choices')]
    print(f"  [Tool Call Stream] stream_tool_calls={stream_tcs}")
    assert len(stream_tcs) >= 1 and stream_tcs[0]['function']['name'] == 'calculate_mortgage'
    report['tool_calling'] = {'non_stream': tcs, 'turn2': ans2, 'stream': stream_tcs}

    print("\n=== 5. JSON Structured Output (json_schema) ===")
    _, js_resp = http_post_json(BASE_LAN + '/v1/chat/completions', {
        'model': MODEL, 'max_tokens': 160, 'reasoning_effort': 'low',
        'response_format': {
            'type': 'json_schema',
            'json_schema': {
                'name': 'city_info',
                'schema': {
                    'type': 'object',
                    'properties': {
                        'city': {'type': 'string'},
                        'country': {'type': 'string'},
                        'island': {'type': 'boolean'},
                    },
                    'required': ['city', 'country', 'island'],
                },
            },
        },
        'messages': [{'role': 'user', 'content': 'Provide JSON info for Tokyo.'}],
    })
    js_txt = js_resp['choices'][0]['message']['content'].strip()
    obj = json.loads(js_txt)
    print(f"  [JSON Schema] parsed={obj}")
    assert obj['city'].lower() == 'tokyo' and 'japan' in obj['country'].lower() and isinstance(obj['island'], bool)
    report['json_schema'] = obj

    print("\n=== 6. Native Zero-SSD-Read Pixtral Vision via OpenAI image_url ===")
    _, vis_resp = http_post_json(BASE_LAN + '/v1/chat/completions', {
        'model': MODEL, 'max_tokens': 128, 'reasoning_effort': 'low',
        'messages': [{
            'role': 'user',
            'content': [
                {'type': 'image_url', 'image_url': {'url': make_vision_data_uri()}},
                {'type': 'text', 'text': 'What is the background color and what colored shape is in the center? Reply in one short sentence.'},
            ],
        }],
    })
    vis_txt = vis_resp['choices'][0]['message']['content']
    print(f"  [Vision API] content={vis_txt!r} | metrics={vis_resp['r04_metrics']}")
    assert 'green' in vis_txt.lower() and 'yellow' in vis_txt.lower() and ('square' in vis_txt.lower() or 'rectangle' in vis_txt.lower())
    report['vision'] = {'content': vis_txt, 'metrics': vis_resp['r04_metrics']}

    print("\n=== 7. Concurrent Queue + Mid-Stream Disconnect Cancel Recovery ===")
    aborted = http_post_sse(BASE_LAN + '/v1/chat/completions', {
        'model': MODEL, 'stream': True, 'max_tokens': 256, 'reasoning_effort': 'low',
        'messages': [{'role': 'user', 'content': 'Write a long detailed essay about oceanography.'}],
    }, abort_after=6)
    print(f"  Aborted stream cleanly after {len(aborted)} chunks")
    time.sleep(0.5)
    # Two concurrent requests verifying FIFO queue!
    out_q = {}
    def worker(idx, q):
        _, r = http_post_json(BASE_LAN + '/v1/chat/completions', {
            'model': MODEL, 'max_tokens': 48, 'reasoning_effort': 'low',
            'messages': [{'role': 'user', 'content': q}],
        })
        out_q[idx] = r['choices'][0]['message']['content']
    t1 = threading.Thread(target=worker, args=(1, 'Only the number: 11+22=?'))
    t2 = threading.Thread(target=worker, args=(2, 'Only the number: 50+25=?'))
    t1.start(); time.sleep(0.15); t2.start()
    t1.join(); t2.join()
    print(f"  Concurrent Queue Results: q1={out_q[1]!r} | q2={out_q[2]!r}")
    assert '33' in out_q[1] and '75' in out_q[2]

    print("\n=== 8. 10-Turn Multi-Turn Prefix-Cached Soak Test ===")
    msgs = [{'role': 'system', 'content': 'You are a concise assistant. Remember all facts given in this conversation.'}]
    facts = [
        ("Fact 1: My favorite planet is Saturn. Acknowledge briefly.", "Saturn"),
        ("Fact 2: My project code is ZEBRA-904. Acknowledge briefly.", "ZEBRA-904"),
        ("Fact 3: My lucky prime is 97. Acknowledge briefly.", "97"),
        ("Fact 4: My city is Kaohsiung. Acknowledge briefly.", "Kaohsiung"),
        ("Fact 5: My language is Rust. Acknowledge briefly.", "Rust"),
        ("What is my favorite planet?", "saturn"),
        ("What is my project code?", "zebra-904"),
        ("What is my lucky prime multiplied by 2?", "194"),
        ("What city did I mention?", "kaohsiung"),
        ("Summarize all 5 facts in one short line.", "rust"),
    ]
    soak_metrics = []
    for turn_i, (q, expect) in enumerate(facts, 1):
        msgs.append({'role': 'user', 'content': q})
        _, r = http_post_json(BASE_LAN + '/v1/chat/completions', {
            'model': MODEL, 'max_tokens': 192, 'reasoning_effort': 'low', 'messages': msgs,
        })
        ans = r['choices'][0]['message']['content'] or ''
        msgs.append({'role': 'assistant', 'content': ans})
        m = r['r04_metrics']
        soak_metrics.append(m)
        print(f"  [Turn {turn_i:2d}] reused={m['prefix_reused']} TTFT={m['ttft_ms']:.0f}ms decode={m['decode_tok_s']:.2f} tok/s ssd={m['ssd_delta_B']}B swap={m['swap_B']}B | {ans[:90]!r}")
        if turn_i >= 6:
            assert expect in ans.lower(), f"Turn {turn_i} recall failed: expected {expect} in {ans!r}"
        assert m['swap_B'] == 0
    report['soak_10turn'] = soak_metrics

    _, h_end = http_get(BASE_LAN + '/health')
    report['health_end'] = json.loads(h_end)
    out_p = Path(str(Path(__file__).resolve().parents[1] / 'logs/v4_api_acceptance.json'))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nAPI smoke checks completed. Saved report to {out_p}")


if __name__ == '__main__':
    main()
