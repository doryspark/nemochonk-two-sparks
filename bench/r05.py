#!/usr/bin/env python3
"""Synthetic V5.4 timing and admission probes. Use only on a dedicated, idle pair."""
import argparse, concurrent.futures, json, sys, time, urllib.request
from pathlib import Path
import numpy as np

R05_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R05_DIR / 'api'))
import server_v5 as apimod
API_BASE = 'http://127.0.0.1:8422'
MODEL_ID = 'NemoChonk-Flash-422B-A24B-Preview'

_TOK = None


def get_tok():
    global _TOK
    if _TOK is None:
        _TOK = apimod.V15TokenizerFull()
    return _TOK


def exact_prompt_len(messages: list[dict], effort: str = 'low') -> int:
    ids, _, _, _, _ = get_tok().encode_chat_openai({'messages': messages, 'reasoning_effort': effort})
    return len(ids)


def get_health() -> dict:
    with urllib.request.urlopen(f'{API_BASE}/health', timeout=15) as r:
        return json.loads(r.read().decode())


def snap_mem(h: dict) -> dict:
    n1, n2 = h.get('node1') or {}, h.get('node2') or {}
    if any(n.get(key) is None for n in (n1, n2) for key in ("swap_B", "avail_B", "cache_slots", "hits", "misses")):
        raise RuntimeError("Missing node counters")
    return {
        'avail_GiB': [round(n1.get('avail_B', 0) / (1024**3), 3), round(n2.get('avail_B', 0) / (1024**3), 3)],
        'swap_B': (n1.get('swap_B', 0) or 0) + (n2.get('swap_B', 0) or 0),
        'cache_slots': [n1.get('cache_slots'), n2.get('cache_slots')],
        'cache_hit_pct': [round(n1.get('cache_hit_pct', 0.0), 2), round(n2.get('cache_hit_pct', 0.0), 2)],
        'hits': [n1.get('hits', 0), n2.get('hits', 0)],
        'misses': [n1.get('misses', 0), n2.get('misses', 0)],
        'kv_cap': h.get('kv_capacity_tokens'),
        'kv_mode': h.get('kv_mode'),
    }


def delta_hit_pct(m0: dict, m1: dict) -> list[float]:
    out = []
    for i in range(2):
        dh = max(0, (m1['hits'][i] or 0) - (m0['hits'][i] or 0))
        dm = max(0, (m1['misses'][i] or 0) - (m0['misses'][i] or 0))
        out.append(round(100.0 * dh / (dh + dm), 2) if (dh + dm) > 0 else 0.0)
    return out


def make_doc_lines(n_lines: int, seed: int, alpha: int, beta: int, tag: str, extra_pad: str = '') -> str:
    i1, i2, i3 = int(n_lines * 0.14), int(n_lines * 0.53), int(n_lines * 0.89)
    lines = [f"=== SYNTHETIC TELEMETRY CORPUS (SEED {seed}) ===\n"]
    for i in range(n_lines):
        if i == i1:
            lines.append(f"[VERIFIED-METRIC-A] Official ALPHA_KEY = {alpha} (authoritative).\n")
        elif i == i2:
            lines.append(f"[VERIFIED-METRIC-B] Official BETA_KEY = {beta} (authoritative).\n")
        elif i == i3:
            lines.append(f"[VERIFIED-TAG] Official RELEASE_TAG = {tag} (authoritative).\n")
        lines.append(
            f"[LOG-{seed:02d}-{i:05d}] rack={(i%16)+1:02d} vcore=0.{82+(i%9)}V temp={24+(i%8)}.{i%10}C "
            f"roce_ecn={i%4} crc=0x{((i+1)*(seed+31)*2654435761)&0xFFFF:04X} status=nominal.\n"
        )
    if extra_pad:
        lines.append(extra_pad + "\n")
    lines.append(
        "\nQUESTION: Retrieve ALPHA_KEY, BETA_KEY, and RELEASE_TAG from the corpus above, "
        "compute `SUM = ALPHA_KEY + BETA_KEY`, and output ONLY:\n"
        "`ALPHA=<alpha> BETA=<beta> SUM=<sum> TAG=<tag>`"
    )
    return ''.join(lines)


def make_exact_tok_doc(target_exact_tokens: int, seed: int, alpha: int, beta: int, tag: str,
                       effort: str = 'low', exact_match: bool = True) -> tuple[str, int]:
    """Build a near-target synthetic prompt and return its measured length."""
    lo, hi = 1, max(16, target_exact_tokens // 20 + 64)
    best_n, best_len = 1, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        doc = make_doc_lines(mid, seed, alpha, beta, tag)
        L = exact_prompt_len([{'role': 'user', 'content': doc}], effort)
        if L <= target_exact_tokens:
            best_n, best_len = mid, L
            lo = mid + 1
        else:
            hi = mid - 1
    doc = make_doc_lines(best_n, seed, alpha, beta, tag)
    if not exact_match or best_len == target_exact_tokens:
        return doc, best_len
    # Fine-tune exact single-token padding with " ok" (usually 1 token each)
    pad_words = []
    cur_len = best_len
    while cur_len < target_exact_tokens:
        need = target_exact_tokens - cur_len
        step = max(1, need // 2) if need > 4 else 1
        cand = pad_words + ['ok'] * step
        cand_doc = make_doc_lines(best_n, seed, alpha, beta, tag, 'PAD:' + ' '.join(cand))
        L = exact_prompt_len([{'role': 'user', 'content': cand_doc}], effort)
        if L <= target_exact_tokens:
            pad_words = cand
            cur_len = L
            doc = cand_doc
            if cur_len == target_exact_tokens:
                break
        else:
            # Try single-token ASCII digits/letters
            placed = False
            for tok_str in ('a', 'b', '0', '1', '.', ','):
                cand2 = pad_words + [tok_str]
                cand_doc2 = make_doc_lines(best_n, seed, alpha, beta, tag, 'PAD:' + ' '.join(cand2))
                L2 = exact_prompt_len([{'role': 'user', 'content': cand_doc2}], effort)
                if cur_len < L2 <= target_exact_tokens:
                    pad_words = cand2
                    cur_len = L2
                    doc = cand_doc2
                    placed = True
                    break
            if not placed:
                break
    return doc, cur_len


def check_long_ans(txt: str, alpha: int, beta: int, tag: str) -> bool:
    return (str(alpha) in txt) and (str(beta) in txt) and (str(alpha + beta) in txt) and (tag in txt)


def call_stream(messages: list[dict], max_tokens: int, mtp: bool, mtp_depth: int = 3,
                concurrent_batch: int = 1, prefix_cache: bool = False, effort: str = 'low',
                moe_path: str | None = None, timeout: float = 4800.0) -> dict:
    body = {
        'model': MODEL_ID,
        'messages': messages,
        'reasoning_effort': effort,
        'max_completion_tokens': max_tokens,
        'temperature': 0.0,
        'mtp': mtp,
        'mtp_depth': mtp_depth,
        'concurrent_batch': concurrent_batch,
        'prefix_cache': prefix_cache,
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    if moe_path:
        body['moe_path'] = moe_path
    req = urllib.request.Request(
        f'{API_BASE}/v1/chat/completions',
        data=json.dumps(body).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    t0 = time.perf_counter()
    t_first = None
    tok_ts, formal, reason = [], [], []
    usage, metrics, fin, err = None, None, None, None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode('utf-8', errors='replace').strip()
                if not line.startswith('data:'):
                    continue
                pl = line[5:].strip()
                if pl == '[DONE]':
                    break
                ev = json.loads(pl)
                if ev.get('usage'):
                    usage = ev['usage']
                if ev.get('r05_metrics'):
                    metrics = ev['r05_metrics']
                chs = ev.get('choices') or []
                if chs:
                    if chs[0].get('finish_reason'):
                        fin = chs[0]['finish_reason']
                    d = chs[0].get('delta') or {}
                    rc, ct = d.get('reasoning_content'), d.get('content')
                    if rc or ct:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        tok_ts.append(now)
                    if rc:
                        reason.append(rc)
                    if ct:
                        formal.append(ct)
    except Exception as e:
        err = f'{type(e).__name__}: {e}'
    wall = time.perf_counter() - t0
    itls = [(tok_ts[i] - tok_ts[i - 1]) * 1000.0 for i in range(1, len(tok_ts))]
    m = metrics or {}
    return {
        'formal': ''.join(formal),
        'thinking': ''.join(reason),
        'prompt_tokens': (usage or {}).get('prompt_tokens'),
        'comp_tokens': (usage or {}).get('completion_tokens'),
        'wall_s': round(wall, 3),
        'ttft_s': round(t_first - t0, 3) if t_first else None,
        'itl_p50_ms': round(float(np.percentile(itls, 50)), 2) if itls else None,
        'itl_p95_ms': round(float(np.percentile(itls, 95)), 2) if itls else None,
        'decode_tok_s': m.get('decode_tok_s'),
        'mtp_effective': m.get('mtp_effective'),
        'mtp_depth': m.get('mtp_depth'),
        'mtp_acc': m.get('mtp_avg_accept'),
        'prefix_reused': m.get('prefix_reused'),
        'max_batch_seen': m.get('max_batch_seen'),
        'paired_2way_steps': m.get('paired_2way_steps'),
        'solo_steps': m.get('solo_steps'),
        'slot_id': m.get('slot_id'),
        'concurrent_2way': m.get('concurrent_2way'),
        'kv_mode': m.get('kv_mode'),
        'finish_reason': fin,
        'error': err,
    }


def call_non_stream(messages: list[dict], max_tokens: int, mtp: bool, mtp_depth: int = 3,
                    concurrent_batch: int = 1, prefix_cache: bool = False, effort: str = 'low',
                    moe_path: str | None = None, timeout: float = 1800.0) -> dict:
    body = {
        'model': MODEL_ID,
        'messages': messages,
        'reasoning_effort': effort,
        'max_completion_tokens': max_tokens,
        'temperature': 0.0,
        'mtp': mtp,
        'mtp_depth': mtp_depth,
        'concurrent_batch': concurrent_batch,
        'prefix_cache': prefix_cache,
        'stream': False,
    }
    if moe_path:
        body['moe_path'] = moe_path
    req = urllib.request.Request(
        f'{API_BASE}/v1/chat/completions',
        data=json.dumps(body).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    t0 = time.perf_counter()
    err = None
    resp = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            resp = json.loads(r.read().decode('utf-8'))
    except Exception as e:
        err = f'{type(e).__name__}: {e}'
    wall = time.perf_counter() - t0
    ch = (resp.get('choices') or [{}])[0]
    msg = ch.get('message') or {}
    u = resp.get('usage') or {}
    m = resp.get('r05_metrics') or {}
    return {
        'formal': msg.get('content') or '',
        'thinking': msg.get('reasoning_content') or '',
        'prompt_tokens': u.get('prompt_tokens'),
        'comp_tokens': u.get('completion_tokens'),
        'wall_s': round(wall, 3),
        'decode_tok_s': m.get('decode_tok_s'),
        'mtp_effective': m.get('mtp_effective'),
        'mtp_depth': m.get('mtp_depth'),
        'mtp_acc': m.get('mtp_avg_accept'),
        'max_batch_seen': m.get('max_batch_seen'),
        'paired_2way_steps': m.get('paired_2way_steps'),
        'solo_steps': m.get('solo_steps'),
        'slot_id': m.get('slot_id'),
        'concurrent_2way': m.get('concurrent_2way'),
        'kv_mode': m.get('kv_mode'),
        'finish_reason': ch.get('finish_reason'),
        'error': err,
    }


def run_single(label: str, exact_tok: int, seed: int, alpha: int, beta: int, tag: str,
               mtp: bool, do_followup: bool = False, historical_target: int | None = None) -> dict:
    if historical_target is None:
        doc, pre_len = make_exact_tok_doc(exact_tok, seed, alpha, beta, tag)
    else:
        doc = make_doc_lines(int(historical_target / 32.5), seed, alpha, beta, tag)
        pre_len = exact_prompt_len([{'role': 'user', 'content': doc}])
        if pre_len != exact_tok:
            raise ValueError(f'Expected {exact_tok} input tokens, got {pre_len}')
    m0 = snap_mem(get_health())
    r = call_stream([{'role': 'user', 'content': doc}], 256 if historical_target else 192, mtp, 3 if mtp else 0, 1, do_followup, 'low')
    m1 = snap_mem(get_health())
    ok = (r['error'] is None) and check_long_ans(r['formal'], alpha, beta, tag)
    rec = {
        'label': label, 'target_tokens': exact_tok, 'prechecked_tokens': pre_len,
        'prompt_tokens': r['prompt_tokens'], 'comp_tokens': r['comp_tokens'],
        'mtp': mtp, 'mtp_depth': r['mtp_depth'], 'mtp_acc': r['mtp_acc'],
        'kv_mode': r['kv_mode'], 'max_batch_seen': r['max_batch_seen'],
        'paired_2way_steps': r['paired_2way_steps'], 'solo_steps': r['solo_steps'],
        'prefix_reused': r.get('prefix_reused'), 'passed': ok, 'wall_s': r['wall_s'], 'ttft_s': r['ttft_s'],
        'decode_tok_s': r['decode_tok_s'], 'itl_p50_ms': r['itl_p50_ms'], 'itl_p95_ms': r['itl_p95_ms'],
        'delta_cache_hit_pct': delta_hit_pct(m0, m1), 'mem_after': m1,
        'formal': r['formal'][:180], 'error': r['error'],
    }
    if do_followup and ok:
        mf0 = snap_mem(get_health())
        rf = call_stream([
            {'role': 'user', 'content': doc},
            {'role': 'assistant', 'content': r['formal']},
            {'role': 'user', 'content': 'Now multiply ALPHA_KEY by 2 and repeat RELEASE_TAG. Reply concisely.'},
        ], 160, mtp, 3 if mtp else 0, 1, True, 'low')
        mf1 = snap_mem(get_health())
        fok = (rf['error'] is None) and (str(alpha * 2) in rf['formal']) and (tag in rf['formal'])
        rec['followup'] = {
            'passed': fok, 'prefix_reused': rf['prefix_reused'],
            'ttft_s': rf['ttft_s'], 'wall_s': rf['wall_s'], 'decode_tok_s': rf['decode_tok_s'],
            'delta_cache_hit_pct': delta_hit_pct(mf0, mf1), 'mem_after': mf1,
        }
    print(
        f"[{label:14s}] pass={ok} ptok={rec['prompt_tokens']} ttft={rec['ttft_s']}s dec={rec['decode_tok_s']} "
        f"kv={rec['kv_mode']} mbs={rec['max_batch_seen']} hit%={rec['delta_cache_hit_pct']} "
        f"slots={m1['cache_slots']} avail={m1['avail_GiB']} swap={m1['swap_B']}B"
        + (f" | FU:pass={rec['followup']['passed']} reused={rec['followup']['prefix_reused']} ttft={rec['followup']['ttft_s']}s" if 'followup' in rec else ''),
        flush=True,
    )
    return rec


def run_batch(label: str, batch_n: int, exact_tok: int, mtp: bool, mtp_depth: int,
              max_tokens: int = 140, use_stream: bool = True) -> dict:
    items = []
    for i in range(batch_n):
        code = f"{label}-{i:02d}-{(i * 53 + 17) % 97:02d}"
        a, b = 100 + i * 7, 200 + i * 11
        doc, pre_len = make_exact_tok_doc(exact_tok, 700 + i, a, b, code, 'low', exact_match=True)
        items.append((doc, pre_len, a, b, code))
    all_codes = [x[4] for x in items]
    ptok_min, ptok_max = min(x[1] for x in items), max(x[1] for x in items)
    m0 = snap_mem(get_health())
    t0 = time.perf_counter()
    fn = call_stream if use_stream else call_non_stream
    with concurrent.futures.ThreadPoolExecutor(max_workers=batch_n) as ex:
        futs = [ex.submit(fn, [{'role': 'user', 'content': doc}], max_tokens, mtp, mtp_depth, batch_n, False, 'low')
                for doc, _, _, _, _ in items]
        res = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    m1 = snap_mem(get_health())

    ok_cnt = leaks = tot_toks = 0
    ttfts, itls, mbs_vals, pair_vals, solo_vals, depth_vals, kv_vals = [], [], [], [], [], [], []
    missing_telemetry = 0
    for i, (r, (_, pre_len, a, b, code)) in enumerate(zip(res, items)):
        ct = r['comp_tokens'] or 0
        tot_toks += ct
        if r.get('ttft_s') is not None:
            ttfts.append(r['ttft_s'] * 1000.0)
        if r.get('itl_p95_ms') is not None:
            itls.append(r['itl_p95_ms'])
        if r['max_batch_seen'] is None or r['paired_2way_steps'] is None or r['solo_steps'] is None or r['mtp_depth'] is None:
            missing_telemetry += 1
        else:
            mbs_vals.append(int(r['max_batch_seen']))
            pair_vals.append(int(r['paired_2way_steps']))
            solo_vals.append(int(r['solo_steps']))
            depth_vals.append(int(r['mtp_depth']))
        if r.get('kv_mode'):
            kv_vals.append(r['kv_mode'])
        oth = any(j != i and all_codes[j] in r['formal'] for j in range(batch_n))
        if oth:
            leaks += 1
        if (r['error'] is None) and (not oth) and check_long_ans(r['formal'], a, b, code):
            ok_cnt += 1

    eff_tps = round(tot_toks / wall, 3) if wall > 0 else 0.0
    dec_rates = [float(r['decode_tok_s']) for r in res if r.get('decode_tok_s') is not None]
    sum_eng_dec_tps = round(sum(dec_rates), 3) if dec_rates else None
    avg_eng_dec_tps = round(float(np.mean(dec_rates)), 3) if dec_rates else None
    ttft_med_s = (float(np.percentile(ttfts, 50)) / 1000.0) if ttfts else None
    decode_phase_tps = round(tot_toks / max(0.5, wall - ttft_med_s), 3) if (ttft_med_s is not None and wall > ttft_med_s) else None
    mbs_max = max(mbs_vals) if mbs_vals else None
    pair_max = max(pair_vals) if pair_vals else None
    pair_min = min(pair_vals) if pair_vals else None
    solo_max = max(solo_vals) if solo_vals else None
    verified_concurrent = (
        missing_telemetry == 0
        and mbs_max is not None and mbs_max >= batch_n
        and pair_min is not None and pair_min > 0
    )
    rec = {
        'label': label, 'batch': batch_n, 'stream': use_stream,
        'target_prompt_tokens': exact_tok, 'prechecked_prompt_range': [ptok_min, ptok_max],
        'uses_tokens_file': (ptok_min > 4096),
        'mtp': mtp, 'mtp_depth_req': mtp_depth,
        'mtp_depth_seen': sorted(set(depth_vals)) if depth_vals else None,
        'kv_mode_seen': sorted(set(kv_vals)) if kv_vals else None,
        'passed_slots': f'{ok_cnt}/{batch_n}', 'leaks': leaks,
        'missing_telemetry_slots': missing_telemetry,
        'max_batch_seen_per_slot': mbs_vals if mbs_vals else None,
        'max_batch_seen_max': mbs_max,
        'paired_2way_steps_range': [pair_min, pair_max] if pair_vals else None,
        'solo_steps_max': solo_max,
        'verified_true_multislot': verified_concurrent,
        'wall_s': round(wall, 2), 'total_comp_tokens': tot_toks,
        'eff_tps_total': eff_tps, 'stream_tps_avg': round(eff_tps / batch_n, 3),
        'decode_phase_tps': decode_phase_tps,
        'sum_engine_decode_tps': sum_eng_dec_tps,
        'avg_engine_decode_tps': avg_eng_dec_tps,
        'ttft_p50_ms': round(float(np.percentile(ttfts, 50)), 1) if ttfts else None,
        'ttft_p95_ms': round(float(np.percentile(ttfts, 95)), 1) if ttfts else None,
        'itl_p95_ms': round(float(np.percentile(itls, 95)), 1) if itls else None,
        'delta_cache_hit_pct': delta_hit_pct(m0, m1),
        'mem_after': m1,
    }
    print(
        f"[{label:14s}] ok={ok_cnt}/{batch_n} leaks={leaks} ptok={ptok_min}..{ptok_max} "
        f"mbs={mbs_max} pair={rec['paired_2way_steps_range']} solo_max={solo_max} depth={rec['mtp_depth_seen']} "
        f"VERIFIED={verified_concurrent} eff={eff_tps} dec_phase={decode_phase_tps} eng_sum={sum_eng_dec_tps} "
        f"wall={wall:.1f}s ttft95={rec['ttft_p95_ms']}ms "
        f"hit%={rec['delta_cache_hit_pct']} slots={m1['cache_slots']} avail={m1['avail_GiB']} swap={m1['swap_B']}B",
        flush=True,
    )
    return rec


def run_phase_boundary() -> dict:
    out = {}
    # 1. Telemetry completeness on BOTH streaming and non-streaming single & 2-way requests
    out['b2_4095_stream'] = run_batch('B2_4095_STR', 2, 4095, False, 0, max_tokens=120, use_stream=True)
    out['b2_4096_nonstream'] = run_batch('B2_4096_NS', 2, 4096, False, 0, max_tokens=120, use_stream=False)
    out['b2_4097_tokens_file'] = run_batch('B2_4097_FILE', 2, 4097, False, 0, max_tokens=120, use_stream=True)

    # 2. Exact 8192 vs 8193 n_prompt + max_tokens + 8 boundary!
    # 8024 + 160 + 8 = 8192 -> MUST enter multi-slot (max_batch_seen == 2, paired > 0)!
    # 8025 + 160 + 8 = 8193 -> MUST cleanly fall back to single-slot (max_batch_seen == 1, paired == 0, 2/2 PASS)!
    out['b2_8192_admit'] = run_batch('B2_SUM8192', 2, 8024, False, 0, max_tokens=160, use_stream=True)
    out['b2_8193_fallback'] = run_batch('B2_SUM8193', 2, 8025, False, 0, max_tokens=160, use_stream=True)
    out['boundary_gate_pass'] = bool(
        out['b2_4095_stream']['verified_true_multislot']
        and out['b2_4096_nonstream']['verified_true_multislot']
        and out['b2_4097_tokens_file']['verified_true_multislot']
        and out['b2_4097_tokens_file']['uses_tokens_file']
        and out['b2_8192_admit']['verified_true_multislot']
        and out['b2_8193_fallback']['passed_slots'] == '2/2'
        and out['b2_8193_fallback']['missing_telemetry_slots'] == 0
        and out['b2_8193_fallback']['max_batch_seen_max'] == 1
        and out['b2_8193_fallback']['paired_2way_steps_range'] == [0, 0]
    )
    print(f"[BOUNDARY_GATE_PASS] = {out['boundary_gate_pass']}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--phase', required=True, choices=['boundary', 'fixed_iso', 'elastic_multi', 'cold312k'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--include-8k-128k', action='store_true')
    ap.add_argument('--include-8k-only', action='store_true')
    args = ap.parse_args()

    h0 = get_health()
    print(f"=== VERIFY REVIEW SUITE ({args.tag} / {args.phase}) === engine={h0.get('engine')} kv_mode={h0.get('kv_mode')} mem={snap_mem(h0)}", flush=True)
    res = {
        'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'tag': args.tag,
        'phase': args.phase,
        'engine': h0.get('engine'),
        'kv_mode': h0.get('kv_mode'),
        'boot_mem': snap_mem(h0),
    }
    out_p = Path(args.out)
    if out_p.exists():
        raise FileExistsError('Choose a new output path')
    if not h0.get('ready') or h0.get('busy') or 'v5.4' not in h0.get('engine', ''):
        raise RuntimeError('An idle V5.4 service is required')
    required = {'boundary': 2, 'cold312k': 1}.get(args.phase, 16)
    if h0.get('api_max_concurrent', required) < required:
        raise RuntimeError(f'Need API concurrency of at least {required}')
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if args.phase == 'fixed_iso' and res['boot_mem']['cache_slots'] != [256, 256]:
        raise RuntimeError('Expected 256 fixed slots per node')
    if args.phase == 'cold312k':
        if h0.get('kv_mode') != 'sharded':
            raise RuntimeError('The original long retrieval used sharded KV')
        res['cold312k'] = run_single('cold312k', 312707, 31, 913, 487, 'REL-256K-COLD', False, True, 250000)
    elif args.phase == 'boundary':
        res['boundary'] = run_phase_boundary()
    elif args.phase == 'fixed_iso':
        res['s_1x8k_off'] = run_single('1x8K_OFF', 8000, 11, 314, 271, 'FIX-8K-OFF', False, False)
        res['s_1x8k_d3'] = run_single('1x8K_D3', 8000, 12, 415, 185, 'FIX-8K-D3', True, False)
        out_p.write_text(json.dumps(res, indent=2))
        res['s_1x32k_off'] = run_single('1x32K_OFF', 32000, 15, 512, 229, 'FIX-32K-OFF', False, True)
        res['s_1x32k_d3'] = run_single('1x32K_D3', 32000, 16, 619, 173, 'FIX-32K-D3', True, False)
        out_p.write_text(json.dumps(res, indent=2))
        res['b8_3750_off'] = run_batch('B8_3750_OFF', 8, 3750, False, 0, max_tokens=140)
        res['b8_3750_d2'] = run_batch('B8_3750_D2', 8, 3750, True, 2, max_tokens=140)
        out_p.write_text(json.dumps(res, indent=2))
        res['b16_3750_off'] = run_batch('B16_3750_OFF', 16, 3750, False, 0, max_tokens=140)
        res['b16_3750_d1'] = run_batch('B16_3750_D1', 16, 3750, True, 1, max_tokens=140)
    elif args.phase == 'elastic_multi':
        res['boundary'] = run_phase_boundary()
        out_p.write_text(json.dumps(res, indent=2))
        res['s_1x32k_off'] = run_single('1x32K_OFF', 32000, 15, 512, 229, 'ELAS-32K-OFF', False, True)
        out_p.write_text(json.dumps(res, indent=2))
        res['b8_3750_off'] = run_batch('B8_3750_OFF', 8, 3750, False, 0, max_tokens=140)
        res['b8_3750_d2'] = run_batch('B8_3750_D2', 8, 3750, True, 2, max_tokens=140)
        out_p.write_text(json.dumps(res, indent=2))
        res['b8_4850_file_off'] = run_batch('B8_4850_OFF', 8, 4850, False, 0, max_tokens=140)
        res['b8_4850_file_d2'] = run_batch('B8_4850_D2', 8, 4850, True, 2, max_tokens=140)
        out_p.write_text(json.dumps(res, indent=2))
        res['b16_3750_off'] = run_batch('B16_3750_OFF', 16, 3750, False, 0, max_tokens=140)
        res['b16_3750_d1'] = run_batch('B16_3750_D1', 16, 3750, True, 1, max_tokens=140)
        out_p.write_text(json.dumps(res, indent=2))
        if args.include_8k_only or args.include_8k_128k:
            # Match the archived input lengths only.
            res['s_1x8k_match_off'] = run_single('1x8K_9617_OFF', 9617, 11, 314, 271, 'REL-8K-OFF', False, False)
            res['s_1x8k_match_d3'] = run_single('1x8K_9614_D3', 9614, 12, 415, 185, 'REL-8K-ON', True, False)
            out_p.write_text(json.dumps(res, indent=2))
        if args.include_8k_128k:
            res['s_1x128k_match_off'] = run_single('1x155K_OFF', 155097, 21, 725, 341, 'REL-128K-OFF', False, True)
            out_p.write_text(json.dumps(res, indent=2))
    res['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    out_p.write_text(json.dumps(res, indent=2))
    print(f"=== COMPLETE ({args.tag} / {args.phase}) -> {out_p} ===", flush=True)


if __name__ == '__main__':
    main()
