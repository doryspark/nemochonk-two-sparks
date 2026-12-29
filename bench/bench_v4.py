#!/usr/bin/env python3
"""Synthetic research benchmarks. Results depend on hardware and runtime settings."""
import io, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'control'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'bench'))
import spark
from run_client import rpc_stream

from mistral_common.tokens.tokenizers.mistral import (
    MistralTokenizer, TokenizerVersion, Tekkenizer, InstructTokenizerV15,
    get_normalizer, get_validator, ValidationMode,
)
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.model_settings_builder import ModelSettingsBuilder
from mistral_common.tokens.tokenizers.multimodal import ImageConfig, ImageEncoder, SpecialImageIDs
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.messages import UserMessage, AssistantMessage
from mistral_common.protocol.instruct.chunk import TextChunk, ImageChunk
import mistral_common.tokens.tokenizers.image as _mc_img


def _pil_transform_image(image: Image.Image, new_size: tuple[int, int]) -> np.ndarray:
    rgb = _mc_img._convert_to_rgb(image)
    if rgb.size != new_size:
        rgb = rgb.resize(new_size, Image.Resampling.BICUBIC)
    return _mc_img.normalize(np.array(rgb, dtype=np.float32), _mc_img.DATASET_MEAN, _mc_img.DATASET_STD)


_mc_img.transform_image = _pil_transform_image


class LocalV15Tok:
    def __init__(self):
        tek = json.loads(Path(str(Path(__file__).resolve().parents[1] / 'meta/tekken.json')).read_text())
        c = tek['config']
        v = TokenizerVersion(c['version'])
        settings = tek['model_settings_builder']['reasoning_effort']
        builder = ModelSettingsBuilder.model_validate({'reasoning_effort': dict(settings, values=['high'])})
        img_cfg = ImageConfig(image_patch_size=14, max_image_size=1540, spatial_merge_size=2)
        self.tok = Tekkenizer(
            vocab=tek['vocab'], special_tokens=tek['special_tokens'], pattern=c['pattern'],
            vocab_size=c['default_vocab_size'], num_special_tokens=c['default_num_special_tokens'],
            version=v, model_settings_builder=builder, image_config=img_cfg,
        )
        img_enc = ImageEncoder(img_cfg, SpecialImageIDs(img=10, img_break=12, img_end=13))
        self.api = MistralTokenizer(
            InstructTokenizerV15(self.tok, image_encoder=img_enc),
            get_validator(v, ValidationMode.test),
            get_normalizer(v, builder),
        )

    def _patch_effort(self, ids: list[int], effort: str) -> list[int]:
        if effort != 'high' and 36 in ids and 37 in ids:
            a, b = ids.index(36), ids.index(37)
            enc = lambda m: self.tok.encode(json.dumps({'reasoning_effort': m}, sort_keys=True), bos=False, eos=False)
            if ids[a + 1:b] == enc('high'):
                ids = ids[:a + 1] + enc(effort) + ids[b:]
        return ids

    def encode_chat(self, prompt: str, effort: str = 'low') -> list[int]:
        req = ChatCompletionRequest(messages=[UserMessage(content=prompt)], reasoning_effort='high')
        return self._patch_effort(list(self.api.encode_chat_completion(req).tokens), effort)

    def encode_turns(self, messages, effort: str = 'low') -> list[int]:
        req = ChatCompletionRequest(messages=messages, reasoning_effort='high')
        return self._patch_effort(list(self.api.encode_chat_completion(req).tokens), effort)

    def decode(self, ids: list[int]) -> str:
        return self.api.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP)


def run_req(req_obj: dict):
    gen_ids = []
    prefill = None
    done = None
    for ev in rpc_stream(req_obj):
        e = ev.get('event')
        if e == 'prefill_done':
            prefill = ev
        elif e == 'token':
            gen_ids.append(ev['id'])
        elif e == 'done':
            done = ev
    return gen_ids, prefill, done


def main():
    st = next(rpc_stream({'op': 'status'}))
    print("=== V4 ENGINE STATUS ===")
    print(json.dumps(st, indent=2, ensure_ascii=False))
    if len(sys.argv) > 1 and sys.argv[1] == 'status':
        return

    tok = LocalV15Tok()
    tests = [
        ('math_low', 'Reply with one number. 3+4=?', 'low', 128),
        ('math_en', 'Answer with only the number: 17 * 23 = ?', 'low', 128),
        ('qa_a', 'What is the capital of Norway? Reply in one short sentence.', 'low', 128),
        ('qa_b', 'In one short sentence, what is the capital of France?', 'low', 128),
        ('reason_low', 'If a train travels 60 km in 45 minutes, what is its speed in km/h? Show a brief calculation.', 'low', 192),
        ('long_code', 'Write a clean, well-commented Python function that implements binary search on a sorted list and includes 3 unit test assertions.', 'low', 220),
    ]

    results = {'mtp_off': [], 'mtp_on': []}
    for name, prompt, effort, max_tok in tests:
        ids = tok.encode_chat(prompt, effort)
        print(f"\n================ {name} (prompt_len={len(ids)}, max_tokens={max_tok}) ================")
        for use_mtp in (False, True):
            tag = "MTP=ON " if use_mtp else "MTP=OFF"
            gids, pf, dn = run_req({
                'op': 'generate', 'tokens': ids, 'max_tokens': max_tok,
                'mtp': use_mtp, 'prefix_cache': False,
            })
            pr = dn['prof_ms_per_step']
            print(f"  [{tag}] TTFT={pf['ttft_ms']:.1f}ms | gen={dn['generated']} | decode={dn['decode_tok_s']:.2f} tok/s | "
                  f"acc={dn['mtp_avg_accept']:.2f} ({dn['mtp_accept_rate']*100:.1f}%) | "
                  f"hit={dn['cache_hit_pct'][0]:.1f}%/{dn['cache_hit_pct'][1]:.1f}% slots={dn['cache_slots']} | "
                  f"ssd={dn['ssd_delta_B']}B swap={dn['swap_B']}B avail={[round(x,2) for x in dn['avail_GiB']]}")
            print(f"    prof(ms/step): dense_attn={pr['dense_attn']:.1f} moe_wait={pr['moe_wait']:.1f} rdma={pr['rdma']:.1f} lm_head={pr['lm_head']:.1f} mtp={pr['mtp']:.1f}")
            text = tok.decode(gids)
            if not use_mtp:
                print(f"    Text: {text[:180]!r}")
            results['mtp_on' if use_mtp else 'mtp_off'].append({
                'name': name, 'gen_ids': gids, 'text': text, 'prefill': pf, 'done': dn,
            })

    # Test 3: Speculative Sampling (temperature=0.6, top_p=0.95, top_k=50)
    print("\n================ SAMPLING + MTP TEST (temp=0.6, top_p=0.95, top_k=50) ================")
    samp_ids = tok.encode_chat("Write a haiku about high-speed computing on two DGX Sparks.", "low")
    g_s, pf_s, dn_s = run_req({
        'op': 'generate', 'tokens': samp_ids, 'max_tokens': 128, 'mtp': True,
        'prefix_cache': False, 'temperature': 0.6, 'top_p': 0.95, 'top_k': 50, 'seed': 12345,
    })
    print(f"  [Sampling+MTP] decode={dn_s['decode_tok_s']:.2f} tok/s | acc={dn_s['mtp_avg_accept']:.2f} ({dn_s['mtp_accept_rate']*100:.1f}%) | text={tok.decode(g_s)!r}")

    # Test 4: Multi-Turn Prefix Caching Test!
    print("\n================ MULTI-TURN PREFIX CACHING TEST ================")
    t1_msgs = [UserMessage(content="Remember these three secret codes for our session: ALPHA=7391, BETA=4082, GAMMA=9517. Reply only 'Noted.'")]
    ids_t1 = tok.encode_turns(t1_msgs, "low")
    g_t1, pf_t1, dn_t1 = run_req({'op': 'generate', 'tokens': ids_t1, 'max_tokens': 64, 'mtp': True, 'prefix_cache': True})
    print(f"  [Turn 1] prompt={len(ids_t1)} reused={pf_t1['prefix_reused']} TTFT={pf_t1['ttft_ms']:.1f}ms | {tok.decode(g_t1)!r}")

    t2_msgs = t1_msgs + [
        AssistantMessage(content="Noted."),
        UserMessage(content="What is ALPHA + BETA? Show only the sum."),
    ]
    ids_t2 = tok.encode_turns(t2_msgs, "low")
    g_t2, pf_t2, dn_t2 = run_req({'op': 'generate', 'tokens': ids_t2, 'max_tokens': 96, 'mtp': True, 'prefix_cache': True})
    print(f"  [Turn 2] prompt={len(ids_t2)} reused={pf_t2['prefix_reused']} TTFT={pf_t2['ttft_ms']:.1f}ms | decode={dn_t2['decode_tok_s']:.2f} tok/s | {tok.decode(g_t2)!r}")

    # Test 5: Native CUDA Pixtral Vision
    print("\n================ NATIVE CUDA PIXTRAL VISION TEST ================")
    img = Image.new("RGB", (280, 280), color=(20, 60, 220))
    draw = ImageDraw.Draw(img)
    draw.ellipse([50, 50, 230, 230], fill=(235, 30, 30), outline=(255, 255, 255), width=6)
    draw.rectangle([92, 105, 104, 152], fill=(255, 255, 255))
    draw.rectangle([92, 140, 134, 152], fill=(255, 255, 255))
    draw.rectangle([120, 105, 132, 178], fill=(255, 255, 255))
    draw.rectangle([148, 105, 188, 117], fill=(255, 255, 255))
    draw.rectangle([176, 105, 188, 146], fill=(255, 255, 255))
    draw.rectangle([148, 136, 188, 148], fill=(255, 255, 255))
    draw.rectangle([148, 136, 160, 178], fill=(255, 255, 255))
    draw.rectangle([148, 166, 188, 178], fill=(255, 255, 255))
    vreq = ChatCompletionRequest(
        messages=[UserMessage(content=[ImageChunk(image=img), TextChunk(text="What color is the circle and what number is inside it? Answer briefly.")])],
        reasoning_effort='high',
    )
    venc = tok.api.encode_chat_completion(vreq)
    vids = tok._patch_effort(list(venc.tokens), 'low')
    img_arr = np.ascontiguousarray(venc.images[0], dtype=np.float32)  # (3, 280, 280)
    spark.upload_bytes(1, '/dev/shm/nc422_v4_img.f32', img_arr.tobytes())
    ev_res = next(rpc_stream({
        'op': 'encode_vision', 'chw_f32_path': '/dev/shm/nc422_v4_img.f32',
        'height': int(img_arr.shape[1]), 'width': int(img_arr.shape[2]),
    }))
    spark.run_remote(1, 'rm -f /dev/shm/nc422_v4_img.f32', check=False)
    print(f"  [Native CUDA Pixtral ViT]: {ev_res}")
    gv, pfv, dnv = run_req({'op': 'generate', 'tokens': vids, 'max_tokens': 120, 'mtp': False, 'use_vision': True, 'prefix_cache': False})
    print(f"  [Vision LLM] TTFT={pfv['ttft_ms']:.1f}ms | decode={dnv['decode_tok_s']:.2f} tok/s | ssd={dnv['ssd_delta_B']}B swap={dnv['swap_B']}B | {tok.decode(gv)!r}")

    out_p = Path(str(Path(__file__).resolve().parents[1] / 'logs/v4_suite.json'))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n=== V4 SUMMARY ===")
    off_tps = [r['done']['decode_tok_s'] for r in results['mtp_off']]
    on_tps = [r['done']['decode_tok_s'] for r in results['mtp_on']]
    print(f"V4 MTP=OFF decode tok/s: {[round(x,2) for x in off_tps]} (max={max(off_tps):.2f})")
    print(f"V4 MTP=ON  decode tok/s: {[round(x,2) for x in on_tps]} (max={max(on_tps):.2f})")
    print(f"Saved to {out_p}")


if __name__ == '__main__':
    main()
