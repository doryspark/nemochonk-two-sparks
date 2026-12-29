#!/usr/bin/env python3
"""Synthetic research benchmarks. Results depend on hardware and runtime settings."""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'control'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'bench'))
import spark
from bench_v4 import LocalV15Tok, run_req
from run_client import rpc_stream

PARAGRAPHS = [
    "In distributed systems engineering, consensus protocols balance fault tolerance, tail latency, and throughput across heterogeneous clusters. Modern datacenter interconnects leverage remote direct memory access to bypass kernel networking stacks, shrinking message latencies from hundreds of microseconds down to single-digit microseconds while maintaining full line-rate bandwidth.",
    "Computational fluid dynamics simulations of coastal tidal currents require adaptive mesh refinement near bathymetric ridges. Researchers combine spectral element methods with implicit time-stepping schemes so numerical stability holds across both deep oceanic basins and narrow estuarine channels.",
    "Botanical surveys across montane cloud forests reveal strong elevational gradients in epiphyte diversity. Persistent mist interception contributes nearly forty percent of dry-season hydrological input, sustaining bryophyte mats that host specialized arthropod communities.",
    "Historical cartographers of the sixteenth century progressively reconciled portolan compass bearings with astronomical latitude measurements. Copperplate engraving enabled rapid revision of coastal outlines as hydrographic expeditions returned with updated soundings and magnetic declination tables.",
    "Solid-state battery architectures seek to replace flammable organic liquid electrolytes with garnet-type oxide or sulfide ceramics. Interfacial impedance between lithium metal anodes and crystalline separators remains a primary focus of materials characterization using cryo-electron microscopy.",
    "Acoustic ecology monitoring networks deploy autonomous solar-powered recorders across subalpine meadows to track seasonal avian migration phenology. Automated spectrogram classifiers separate nocturnal flight calls from wind-induced foliage noise with high precision.",
    "Architectural acoustics in symphonic concert halls depends on early lateral reflections arriving within eighty milliseconds of the direct sound wave. Diffusive timber paneling and suspended canopy reflectors ensure uniform reverberation times across low and mid frequency bands.",
    "Precision astrometry from spaceborne interferometers measures stellar parallax angles to microarcsecond accuracy. Combining radial velocity spectroscopy with proper motion catalogs reconstructs the dynamical history of tidal streams orbiting the galactic halo.",
]


def build_niah_prompt(tok: LocalV15Tok, target_tokens: int, needle_code: str, depth_frac: float = 0.5):
    needle = f"\n\n[CRITICAL ARCHIVE ENTRY]: The verified secret launch passkey for Project Hyperion is {needle_code}. Remember this exact passkey.\n\n"
    question = "\n\nBased strictly on the archive above, what is the verified secret launch passkey for Project Hyperion? Reply with ONLY the exact passkey."

    # Pre-tokenize one block of varied paragraphs (~450 tokens) to construct exact length rapidly
    header_ids = tok.encode_chat("READ THE FOLLOWING ARCHIVE CAREFULLY:\n\n", effort='low')
    # Strip trailing [/INST] (id=4) so we can splice haystack + needle + question + [/INST]
    assert header_ids[-1] == 4, f"Unexpected chat ending: {header_ids[-5:]}"
    prefix_ids = header_ids[:-1]
    needle_ids = tok.tok.encode(needle, bos=False, eos=False)
    question_ids = tok.tok.encode(question, bos=False, eos=False) + [4]

    # Pre-encode varied indexed paragraph chunks so content isn't trivially identical
    budget = target_tokens - len(prefix_ids) - len(needle_ids) - len(question_ids)
    assert budget > 1000
    pre_budget = int(budget * depth_frac)

    hay_pre = []
    hay_post = []
    idx = 0
    while len(hay_pre) < pre_budget:
        p = f"\n[Section {idx+1:05d}] " + PARAGRAPHS[idx % len(PARAGRAPHS)]
        hay_pre.extend(tok.tok.encode(p, bos=False, eos=False))
        idx += 1
    hay_pre = hay_pre[:pre_budget]

    post_budget = budget - len(hay_pre)
    while len(hay_post) < post_budget:
        p = f"\n[Section {idx+1:05d}] " + PARAGRAPHS[idx % len(PARAGRAPHS)]
        hay_post.extend(tok.tok.encode(p, bos=False, eos=False))
        idx += 1
    hay_post = hay_post[:post_budget]

    full_ids = prefix_ids + hay_pre + needle_ids + hay_post + question_ids
    return full_ids


def run_niah_level(tok: LocalV15Tok, target_k: int, needle_code: str, test_prefix_followup: bool = False):
    target_tok = target_k * 1024
    print(f"\n==================== NIAH {target_k}K ({target_tok} tokens, needle={needle_code}) ====================")
    ids = build_niah_prompt(tok, target_tok, needle_code, depth_frac=0.52)
    arr = np.asarray(ids, dtype=np.int32)
    remote_path = f"/dev/shm/nc422_niah_{target_k}k.bin"
    spark.upload_bytes(1, remote_path, arr.tobytes())

    t0 = time.time()
    gids, pf, dn = run_req({
        'op': 'generate', 'tokens_file': remote_path, 'max_tokens': 96,
        'mtp': True, 'prefix_cache': False,
    })
    wall = time.time() - t0
    text = tok.decode(gids)
    passed = needle_code in text
    prefill_tps = len(ids) / (pf['ttft_ms'] / 1000.0)
    print(f"  [NIAH {target_k}K] PASS={passed} ✅" if passed else f"  [NIAH {target_k}K] PASS={passed} ❌")
    print(f"  prompt={len(ids)} | TTFT={pf['ttft_ms']/1000.0:.2f}s ({prefill_tps:.1f} tok/s prefill) | "
          f"decode={dn['decode_tok_s']:.2f} tok/s (mtp_acc={dn['mtp_avg_accept']:.2f}) | "
          f"cache_slots={dn['cache_slots']} kv_pages={dn['kv_pages']} | "
          f"ssd={dn['ssd_delta_B']}B swap={dn['swap_B']}B avail={[round(x,2) for x in dn['avail_GiB']]}")
    print(f"  Output: {text!r}")

    res = {
        'target_k': target_k, 'prompt_len': len(ids), 'needle': needle_code,
        'passed': passed, 'ttft_s': round(pf['ttft_ms'] / 1000.0, 2),
        'prefill_tok_s': round(prefill_tps, 1), 'decode_tok_s': round(dn['decode_tok_s'], 2),
        'mtp_avg_accept': round(dn['mtp_avg_accept'], 2),
        'cache_slots': dn['cache_slots'], 'kv_pages': dn['kv_pages'],
        'ssd_delta_B': dn['ssd_delta_B'], 'swap_B': dn['swap_B'],
        'avail_GiB': [round(x, 2) for x in dn['avail_GiB']],
        'text': text,
    }

    if test_prefix_followup:
        # Ask a second question reusing the exact same prefix via Prefix Caching!
        extra_q = tok.tok.encode("\nConfirm again: repeat ONLY the exact launch passkey for Project Hyperion.", bos=False, eos=False) + [4]
        ids2 = ids[:-1] + extra_q
        arr2 = np.asarray(ids2, dtype=np.int32)
        remote_path2 = f"/dev/shm/nc422_niah_{target_k}k_t2.bin"
        spark.upload_bytes(1, remote_path2, arr2.tobytes())
        gids2, pf2, dn2 = run_req({
            'op': 'generate', 'tokens_file': remote_path2, 'max_tokens': 96,
            'mtp': True, 'prefix_cache': True,
        })
        text2 = tok.decode(gids2)
        passed2 = needle_code in text2
        print(f"  [NIAH {target_k}K Prefix-Cache Turn 2] PASS={passed2} | reused={pf2['prefix_reused']}/{len(ids2)} tokens | "
              f"TTFT={pf2['ttft_ms']/1000.0:.2f}s (vs {pf['ttft_ms']/1000.0:.2f}s!) | decode={dn2['decode_tok_s']:.2f} tok/s | Output={text2!r}")
        res['prefix_turn2'] = {
            'passed': passed2, 'reused': pf2['prefix_reused'], 'total': len(ids2),
            'ttft_s': round(pf2['ttft_ms'] / 1000.0, 2), 'decode_tok_s': round(dn2['decode_tok_s'], 2),
            'text': text2,
        }
        spark.run_remote(1, f'rm -f {remote_path2}', check=False)

    spark.run_remote(1, f'rm -f {remote_path}', check=False)
    return res


def main():
    levels = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [32, 64, 128]
    tok = LocalV15Tok()
    codes = {32: 'ORION-3291-DELTA', 64: 'VORTEX-6407-SIGMA', 128: 'NOVA-8492-KILO', 256: 'QUASAR-2569-OMEGA'}
    out = []
    for k in levels:
        r = run_niah_level(tok, k, codes.get(k, f'CODE-{k}042-ZETA'), test_prefix_followup=(k in (32, 128, 256)))
        out.append(r)
    out_name = f"v4_niah_{'_'.join(str(x) for x in levels)}.json"
    p = Path(str(Path(__file__).resolve().parents[1] / 'logs')) / out_name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nSaved NIAH results to {p}")


if __name__ == '__main__':
    main()
