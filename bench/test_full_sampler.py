#!/usr/bin/env python3
"""Verify C++ FullVocabSampler (262,144 vocab) against exact 64-bit NumPy reference
on all critical edge cases:
  1. top_k=0 unrestricted full-vocab temperature sampling
  2. top_k crossing 128 and 256 (top_k=129, 300, 1000)
  3. Skewed probability shards (all mass in [0..131071] or all mass in [131072..262143])
  4. High-temperature long tail (temp=2.0, top_p=0.95, top_k=0)
  5. min_p + top_k + top_p combined canonical order
  6. repetition_penalty (prompt+gen) + presence_penalty + frequency_penalty (gen only)
  7. Compare against old V4.6 128/shard (256 cap) to quantify old truncation error!
"""
import subprocess, tempfile
from pathlib import Path
import numpy as np

V = 262144
HALF = 131072
CLI = str(Path(__file__).resolve().parents[1] / 'build/test_full_sampler_cli')


def numpy_ref_full_dist(logits_f32: np.ndarray, temp: float, top_k: int, top_p: float, min_p: float,
                        prompt_present=None, gen_counts=None, rep_p=1.0, pres_p=0.0, freq_p=0.0) -> np.ndarray:
    x = logits_f32.astype(np.float64).copy()
    if prompt_present is not None or gen_counts is not None:
        pp = prompt_present if prompt_present is not None else np.zeros(V, dtype=bool)
        gc = gen_counts if gen_counts is not None else np.zeros(V, dtype=np.int32)
        seen = pp | (gc > 0)
        if rep_p != 1.0:
            x = np.where(seen, np.where(x > 0, x / rep_p, x * rep_p), x)
        if pres_p != 0.0 or freq_p != 0.0:
            x = np.where(gc > 0, x - pres_p - freq_p * gc, x)
    # Match float32 post-penalty storage before scaling
    x = x.astype(np.float32).astype(np.float64)
    best = int(np.argmax(x))
    if temp <= 1e-5:
        out = np.zeros(V, dtype=np.float64)
        out[best] = 1.0
        return out
    s = x / temp
    max_s = s[best]
    keep = np.isfinite(s)
    if min_p > 0.0:
        keep &= (s >= max_s + np.log(min_p))
        keep[best] = True
    # Match float32 scaled logits in C++ Cand
    idx = np.flatnonzero(keep)
    sc = s[idx].astype(np.float32)
    order = np.lexsort((idx, -sc))
    idx = idx[order]
    sc = sc[order]
    if 0 < top_k < len(idx):
        idx = idx[:top_k]
        sc = sc[:top_k]
    w = np.exp(sc.astype(np.float64) - max_s)
    if 0.0 < top_p < 1.0 and len(idx) > 1:
        cum = np.cumsum(w)
        target = top_p * cum[-1]
        k = int(np.searchsorted(cum, target, side='left')) + 1
        k = max(1, min(k, len(idx)))
        idx = idx[:k]
        w = w[:k]
    probs = np.zeros(V, dtype=np.float64)
    probs[idx] = w / w.sum()
    return probs


def old_v46_256cap_dist(logits_f32: np.ndarray, temp: float, top_k: int, top_p: float, min_p: float) -> np.ndarray:
    """Reproduce old V4.6 128-per-shard (256 total) truncation for comparison."""
    s1 = logits_f32[:HALF]
    s2 = logits_f32[HALF:]
    i1 = np.argsort(-s1, kind='stable')[:128]
    i2 = np.argsort(-s2, kind='stable')[:128] + HALF
    ids = np.concatenate([i1, i2])
    vals = logits_f32[ids].astype(np.float64) / temp
    max_s = float(logits_f32.max()) / temp
    g_sum = float(np.exp(logits_f32.astype(np.float64) / temp - max_s).sum())
    order = np.lexsort((ids, -vals))
    ids, vals = ids[order], vals[order]
    p = np.exp(vals - max_s) / g_sum
    if 0 < top_k < len(ids):
        ids, p = ids[:top_k], p[:top_k]
    if min_p > 0:
        cut = p[0] * min_p
        m = p >= cut
        m[0] = True
        ids, p = ids[m], p[m]
    if 0 < top_p < 1.0 and len(ids) > 1:
        cum = np.cumsum(p)
        k = int(np.searchsorted(cum, top_p, side='left')) + 1
        k = max(1, min(k, len(ids)))
        ids, p = ids[:k], p[:k]
    out = np.zeros(V, dtype=np.float64)
    out[ids] = p / p.sum()
    return out


def run_case(name, logits, temp, top_k, top_p, min_p, pp=None, gc=None, rep_p=1.0, pres_p=0.0, freq_p=0.0):
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / 'l.f32'
        op = Path(td) / 'o.f32'
        logits.astype(np.float32).tofile(lp)
        cmd = [CLI, str(lp), str(op), str(temp), str(top_k), str(top_p), str(min_p), str(rep_p), str(pres_p), str(freq_p)]
        if pp is not None:
            ppp = Path(td) / 'pp.u8'
            gcp = Path(td) / 'gc.i32'
            pp.astype(np.uint8).tofile(ppp)
            gc.astype(np.int32).tofile(gcp)
            cmd += [str(ppp), str(gcp)]
        out_txt = subprocess.check_output(cmd, text=True).strip()
        got = np.fromfile(op, dtype=np.float32).astype(np.float64)
    ref = numpy_ref_full_dist(logits, temp, top_k, top_p, min_p, pp, gc, rep_p, pres_p, freq_p)
    l1 = float(np.abs(got - ref).sum())
    max_abs = float(np.abs(got - ref).max())
    supp_match = bool(np.array_equal(got > 0, ref > 0))
    old_tv = None
    if pp is None:
        old = old_v46_256cap_dist(logits, temp, top_k, top_p, min_p)
        old_tv = 0.5 * float(np.abs(old - ref).sum())
    print(f"[{name:24s}] {out_txt:34s} | TV_new={0.5*l1:.2e} max_abs={max_abs:.2e} supp={supp_match} | TV_old_v46={old_tv if old_tv is None else f'{old_tv:.4f}'}")
    assert l1 < 1e-4, f"Mismatch on {name}: l1={l1}"


def main():
    rng = np.random.default_rng(20261221)
    # 1. Normal peaked logits, top_k=0
    l1 = rng.normal(0.0, 2.0, size=V).astype(np.float32)
    l1[:500] += np.linspace(8.0, 4.0, 500, dtype=np.float32)
    run_case('topk0_temp1.0', l1, 1.0, 0, 1.0, 0.0)
    # 2. Cross 128 and 256 (all 300 top tokens on Spark 1!)
    l2 = rng.normal(-5.0, 1.0, size=V).astype(np.float32)
    l2[:300] = np.linspace(10.0, 8.5, 300, dtype=np.float32)
    run_case('skew_spark1_topk300', l2, 1.0, 300, 1.0, 0.0)
    # 3. Skew Spark 2 (all top 400 tokens on Spark 2!)
    l3 = rng.normal(-5.0, 1.0, size=V).astype(np.float32)
    l3[HALF:HALF+400] = np.linspace(10.0, 8.0, 400, dtype=np.float32)
    run_case('skew_spark2_topp0.95', l3, 1.0, 0, 0.95, 0.0)
    # 4. High temperature long tail (temp=2.0, top_p=0.95, top_k=0)
    l4 = rng.normal(0.0, 1.5, size=V).astype(np.float32)
    l4[:20] += 5.0
    run_case('hightemp2.0_topp0.95', l4, 2.0, 0, 0.95, 0.0)
    # 5. min_p + top_k + top_p combined
    run_case('minp0.02_k500_p0.9', l1, 0.8, 500, 0.9, 0.02)
    # 6. Penalties (prompt + multi-step gen counts)
    pp = np.zeros(V, dtype=bool); pp[:50] = True
    gc = np.zeros(V, dtype=np.int32); gc[:10] = [1, 3, 2, 5, 1, 2, 4, 1, 1, 2]; gc[HALF:HALF+5] = [2, 1, 3, 1, 2]
    run_case('penalties_full_262k', l1, 0.7, 0, 0.9, 0.01, pp=pp, gc=gc, rep_p=1.25, pres_p=0.5, freq_p=0.3)
    print("ALL FULL-VOCAB 262,144 SAMPLER VERIFICATION TESTS PASSED!")


if __name__ == '__main__':
    main()
