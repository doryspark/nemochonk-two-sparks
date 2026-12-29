#!/usr/bin/env python3
"""Independent PyTorch diagnostic for short text inputs. See docs/limitations.md."""
import hashlib, json, math, os, struct, sys
from pathlib import Path
import torch
import torch.nn.functional as F

MODEL_DIR = Path(os.environ['NC422_MODEL'])
D = 5632
BF = torch.bfloat16
F32 = torch.float32
FP8 = torch.float8_e4m3fn
MXFP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=F32,
)


class SafetensorsReader:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx = json.loads((model_dir / 'consolidated.safetensors.index.json').read_text())
        self.weight_map = idx['weight_map']
        self.headers = {}
        self.fds = {}

    def _open(self, fname: str):
        if fname not in self.fds:
            p = self.model_dir / fname
            fd = os.open(p, os.O_RDONLY)
            hlen = struct.unpack('<Q', os.pread(fd, 8, 0))[0]
            hdr = json.loads(os.pread(fd, hlen, 8))
            self.fds[fname] = (fd, 8 + hlen)
            self.headers[fname] = hdr
        return self.fds[fname], self.headers[fname]

    def _pread_all(self, fd: int, n: int, off: int) -> bytearray:
        out = bytearray(n)
        mv = memoryview(out)
        pos = 0
        while pos < n:
            chunk = os.pread(fd, min(256 << 20, n - pos), off + pos)
            assert chunk, 'unexpected EOF'
            mv[pos:pos + len(chunk)] = chunk
            pos += len(chunk)
        os.posix_fadvise(fd, off, n, os.POSIX_FADV_DONTNEED)
        return out

    def load(self, name: str, device='cuda') -> torch.Tensor:
        fname = self.weight_map[name]
        (fd, base), hdr = self._open(fname)
        meta = hdr[name]
        dt_str = meta['dtype']
        shape = meta['shape']
        s0, s1 = meta['data_offsets']
        raw = self._pread_all(fd, s1 - s0, base + s0)
        dt = {'BF16': BF, 'F32': F32, 'U8': torch.uint8}[dt_str]
        t = torch.frombuffer(raw, dtype=dt).reshape(shape)
        return t.to(device)

    def load_row(self, name: str, row_idx: int, device='cuda') -> torch.Tensor:
        fname = self.weight_map[name]
        (fd, base), hdr = self._open(fname)
        meta = hdr[name]
        dt_str = meta['dtype']
        shape = meta['shape']
        s0, _ = meta['data_offsets']
        bpe = {'BF16': 2, 'F32': 4, 'U8': 1}[dt_str]
        row_bytes = shape[1] * bpe
        raw = self._pread_all(fd, row_bytes, base + s0 + row_idx * row_bytes)
        dt = {'BF16': BF, 'F32': F32, 'U8': torch.uint8}[dt_str]
        return torch.frombuffer(raw, dtype=dt).reshape(shape[1]).to(device)

    def close(self):
        for fd, _ in self.fds.values():
            os.close(fd)
        self.fds.clear()


def wide_read_rmsnorm(wide: torch.Tensor, read_logit: torch.Tensor, norm_w: torch.Tensor) -> torch.Tensor:
    # Official wide_residual.py: factor = sigmoid(logit).to(bf16).float(), mix = sum(factor * wide).to(bf16).float()
    alpha = torch.sigmoid(read_logit.float()).to(BF).float()
    mix = (alpha[:, None] * wide.float()).sum(dim=0).to(BF).float()
    rms = torch.rsqrt((mix * mix).mean() + 1e-5)
    return (mix * rms * norm_w.float()).to(BF)


def wide_write(wide: torch.Tensor, write_logit: torch.Tensor, ret_logit: torch.Tensor,
               y: torch.Tensor, extra: torch.Tensor | None) -> torch.Tensor:
    u = y.float() if extra is None else (y.float() + extra.float())
    w = 2.0 * torch.sigmoid(write_logit.float())
    r = 1.0 - 0.1 * torch.sigmoid(-ret_logit.float())
    return (wide.float() * r[:, None] + u[None, :] * w[:, None]).to(BF)


def clamped_relu2(x: torch.Tensor) -> torch.Tensor:
    c = 16.0 * torch.tanh(x.float() / 16.0)
    return torch.relu(c).square().to(BF)


def layernorm_bf16(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    m = xf.mean()
    d = xf - m
    inv = torch.rsqrt((d * d).mean() + eps)
    return (d * inv * w.float() + b.float()).to(BF)


def quant_mxfp8_pow2(x: torch.Tensor, block: int, floor: float = 0.0):
    u = x.float().reshape(-1, block)
    amax = u.abs().amax(dim=1, keepdim=True).clamp_min(floor)
    v = amax / 448.0
    bits = v.view(torch.int32)
    bits_ceil = (bits + 0x7fffff) & 0x7f800000
    scale = bits_ceil.view(F32)
    inv = torch.where(scale > 0, scale.reciprocal(), torch.zeros_like(scale))
    q = (u * inv).clamp(-448.0, 448.0).to(FP8)
    return q, scale


def mxfp4_linear(w_u8: torch.Tensor, sf_u8: torch.Tensor, x_f32: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    rows, half_cols = w_u8.shape
    cols = half_cols * 2
    xq_fp8, xsc = quant_mxfp8_pow2(x_f32, 32, 0.0)
    x_deq = (xq_fp8.float() * xsc).reshape(cols)
    # Unpack nibbles
    lo = (w_u8 & 0x0F).to(torch.long)
    hi = (w_u8 >> 4).to(torch.long)
    w_unp = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(rows, cols // 32, 32)
    sf_i32 = sf_u8.to(torch.int32)
    sf_f32 = torch.where(sf_i32 == 0, torch.full_like(sf_i32, 2.0**-127, dtype=F32), (sf_i32 << 23).view(F32))
    w_deq = (w_unp * sf_f32.unsqueeze(-1)).reshape(rows, cols)
    return (w_deq @ x_deq).float()


def main():
    tok_ids = [int(x) for x in sys.argv[1].split(',')]
    out_json = Path(sys.argv[2])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    lut = MXFP4_LUT.to(device)
    params = json.loads((MODEL_DIR / 'params.json').read_text())
    pat = params['hybrid_layer_pattern']
    assert len(pat) == 92

    rd = SafetensorsReader(MODEL_DIR)
    # Persistent states across tokens in tok_ids
    gdp_conv = [torch.zeros(28160, 3, dtype=BF, device=device) for _ in range(40)]
    gdp_state = [torch.zeros(40, 64, 128, dtype=F32, device=device) for _ in range(40)]
    dsa_k = [[] for _ in range(12)]
    dsa_v = [[] for _ in range(12)]
    dsa_ik = [[] for _ in range(12)]

    trace_last = []
    top5_ids = []
    top5_vals = []
    logits_cpu_diff = None

    with torch.no_grad():
        for pos, tid in enumerate(tok_ids):
            is_last = (pos == len(tok_ids) - 1)
            tok_vec = rd.load_row('tok_embeddings.weight', tid, device=device)
            wide = tok_vec.unsqueeze(0).expand(3, D).clone()

            gdp_i = dsa_i = 0
            shortcut = None
            for i, op in enumerate(pat):
                base = i - 1 if op == 'E' else i
                p = f'layers.{base}.'
                if op in ('M', '*'):
                    x = wide_read_rmsnorm(wide, rd.load(p + 'attention_connection.reader.read_logit', device),
                                          rd.load(p + 'attention_norm.weight', device))
                    if i + 1 < 92 and pat[i + 1] == 'E':
                        shortcut = wide_read_rmsnorm(wide, rd.load(p + 'shortcut_moe_reader.read_logit', device),
                                                     rd.load(p + 'shortcut_moe_pre_norm.weight', device))
                    if op == 'M':
                        q = (rd.load(p + 'attention.wq.weight', device).float() @ x.float()).to(BF)
                        k = (rd.load(p + 'attention.wk.weight', device).float() @ x.float()).to(BF)
                        v = (rd.load(p + 'attention.wv.weight', device).float() @ x.float()).to(BF)
                        dec = (rd.load(p + 'attention.w_decay.weight', device).float() @ x.float()).to(BF)
                        beta = (rd.load(p + 'attention.w_beta.weight', device).float() @ x.float()).to(BF)
                        gate = (rd.load(p + 'attention.wo_gate.weight', device).float() @ x.float()).to(BF)

                        qkv = torch.cat([q, k, v])
                        cw = torch.cat([
                            rd.load(p + 'attention.q_conv1d.weight', device),
                            rd.load(p + 'attention.k_conv1d.weight', device),
                            rd.load(p + 'attention.v_conv1d.weight', device),
                        ], dim=0)
                        win = gdp_conv[gdp_i]
                        z = (win[:, 0].float() * cw[:, 0].float() +
                             win[:, 1].float() * cw[:, 1].float() +
                             win[:, 2].float() * cw[:, 2].float() +
                             qkv.float() * cw[:, 3].float())
                        qkv_out = F.silu(z).to(BF)
                        win[:, 0] = win[:, 1].clone()
                        win[:, 1] = win[:, 2].clone()
                        win[:, 2] = qkv

                        qc, kc, vc = qkv_out.split([5120, 15360, 7680])
                        a_log = rd.load(p + 'attention.decay.A_log', device).float()
                        dt_b = rd.load(p + 'attention.decay.dt_bias', device).float()
                        o_nw = rd.load(p + 'attention.o_norm.weight', device).float().view(40, 64)

                        dt = dec.float() + dt_b
                        decay = (-a_log.exp() * F.softplus(dt)).clamp_min(-20.0).exp()
                        rate = torch.sigmoid(beta.float().view(40, 3))
                        S = gdp_state[gdp_i]
                        S.mul_(decay[:, None, None])
                        kf = kc.float().view(40, 3, 128)
                        vf = vc.float().view(40, 3, 64)
                        for u in range(3):
                            ku = kf[:, u, :]
                            ku = ku * torch.rsqrt((ku * ku).sum(-1, keepdim=True) + 1e-6)
                            pred = (S * ku[:, None, :]).sum(-1)
                            diff = (vf[:, u, :] - pred) * rate[:, u, None]
                            S.addcmul_(diff[:, :, None], ku[:, None, :])
                        qf = qc.float().view(40, 128)
                        qf = qf * torch.rsqrt((qf * qf).sum(-1, keepdim=True) + 1e-6) * (128.0 ** -0.5)
                        read_val = (S * qf[:, None, :]).sum(-1).to(BF).float()
                        gated = read_val * F.silu(gate.float().view(40, 64))
                        mid = (gated * torch.rsqrt((gated * gated).mean(-1, keepdim=True) + 1e-5) * o_nw).to(BF).reshape(2560)
                        y = (rd.load(p + 'attention.wo.weight', device).float() @ mid.float()).to(BF)
                        gdp_i += 1
                    else:
                        q = (rd.load(p + 'attention.wq.weight', device).float() @ x.float()).to(BF).view(32, 256)
                        k = (rd.load(p + 'attention.wk.weight', device).float() @ x.float()).to(BF)
                        v = (rd.load(p + 'attention.wv.weight', device).float() @ x.float()).to(BF)
                        # FP8 KV cache quantization per 128
                        kq, ks = quant_mxfp8_pow2(k, 128, 0.0)
                        vq, vs = quant_mxfp8_pow2(v, 128, 0.0)
                        dsa_k[dsa_i].append((kq.float() * ks).reshape(256))
                        dsa_v[dsa_i].append((vq.float() * vs).reshape(256))
                        # For short prompts <= 2048 all positions are selected
                        K_all = torch.stack(dsa_k[dsa_i], dim=0)  # [T, 256]
                        V_all = torch.stack(dsa_v[dsa_i], dim=0)  # [T, 256]
                        scores = (q.float() @ K_all.T) / 16.0     # [32, T]
                        probs = torch.softmax(scores, dim=-1)
                        mid = (probs @ V_all).to(BF).reshape(8192)
                        y = (rd.load(p + 'attention.wo.weight', device).float() @ mid.float()).to(BF)
                        dsa_i += 1
                    wide = wide_write(wide, rd.load(p + 'attention_connection.writer.write_logit', device),
                                      rd.load(p + 'attention_connection.writer.discount.retention_logit', device),
                                      y, None)
                elif op == '-':
                    x = wide_read_rmsnorm(wide, rd.load(p + 'ffn_connection.reader.read_logit', device),
                                          rd.load(p + 'ffn_norm.weight', device))
                    h = clamped_relu2((rd.load(p + 'ffn.ffn.w1.weight', device).float() @ x.float()).to(BF))
                    y = (rd.load(p + 'ffn.ffn.w2.weight', device).float() @ h.float()).to(BF)
                    wide = wide_write(wide, rd.load(p + 'ffn_connection.writer.write_logit', device),
                                      rd.load(p + 'ffn_connection.writer.discount.retention_logit', device),
                                      y, None)
                else:
                    assert op == 'E' and shortcut is not None
                    x = wide_read_rmsnorm(wide, rd.load(p + 'ffn_connection.reader.read_logit', device),
                                          rd.load(p + 'ffn_norm.weight', device))
                    hs = clamped_relu2((rd.load(p + 'shared_experts.w1.weight', device).float() @ x.float()).to(BF))
                    y = (rd.load(p + 'shared_experts.w2.weight', device).float() @ hs.float()).to(BF)

                    r_logits = (rd.load(p + 'gate.weight', device).float() @ shortcut.float()).float()
                    r_bias = rd.load(p + 'router_biases', device).float()
                    top_ids = torch.topk(r_logits + r_bias, k=10).indices.tolist()
                    r_sig = torch.sigmoid(r_logits[top_ids])
                    r_w = (r_sig / r_sig.sum() * 3.16).tolist()

                    lat = (rd.load(p + 'routed_expert_down_proj.weight', device).float() @ shortcut.float()).to(BF).float()
                    acc = torch.zeros(1536, dtype=F32, device=device)
                    for eid, ew in zip(top_ids, r_w):
                        ep = f'{p}experts.{eid}.'
                        h1 = mxfp4_linear(rd.load(ep + 'w1.weight', device), rd.load(ep + 'w1.weight_scale', device), lat, lut)
                        h1 = torch.relu(16.0 * torch.tanh(h1 / 16.0)).square()
                        o2 = mxfp4_linear(rd.load(ep + 'w2.weight', device), rd.load(ep + 'w2.weight_scale', device), h1, lut)
                        acc += ew * o2
                    acc_bf = acc.to(BF).float()
                    acc_norm = (acc_bf * torch.rsqrt((acc_bf * acc_bf).mean() + 1e-5) *
                                rd.load(p + 'routed_expert_norm.weight', device).float()).to(BF)
                    extra = (rd.load(p + 'routed_expert_up_proj.weight', device).float() @ acc_norm.float()).to(BF)
                    wide = wide_write(wide, rd.load(p + 'ffn_connection.writer.write_logit', device),
                                      rd.load(p + 'ffn_connection.writer.discount.retention_logit', device),
                                      y, extra)
                    shortcut = None

                if is_last:
                    wf = wide.float().cpu()
                    w_bytes = wide.cpu().view(torch.uint8).numpy().tobytes()
                    sha_pre = hashlib.sha256(w_bytes).hexdigest()[:8]
                    trace_last.append({
                        'layer': i, 'op': op,
                        'l2': float(wf.norm().item()),
                        'f0': [round(float(wf.flatten()[k]), 4) for k in range(4)],
                        'sha': sha_pre,
                    })

            if is_last:
                x_final = wide_read_rmsnorm(wide, rd.load('wide_residual_readout.read_logit', device),
                                            rd.load('norm.weight', device))
                # Stream output.weight in chunks of 32768 rows on CPU/GPU to keep RAM tiny
                out_w = rd.load('output.weight', device='cpu')
                xf_dev = x_final.float()
                logits_gpu = []
                for s in range(0, 262144, 32768):
                    chunk = out_w[s:s+32768].to(device).float()
                    logits_gpu.append((chunk @ xf_dev).cpu())
                    del chunk
                logits = torch.cat(logits_gpu)
                # Also test CPU exact matmul to check the R03 252,482/262,144 ULP mystery!
                logits_cpu = (out_w.float() @ x_final.cpu().float())
                diff = (logits - logits_cpu).abs()
                logits_cpu_diff = {
                    'exact_bit_diff_rows': int((logits != logits_cpu).sum().item()),
                    'max_abs_diff': float(diff.max().item()),
                    'top1_gpu': int(logits.argmax().item()),
                    'top1_cpu': int(logits_cpu.argmax().item()),
                }
                del out_w
                vals, idxs = torch.topk(logits, 5)
                top5_ids = [int(x) for x in idxs.tolist()]
                top5_vals = [float(x) for x in vals.tolist()]

    rd.close()
    res = {
        'tok_ids': tok_ids,
        'top5_ids': top5_ids,
        'top5_vals': top5_vals,
        'gpu_vs_cpu_lm_head': logits_cpu_diff,
        'layers': trace_last,
    }
    out_json.write_text(json.dumps(res, indent=2))
    print(f"SHORT REFERENCE COMPLETE! top5_ids={top5_ids} top5_vals={[round(v,4) for v in top5_vals]} gpu_vs_cpu={logits_cpu_diff}")


if __name__ == '__main__':
    main()
