#!/usr/bin/env python3
"""Generate verified Step 3 TP=2 + MTP + Vision binary loading plan."""
import json, pathlib, struct, sys

# Shard modes for Dense tensors across TP=2:
SHARD_N1_ONLY = 0  # tok_embeddings.weight (Spark 1 only)
SHARD_ROW = 1      # Split dim-0 in half (each Spark gets rows/2 x cols)
SHARD_COL = 2      # Split dim-1 in half (each Spark gets rows x cols/2)
SHARD_REP = 3      # Replicated on both Sparks (small tensors: norms, router, down/up, indexer)


def hex32(h: str) -> bytes:
    b = bytes.fromhex(h)
    assert len(b) == 32
    return b


def classify_dense(name: str, shape: list[int]) -> int:
    if name == 'tok_embeddings.weight':
        return SHARD_N1_ONLY
    if name == 'output.weight' or name.endswith((
        'attention.wq.weight', 'attention.w_decay.weight', 'attention.w_beta.weight',
        'attention.wo_gate.weight', 'attention.q_conv1d.weight', 'attention.k_conv1d.weight',
        'attention.v_conv1d.weight', 'attention.decay.A_log', 'attention.decay.dt_bias',
        'attention.o_norm.weight', 'ffn.ffn.w1.weight', 'shared_experts.w1.weight'
    )) or (name.endswith(('attention.wk.weight', 'attention.wv.weight')) and shape[0] > 256):
        return SHARD_ROW
    if name.endswith(('attention.wo.weight', 'ffn.ffn.w2.weight', 'shared_experts.w2.weight')):
        return SHARD_COL
    return SHARD_REP


def main():
    node = int(sys.argv[1])  # 1 or 2
    meta_dir = pathlib.Path(sys.argv[2])
    shard_dir = pathlib.Path(sys.argv[3])
    out_path = pathlib.Path(sys.argv[4])

    idx = json.loads((shard_dir / 'index.json').read_text())
    assert idx['node'] == node
    assert idx['revision'] == '9f04c09b0444936bcae65aff4709310582a5650a'

    dense = json.loads((meta_dir / 'dense.json').read_text())
    vision = json.loads((meta_dir / 'vision.json').read_text())
    mtp = json.loads((meta_dir / 'mtp.json').read_text())
    params = json.loads((meta_dir / 'params.json').read_text())
    pat = params['hybrid_layer_pattern']
    assert len(pat) == 92
    moe_layers = [j - 1 for j, c in enumerate(pat) if c == 'E']
    assert len(moe_layers) == 36

    keys_map = idx['keys']
    blocks = idx['blocks']
    kind_map = {'raw': 0, 'bf': 1, 'bank': 2, 'text': 3}

    # Build TP=2 dense tensor table for BOTH nodes (same dense_name_to_id indexing!)
    # Each entry: (shard_mode, rows, cols, elem_bytes, local_offset, local_bytes)
    dense_name_to_id = {}
    dense_entries = []
    local_pool_total = 0
    for tid, (name, dt, sh, nbytes) in enumerate(dense):
        dense_name_to_id[name] = tid
        mode = classify_dense(name, sh)
        bpe = {'BF16': 2, 'F32': 4, 'U8': 1}[dt]
        rows = sh[0]
        cols = sh[1] if len(sh) > 1 else 1
        assert rows * cols * bpe == nbytes
        if mode == SHARD_N1_ONLY:
            loc_b = nbytes if node == 1 else 0
        elif mode in (SHARD_ROW, SHARD_COL):
            assert nbytes % 2 == 0
            loc_b = nbytes // 2
        else:
            loc_b = nbytes
        loc_off = local_pool_total
        dense_entries.append((mode, rows, cols, bpe, loc_off, loc_b))
        if loc_b > 0:
            local_pool_total += (loc_b + 255) & ~255

    # Build MTP dense tensor table (Group 2, 24 tensors, expanded into Spark 1 cudaMalloc = 0.532 GB)
    mtp_name_to_id = {}
    mtp_entries = []
    mtp_pool_total = 0
    for tid, (name, dt, sh, nbytes) in enumerate(mtp):
        mtp_name_to_id[name] = tid
        off = mtp_pool_total
        mtp_entries.append((off, nbytes))
        mtp_pool_total += (nbytes + 255) & ~255

    # Canonical MTP tensor ID order (24 tensors):
    mtp_order_names = [
        'mtp_linear.weight', 'mtp_norm.weight', 'mtp_norm_e.weight', 'mtp_norm_h.weight',
        'mtp_layers.0.attention_norm.weight', 'mtp_layers.0.ffn_norm.weight',
        'mtp_layers.0.attention.wq.weight', 'mtp_layers.0.attention.wk.weight',
        'mtp_layers.0.attention.wv.weight', 'mtp_layers.0.attention.wo.weight',
        'mtp_layers.0.attention.indexer.q_input_norm.weight', 'mtp_layers.0.attention.indexer.q_input_norm.bias',
        'mtp_layers.0.attention.indexer.wq_b.weight', 'mtp_layers.0.attention.indexer.wk.weight',
        'mtp_layers.0.attention.indexer.weights_proj.weight',
        'mtp_layers.0.attention.indexer.k_norm.weight', 'mtp_layers.0.attention.indexer.k_norm.bias',
        'mtp_layers.0.gate.weight', 'mtp_layers.0.router_biases',
        'mtp_layers.0.routed_expert_down_proj.weight', 'mtp_layers.0.routed_expert_norm.weight',
        'mtp_layers.0.routed_expert_up_proj.weight',
        'mtp_layers.0.shared_experts.w1.weight', 'mtp_layers.0.shared_experts.w2.weight',
    ]
    mtp_ids = [mtp_name_to_id[nm] for nm in mtp_order_names]

    g012_checks = []
    if node == 1:
        for grp, spec_list in ((0, dense), (1, vision), (2, mtp)):
            for k, (name, dt, sh, nbytes) in enumerate(spec_list):
                krow = keys_map[name]
                assert krow[2] == nbytes
                g012_checks.append((grp, k, nbytes, hex32(krow[5])))

    g34_checks = []
    for bi, b in enumerate(blocks):
        g, kind, k, t, raw_n, fpos, comp_z, rsha, esha, desc = b
        if g in (3, 4):
            base = ('mtp_layers.0' if g == 3 else f'layers.{moe_layers[k // 512]}') + f'.experts.{k % 512}.'
            shas = [hex32(keys_map[base + suf][5]) for suf in ('w1.weight', 'w1.weight_scale', 'w2.weight', 'w2.weight_scale')]
            g34_checks.append((bi, *shas))

    global_ids = [
        dense_name_to_id['tok_embeddings.weight'],
        dense_name_to_id['wide_residual_readout.read_logit'],
        dense_name_to_id['norm.weight'],
        dense_name_to_id['output.weight'],
    ]
    layer_rows = []
    for i, op in enumerate(pat):
        base = i - 1 if op == 'E' else i
        p = f'layers.{base}.'
        if op == 'M':
            names = [
                p+'attention_connection.reader.read_logit',
                p+'attention_connection.writer.write_logit',
                p+'attention_connection.writer.discount.retention_logit',
                p+'attention_norm.weight',
                p+'attention.wq.weight', p+'attention.wk.weight', p+'attention.wv.weight',
                p+'attention.w_decay.weight', p+'attention.w_beta.weight', p+'attention.wo_gate.weight',
                p+'attention.q_conv1d.weight', p+'attention.k_conv1d.weight', p+'attention.v_conv1d.weight',
                p+'attention.decay.A_log', p+'attention.decay.dt_bias', p+'attention.o_norm.weight',
                p+'attention.wo.weight',
            ]
        elif op == '*':
            names = [
                p+'attention_connection.reader.read_logit',
                p+'attention_connection.writer.write_logit',
                p+'attention_connection.writer.discount.retention_logit',
                p+'attention_norm.weight',
                p+'attention.wq.weight', p+'attention.wk.weight', p+'attention.wv.weight',
                p+'attention.indexer.q_input_norm.weight', p+'attention.indexer.q_input_norm.bias',
                p+'attention.indexer.wq_b.weight', p+'attention.indexer.wk.weight',
                p+'attention.indexer.weights_proj.weight',
                p+'attention.indexer.k_norm.weight', p+'attention.indexer.k_norm.bias',
                p+'attention.wo.weight',
            ]
        elif op == '-':
            names = [
                p+'ffn_connection.reader.read_logit',
                p+'ffn_connection.writer.write_logit',
                p+'ffn_connection.writer.discount.retention_logit',
                p+'ffn_norm.weight',
                p+'ffn.ffn.w1.weight', p+'ffn.ffn.w2.weight',
            ]
        else:
            names = [
                p+'ffn_connection.reader.read_logit',
                p+'ffn_connection.writer.write_logit',
                p+'ffn_connection.writer.discount.retention_logit',
                p+'ffn_norm.weight',
                p+'shortcut_moe_reader.read_logit',
                p+'shortcut_moe_pre_norm.weight',
                p+'gate.weight', p+'router_biases',
                p+'routed_expert_down_proj.weight',
                p+'routed_expert_norm.weight',
                p+'routed_expert_up_proj.weight',
                p+'shared_experts.w1.weight', p+'shared_experts.w2.weight',
            ]
        tids = [dense_name_to_id[nm] for nm in names]
        while len(tids) < 17:
            tids.append(-1)
        layer_rows.append((ord(op), base, tids))

    # Canonical Vision tensor IDs (276 tensors in meta/vision.json):
    vis_name_to_id = {name: i for i, (name, dt, sh, nb) in enumerate(vision)}
    vis_ids = [
        vis_name_to_id['vision_encoder.patch_conv.weight'],
        vis_name_to_id['vision_encoder.ln_pre.weight'],
        vis_name_to_id['pre_mm_projector_norm.weight'],
        vis_name_to_id['patch_merger.merging_layer.weight'],
        vis_name_to_id['vision_language_adapter.w_in.weight'],
        vis_name_to_id['vision_language_adapter.w_out.weight'],
    ]
    for i in range(30):
        p = f'vision_encoder.transformer.layers.{i}.'
        for suf in (
            'attention_norm.weight', 'attention.wq.weight', 'attention.wk.weight',
            'attention.wv.weight', 'attention.wo.weight', 'ffn_norm.weight',
            'feed_forward.w1.weight', 'feed_forward.w2.weight', 'feed_forward.w3.weight',
        ):
            vis_ids.append(vis_name_to_id[p + suf])
    assert len(vis_ids) == 276

    out = bytearray()
    out += struct.pack(
        '<8sIQIIQIQII',
        b'NC422V04',
        node,
        idx['size'],
        len(blocks),
        len(dense_entries),
        local_pool_total,
        len(mtp_entries),
        mtp_pool_total,
        len(g012_checks),
        len(g34_checks),
    )
    for mode, rows, cols, bpe, loc_off, loc_b in dense_entries:
        out += struct.pack('<IIIIQQ', mode, rows, cols, bpe, loc_off, loc_b)
    for off, nbytes in mtp_entries:
        out += struct.pack('<QQ', off, nbytes)
    out += struct.pack('<24i', *mtp_ids)
    for b in blocks:
        g, kind, k, t, raw_n, fpos, comp_z, rsha, esha, desc = b
        d4 = desc if len(desc) == 4 else [0, 0, 0, 0]
        out += struct.pack(
            '<IIIQQQQ4i32s32s',
            g, kind_map[kind], k, t, raw_n, fpos, comp_z,
            d4[0], d4[1], d4[2], d4[3],
            hex32(rsha), hex32(esha),
        )
    for grp, k, nbytes, ksha in g012_checks:
        out += struct.pack('<IIQ32s', grp, k, nbytes, ksha)
    for bi, s0, s1, s2, s3 in g34_checks:
        out += struct.pack('<I32s32s32s32s', bi, s0, s1, s2, s3)
    out += struct.pack('<4i', *global_ids)
    for op_ord, base, tids in layer_rows:
        out += struct.pack('<ii17i', op_ord, base, *tids)
    out += struct.pack('<276i', *vis_ids)

    out_path.write_bytes(out)
    print(f'Wrote {out_path} ({len(out)} B): node={node}, local_dense={local_pool_total/1e9:.3f} GB, mtp_dense={mtp_pool_total/1e9:.3f} GB')


if __name__ == '__main__':
    main()
