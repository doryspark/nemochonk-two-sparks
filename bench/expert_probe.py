"""Read R04 shards locally. Print measurements as CSV without exporting any tensor data."""
import argparse
import csv
import ctypes as c
import hashlib
import json
from pathlib import Path
from statistics import median
import struct
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'packing'))
from schema import REVISION, LAYERS, ITEM, PACK, HALF


def selected(ordinal):
    digest = hashlib.sha256(f'nc422-eval-v1-{ordinal-1}'.encode()).hexdigest()
    return int(digest, 16) % 512


def masks(packet):
    words = struct.unpack('<224I', packet)
    return sum(v.bit_count() for v in words), words.count(0xffffffff), words.count(0)


def decoder():
    unpack = c.CDLL(str(ROOT / 'build/expert_decode.so')).unpack
    unpack.argtypes = [c.c_void_p, c.c_uint, c.c_void_p]
    output = c.create_string_buffer(ITEM)

    def decode(packet):
        if unpack(packet, len(packet), output):
            raise ValueError('Invalid R04 packet')
        return output.raw
    return decode


def timed(fn, packet, raw):
    if fn(packet) != raw:
        raise ValueError('Failed warm-up round trip')
    times = []
    for _ in range(3):
        t = perf_counter_ns()
        result = fn(packet)
        times.append((perf_counter_ns()-t)/1e6)
        if result != raw:
            raise ValueError('Decoded bytes differ')
    return round(median(times), 4)


def codecs():
    import ptwm._core as pt
    import ptwm.preprocessing._chains as chains

    z = c.CDLL('libzstd.so.1')
    args = [c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t]
    z.ZSTD_compress.argtypes = args + [c.c_int]
    z.ZSTD_decompress.argtypes = args
    z.ZSTD_compress.restype = z.ZSTD_decompress.restype = c.c_size_t
    output, tmp = c.create_string_buffer(ITEM), c.create_string_buffer(2*ITEM)
    names = ['w1.weight', 'w1.weight_scale', 'w2.weight', 'w2.weight_scale']

    def zdecode(packet):
        if z.ZSTD_decompress(output, ITEM, packet, len(packet)) != ITEM:
            raise ValueError('Zstd decode failed')
        return output.raw

    def pdecode(packet):
        parts = dict(pt.decode_model(packet))
        return b''.join(parts[name] for name in names)

    def compare(decode, packet, raw):
        n = z.ZSTD_compress(tmp, len(tmp), raw, ITEM, 1)
        if n > len(tmp):
            raise ValueError('Zstd encode failed')
        zblob = tmp[:n]
        records, options = [], []
        offsets = [0, PACK, HALF, HALF + PACK, ITEM]
        for i, name in enumerate(names):
            value = raw[offsets[i]:offsets[i+1]]
            if i % 2 == 0:
                dtype, label, role = 31, 'float4_e2m1fn_x2', chains.ClassifierRole.PACKED_VALUES
            else:
                dtype, label, role = 13, 'uint8', chains.ClassifierRole.SCALE_BLOCK
            rows = 7168 if i < 2 else 1536
            shape = [rows, len(value)//rows]
            records.append((name, dtype, 2, value, shape, label, None))
            options.append([b(shape).to_bytes() for b in chains.chains_for(dtype, role)])
        blob = pt.compress_model(records, options, True, True, 3)
        sizes = dict.fromkeys(names, 0)
        for key, *_, size in pt.list_plane_summaries(blob):
            sizes[key] += size
        return dict(raw_B=ITEM, r04_B=len(packet), ptwm_B=len(blob), zstd1_B=n,
                    r04_ms=timed(decode, packet, raw), ptwm_ms=timed(pdecode, blob, raw),
                    zstd1_ms=timed(zdecode, zblob, raw), **dict(zip(('pw1','ps1','pw2','ps2'), sizes.values())))
    return compare


def quantize(x):
    """Simulate block-32 MXFP8 including the E4M3 subnormal grid for finite inputs."""
    import numpy as np
    a = x.reshape(-1,32)
    u = np.max(np.abs(a), axis=1, keepdims=True)*np.float32(1/448)
    scale = ((u.view(np.uint32)+0x7fffff)&0x7f800000).view(np.float32)
    scale = np.where(scale == 0, 1., scale)
    b = np.clip(a/scale, -448., 448.)
    step = np.ldexp(np.ones_like(b), np.maximum(np.frexp(b)[1]-4, -9))
    return (np.rint(b/step)*step*scale).reshape(x.shape)


def matrix(data, rows, cols):
    import numpy as np
    raw = np.frombuffer(data, np.uint8)
    w, scales = raw[:PACK], raw[PACK:]
    if scales.max() == 255:
        raise ValueError('Nonfinite E8M0 scale')
    bits = np.empty((len(w),2), np.uint8)
    bits[:,0], bits[:,1] = w & 15, w >> 4
    lut = np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6], np.float32)
    return np.ldexp(lut[bits].reshape(-1,32), scales.astype(np.int32)[:,None]-127).reshape(rows,cols)


def regroup(raw):
    import numpy as np
    x = quantize(np.random.default_rng(422).standard_normal((128,1536)).astype(np.float32))
    w1 = matrix(raw[:HALF],7168,1536)
    w2 = matrix(raw[HALF:],1536,7168)
    dead = ~np.any(w2 != 0, axis=0)
    a = np.maximum(16*np.tanh((x@w1.T)/16),0)**2
    ref = quantize(a)
    y = ref@w2.T
    for mode in ['drop_after','mask_before','regroup']:
        b = ref.copy()
        if mode == 'drop_after':
            b[:,dead] = 0
        elif mode == 'mask_before':
            b = a.copy()
            b[:,dead] = 0
            b = quantize(b)
        else:
            v = a[:,~dead]
            padded = np.pad(v, ((0,0),(0,-v.shape[1]%32)))
            b[:,~dead] = quantize(padded)[:,:v.shape[1]]
        # Keep W2 and the final multiplication shape fixed for all three cases.
        diff = (b-ref)[:,~dead]
        dy = b@w2.T-y
        yield dict(zero_cols=dead.sum(), nonzero_paired_w1=np.any(w1[dead]!=0, axis=1).sum(),
                   mode=mode, inputs=len(x), changed_vectors=np.any(dy!=0, axis=1).sum(),
                   changed_live_elements=np.count_nonzero(diff), live_elements=diff.size,
                   relative_l2=np.linalg.norm(dy)/np.linalg.norm(y), max_abs=abs(dy).max())


def probe(mode, folders):
    if mode != 'masks':
        decode = decoder()
    if mode == 'paired':
        compare = codecs()
    seen = set()
    rows = []
    for node, folder in enumerate(folders, 1):
        idx = json.loads((folder/'index.json').read_text())
        if idx['revision'] != REVISION or idx['node'] != node:
            raise ValueError('Check the model revision and shard order')
        with (folder/'weights.bin').open('rb') as f:
            for g, _, k, _, n, offset, z, raw_hash, encoded_hash, lengths in idx['blocks']:
                if g != 4:
                    continue
                if k in seen or n != ITEM or z != 128 + sum(map(abs, lengths)) or z > ITEM+128:
                    raise ValueError('Unexpected record metadata')
                seen.add(k)
                layer, expert = divmod(k, 512)
                info = dict(moe=layer+1, layer=LAYERS[layer], expert=expert)
                sizes = dict(zip(('W1','S1','W2','S2'), map(abs,lengths), strict=True))
                if mode == 'masks':
                    if lengths[2] <= 0:
                        raise ValueError('No W2 mask in a raw fallback record')
                    f.seek(offset+128+sizes['W1']+sizes['S1']+6144)
                    count, full, empty = masks(f.read(896))
                    rows.append(dict(**info, **sizes, zero_cols=count, zero_groups=full,
                                     mixed_groups=224-full-empty))
                    continue
                if mode == 'paired' and expert != selected(layer+1):
                    continue
                if mode == 'regroup' and (expert != 0 or layer+1 not in (1,6,11,17)):
                    continue
                f.seek(offset)
                packet = f.read(z)
                if hashlib.sha256(packet).hexdigest() != encoded_hash:
                    raise ValueError('Packed hash mismatch')
                raw = decode(packet)
                if hashlib.sha256(raw).hexdigest() != raw_hash:
                    raise ValueError('Restored hash mismatch')
                if mode == 'paired':
                    rows.append(dict(**info, **compare(decode, packet, raw), **sizes))
                else:
                    rows.extend(dict(**info, **row) for row in regroup(raw))
    if seen != set(range(18432)):
        raise ValueError('Incomplete text expert inventory')
    return sorted(rows, key=lambda row: (row['moe'], row['expert']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['masks','paired','regroup'])
    parser.add_argument('shards', nargs=2, type=Path)
    opts = parser.parse_args()
    data = probe(opts.mode,opts.shards)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
