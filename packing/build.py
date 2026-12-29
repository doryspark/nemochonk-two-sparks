"""Regenerate one V4 input shard from the pinned, local safetensors files."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

from schema import META, DIGEST, REVISION, SIZE, batches, counts, plans

def sha(buf):
    return hashlib.sha256(buf).hexdigest()

def catalog(model):
    tensors = {}
    for row in csv.DictReader((META / 'shards.csv').read_text().splitlines()):
        path = model / row['file']
        if path.stat().st_size != int(row['on_disk_bytes']):
            raise ValueError(f'Wrong file size for {path.name}')
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != row['sha256']:
                raise ValueError(f'Checkpoint hash mismatch for {path.name}')
            f.seek(0)
            size, = struct.unpack('<Q', f.read(8))
            header = json.loads(f.read(size))
        for key, spec in header.items():
            if key == '__metadata__':
                continue
            start, end = spec['data_offsets']
            if key in tensors:
                raise ValueError(f'Duplicate key {key}')
            tensors[key] = (path, size + 8 + start, spec['dtype'], spec['shape'], end - start)
    if len(tensors) != 77432:
        raise ValueError('Incomplete tensor inventory')
    return tensors

def write_shard(rows, node, tensors, out, codec):
    keys, blocks = {}, []
    total = hashlib.sha256()
    running = {}
    with (out / 'weights.bin').open('xb') as f:
        for i, batch in enumerate(batches(rows)):
            raw = bytearray()
            for group, _, _, offset, length, specs in batch:
                for name, dtype, shape, size in specs:
                    path, start, *actual = tensors[name]
                    if actual != [dtype, shape, size]:
                        raise ValueError(f'Mismatched tensor {name}')
                    want = size if group >= 3 else length
                    with path.open('rb') as part:
                        part.seek(start + offset)
                        chunk = part.read(want)
                    if len(chunk) != want:
                        raise EOFError(name)
                    raw.extend(chunk)
            encoded = codec.encode(batch, memoryview(raw))
            decoded = codec.decode(batch, encoded)
            cursor = 0
            for row, (data, desc), restored in zip(batch, encoded, decoded, strict=True):
                group, mode, k, off, length, specs = row
                current = memoryview(raw)[cursor:cursor + length]
                cursor += length
                if current != restored:
                    raise ValueError(f'Round trip failed at {group}/{k}/{off}')
                start = f.tell()
                pos = 0
                for j, (name, typ, shape, n) in enumerate(specs):
                    if off == 0:
                        keys[name] = [typ, shape, n, start, j, None]
                        running[name] = hashlib.sha256()
                    take = n if group >= 3 else length
                    running[name].update(current[pos:pos+take])
                    pos += take
                    if off + take == n:
                        keys[name][-1] = running.pop(name).hexdigest()
                blocks.append([group, mode, k, off, length, start, len(data), sha(current), sha(data), desc])
                total.update(data)
                f.write(data)
            if cursor != len(raw):
                raise ValueError('Incomplete batch')
            if i % 50 == 0:
                print(f'Batch {i}, {f.tell():,} bytes', flush=True)
        f.flush()
        os.fsync(f.fileno())
        if running or f.tell() != SIZE[node-1] or total.hexdigest() != DIGEST[node-1]:
            raise ValueError('Unexpected output. Do not use the incomplete shard.')
    index = dict(node=node, revision=REVISION, keys=keys, blocks=blocks,
                 size=SIZE[node-1], sha256=total.hexdigest())
    with (out / 'index.json').open('x') as dst:
        json.dump(index, dst, separators=(',', ':'))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('node', type=int, choices=[1, 2])
    parser.add_argument('--model', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        sys.exit('Run with Python assertions enabled')
    rows = plans(args.node, False)
    print('Keys, raw bytes, text experts, blocks:', counts(rows))
    if args.dry_run:
        return
    if not args.model or not args.out:
        parser.error('Specify --model and a new --out directory')
    model, out = args.model.resolve(), args.out.resolve()
    if out.is_relative_to(model) or out.exists():
        parser.error('Choose a new output path outside the model directory')
    if shutil.disk_usage(out.parent).free < SIZE[args.node-1] + (16 << 30):
        sys.exit('Insufficient disk space for shard and 16 GiB reserve')
    os.umask(0o077)
    os.chdir(Path(__file__).resolve().parent)
    import coding
    coding.q.init()
    coding.init()
    tensors = catalog(model)
    out.mkdir()
    write_shard(rows, args.node, tensors, out, coding)

if __name__ == '__main__':
    main()
