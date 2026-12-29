"""Recompute published paired decoding statistics using only the Python standard library."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results'

def rate(group):
    tokens = [row['done']['generated'] - 1 for row in group]
    seconds = sum(n / row['done']['decode_tok_s'] for n, row in zip(tokens, group))
    return sum(tokens) / seconds

def main():
    suite = json.loads((DATA / 'decode.json').read_text())
    off, on = suite['mtp_off'], suite['mtp_on']
    print('Case             Off      On    First different token (1-based)')
    same = 0
    for a,b in zip(off,on,strict=True):
        diff = a['first_difference']
        same += diff is None
        print(f"{a['name']:14s} {a['done']['decode_tok_s']:6.2f}  {b['done']['decode_tok_s']:6.2f}    {diff or 'identical'}")
    print(f'Pooled decode rate: {rate(off):.2f} -> {rate(on):.2f} tok/s ({rate(on)/rate(off):.2f}x)')
    print(f'Identical sequences: {same}/{len(off)}')
    bos = json.loads((DATA / 'bos.json').read_text())
    pairs = zip(bos['step1']['norms'], bos['pytorch']['norms'], strict=True)
    print(f'Maximum relative difference of layer norms (Step 1): {max(abs(x/y-1) for x,y in pairs):.7f}')

if __name__ == '__main__':
    main()
