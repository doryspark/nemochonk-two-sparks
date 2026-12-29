"""Recompute the R04 expert tables and optional static SVG with standard Python."""
import argparse
import csv
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / 'results' / 'experts'
WEIGHTS = 2 * 7168 * 1536
PAIR_BYTES = 2 * 1536 * 17 // 32
GIB = 1 << 30


def load(name):
    def number(value):
        try:
            return int(value)
        except ValueError:
            return float(value)
    with (DATA / (name + '.csv')).open() as f:
        return [{k: v if k == 'mode' else number(v) for k, v in r.items()}
                for r in csv.DictReader(f)]


def total(rows, key):
    return sum(r[key] for r in rows)


def saved(rows, key='total_B'):
    return 100 * (1 - total(rows, key) / total(rows, 'raw_B'))


def summary():
    layers, pairs, cases = map(load, ('layers', 'paired', 'regroup'))
    n = total(layers, 'experts')
    packed = total(layers, 'total_B')
    print(f'{n:,} experts, {total(layers, "raw_B"):,} -> {packed:,} bytes')
    print(f'Saved {saved(layers):.4f}%, {packed*8/(WEIGHTS*n):.5f} bits per weight including scales')
    for key in ('W1_B', 'W2_B', 'W1_scale_B', 'W2_scale_B', 'directory_B'):
        print(f'  {key:<15} {total(layers, key):>15,}')
    bits = total(layers, 'scale_and_mask_bits')
    fp4 = total(layers, 'W1_B') + total(layers, 'W2_B')
    print(f'FP4 streams minus empirical reference: {(8*fp4-bits)/(WEIGHTS*n):.5f} bits/value')
    for label, group in [('First 12', layers[:12]), ('First 16', layers[:16]),
                         ('Last 20', layers[16:]), ('All', layers)]:
        zero = total(group, 'zero_cols')
        print(f'{label:<10} {zero:>11,} zero columns ({zero/total(group, "channels"):.3%}), '
              f'{zero*PAIR_BYTES/GIB:.4f} GiB nominal paired bytes')
    print(f'All-zero 32-column groups: {total(layers, "zero_groups"):,} / {total(layers, "channels")//32:,}')
    print(f'Minus-zero share: {total(layers,"neg_zero_in_zero_cols")/(1536*total(layers,"zero_cols")):.4%}')
    print('Matched sample, CPU timings')
    for codec in ('r04', 'ptwm', 'zstd1'):
        key = codec + '_B'
        ms = [r[codec+'_ms'] for r in pairs]
        print(f'{codec:<7} {total(pairs,key):,} bytes, saved {saved(pairs,key):.2f}%, '
              f'{median(ms):.2f} ms median, {total(pairs,"raw_B")/sum(ms)/1e6:.3f} GB/s pooled')
    for mode in ('drop_after', 'mask_before', 'regroup'):
        rows = [r for r in cases if r['mode'] == mode]
        print(f'{mode:<12} {total(rows,"changed_vectors")}/{total(rows,"inputs")} changed output vectors, '
              f'max relative L2 {max(r["relative_l2"] for r in rows):.3g}')


def chart():
    rows = load('layers')
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="462" viewBox="0 0 1000 462" role="img" aria-labelledby="title desc">',
           '<title id="title">Where zero columns and storage savings concentrate</title>',
           '<desc id="desc">Two aligned bar charts by MoE ordinal. W2 zero columns peak at 75.65 percent in MoE 6. Expert byte savings peak at 31.38 percent in the same layer.</desc>',
           '<rect width="1000" height="462" rx="14" fill="#101e2b"/>',
           '<g font-family="Arial,Helvetica,DejaVu Sans,sans-serif" fill="#f5f7fb">']
    def label(x, y, s, size=15, color='#d1dce8', anchor='start', weight=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}" font-weight="{weight}">{s}</text>')
    for top, name, color, scale, vals in [
        (65,'W2 columns containing only signed zeros','#62d7bb',80,
         [100*r['zero_cols']/r['channels'] for r in rows]),
        (268,'Storage saved across both FP4 matrices and their scales','#f9b56d',40,
         [saved([r]) for r in rows])]:
        label(30,top-28,name,20,'#fff',weight=600)
        label(966,top-28,f'Peak {max(vals):.2f}%',17,color,'end',600)
        for t in (0, scale//2, scale):
            y = top+120-120*t/scale
            label(55,y+5,f'{t}%',14,anchor='end')
            svg.append(f'<path d="M66 {y}H966" stroke="#405163"/>')
        for j,v in enumerate(vals):
            h=120*v/scale
            svg.append(f'<rect x="{70+25*j}" y="{top+120-h:.3f}" width="17" height="{h:.3f}" fill="{color}"/>')
        svg.append(f'<path d="M366 {top-9}v137" stroke="#d1dce8" stroke-dasharray="4 4"/>')
    label(356,57,'First 12',14,anchor='end')
    for i in (1,3,6,9,12,15,18,21,24,27,30,33,36):
        label(78+25*(i-1),412,str(i),15,anchor='middle')
    label(512,443,'Text MoE layer in execution order  ·  512 experts per layer',16,anchor='middle')
    return '\n'.join([*svg, '</g></svg>', ''])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--svg', type=Path)
    args = parser.parse_args()
    summary()
    if args.svg:
        args.svg.write_text(chart())
