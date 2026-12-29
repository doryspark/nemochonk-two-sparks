"""CPU-only checks of the published expert census, pricing and experiments."""
import csv
import json
from pathlib import Path
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('bench', 'tools', 'packing')]
import expert_probe as probe
import expert_report as report
import schema


class ExpertEvidence(unittest.TestCase):
    def test_layers(self):
        layers = report.load('layers')
        self.assertEqual([r['layer'] for r in layers], schema.LAYERS)
        for i, r in enumerate(layers):
            self.assertEqual(r['moe'], i+1)
            self.assertEqual(r['experts'], 512)
            self.assertEqual(r['channels'], 512*7168)
            self.assertLessEqual(r['min_zero']*512, r['zero_cols'])
            self.assertLessEqual(r['zero_cols'], r['max_zero']*512)
            self.assertLessEqual(r['zero_cols']*1536, r['w2_zero_elements'])
            self.assertLessEqual(r['neg_zero_in_zero_cols'], r['zero_cols']*1536)
            self.assertEqual(r['zero_groups'], 0)
            self.assertLessEqual(r['mixed_groups'], r['zero_cols'])
            self.assertLessEqual(r['zero_cols'], 31*r['mixed_groups'])
            self.assertEqual(r['raw_B'], schema.ITEM*512)
            self.assertEqual(r['directory_B'], 128*512)
            self.assertEqual(r['total_B'], sum(r[k] for k in
                ('W1_B','W2_B','W1_scale_B','W2_scale_B','directory_B')))
            self.assertEqual(r['total_B'], sum(schema.T[i*512:(i+1)*512]))
        self.assertEqual(report.total(layers, 'zero_cols'), 22145703)
        self.assertEqual(report.total(layers[:16], 'zero_cols'), 21891505)
        self.assertEqual(report.total(layers, 'mixed_groups'), 1703285)
        self.assertEqual(report.total(layers, 'neg_zero_in_zero_cols'), 17009593194)
        self.assertEqual(report.total(layers, 'total_B'), 187254907392)
        self.assertEqual(report.chart(), (ROOT/'docs/experts.svg').read_text())

    def test_mask_reader(self):
        words = [0xffffffff, 0x80000000, 0b1100] + [0]*221
        self.assertEqual(probe.masks(struct.pack('<224I',*words)),(35,1,221))

    def test_pairs(self):
        records = report.load('paired')
        self.assertEqual([r['layer'] for r in records], schema.LAYERS)
        for i,r in enumerate(records):
            self.assertEqual(r['moe'], i+1)
            self.assertEqual(r['expert'], probe.selected(i+1))
            self.assertEqual(r['r04_B'], schema.T[i*512+r['expert']])
            self.assertEqual(r['r04_B'], 128+r['W1']+r['W2']+r['S1']+r['S2'])
            self.assertLess(r['r04_B'], min(r['ptwm_B'], r['zstd1_B']))
            self.assertLess(r['W2'], r['pw2'])
            self.assertLess(r['ps1'], r['S1'])
            self.assertLess(r['ps2'], r['S2'])
        self.assertEqual([report.total(records,k) for k in ('raw_B','r04_B','ptwm_B','zstd1_B')],
                         [421134336,366556672,376463910,378187900])

    def test_regroup(self):
        records = report.load('regroup')
        self.assertEqual(len(records),12)
        for r in records:
            self.assertEqual(r['nonzero_paired_w1'],r['zero_cols'])
            self.assertEqual(r['live_elements'], (7168-r['zero_cols'])*r['inputs'])
            self.assertLess(r['relative_l2'],5.35e-7)
        for mode, n in [('drop_after',0), ('mask_before',0), ('regroup',491)]:
            group = [r for r in records if r['mode'] == mode]
            self.assertEqual([r['layer'] for r in group],[5,16,28,42])
            self.assertEqual(report.total(group,'inputs'),512)
            self.assertEqual(report.total(group,'changed_vectors'),n)

    def test_history(self):
        results = json.loads((ROOT/'results/decode.json').read_text())
        with (report.DATA/'revisions.csv').open() as f:
            records = list(csv.DictReader(f))
        for version in ('4.4','4.5','4.6'):
            cases = [r for r in records if r['version']==version]
            self.assertEqual([r['case'] for r in cases],[r['name'] for r in results['mtp_off']])
        for i,r in enumerate(cases):
            for mode in ('on','off'):
                rate = results['mtp_'+mode][i]['done']['decode_tok_s']
                self.assertAlmostEqual(float(r[mode+'_tok_s']),rate,places=2)
