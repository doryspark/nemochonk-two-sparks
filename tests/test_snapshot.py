import ast
import csv
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('tools', 'packing')]
import schema
import summarize

class Snapshot(unittest.TestCase):
    def test_keys(self):
        keys = {}
        for i, expected in enumerate(((35908,136818671190,8563,12955),
                                      (41524,121438765056,9869,10381)), 1):
            rows = schema.plans(i,False)
            self.assertEqual(tuple(schema.counts(rows)),expected)
            self.assertEqual(schema.L['static'][i-1]+sum(schema.T[k] for k in schema.IDS[i-1]),schema.SIZE[i-1])
            for g, mode, k, off, size, specs in rows:
                if off == 0:
                    for name, dtype, shape, length in specs:
                        self.assertNotIn(name,keys)
                        keys[name] = length
        self.assertEqual(len(keys),77432)
        self.assertEqual(sum(keys.values()),258257436246)
        sources = list(csv.DictReader((ROOT/'meta/shards.csv').read_text().splitlines()))
        self.assertEqual(sum(int(r['payload_bytes']) for r in sources),sum(keys.values()))

    def test_decode(self):
        d = json.loads((ROOT/'results/decode.json').read_text())
        diffs = []
        for x,y in zip(d['mtp_off'], d['mtp_on'], strict=True):
            self.assertEqual(x['name'],y['name'])
            for r in (x,y):
                self.assertGreater(r['done']['generated'], 0)
                self.assertEqual(r['prefill']['prefix_reused'],0)
                self.assertEqual(r['done']['swap_B'],0)
            self.assertEqual(x['first_difference'], y['first_difference'])
            diffs.append(x['first_difference'])
        self.assertEqual(diffs,[None,None,13,None,None,53])
        self.assertEqual(round(summarize.rate(d['mtp_off']),2),8.62)
        self.assertEqual(round(summarize.rate(d['mtp_on']),2),12.48)

    def test_context(self):
        rows = list(csv.DictReader((ROOT/'results/context.csv').read_text().splitlines()))
        self.assertEqual(len(rows),5)
        self.assertEqual(int(rows[-1]['prompt_tokens'])-int(rows[-1]['reused_tokens']),1040)

    def test_python(self):
        for folder in ('api','engine_v4','engine_v5','control','bench','packing','chat_ui','tools'):
            for path in (ROOT/folder).glob('*.py'):
                ast.parse(path.read_text(), filename=path.name)

    def test_shard_writer(self):
        # Exercise indexing across split tensors without any checkpoint files.
        import build
        import tempfile
        import hashlib
        from unittest.mock import patch
        class Raw:
            @staticmethod
            def encode(rows, raw):
                return [(raw[:4], []), (raw[4:], [])]
            @staticmethod
            def decode(rows, encoded):
                return [data for data, _ in encoded]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            source = path / 'source'
            payload = bytes(range(8))
            source.write_bytes(payload)
            spec = ['fixture','U8',[8],8]
            records = [[0, 'raw', 0, i, 4, [spec]] for i in (0,4)]
            digest = hashlib.sha256(payload).hexdigest()
            with patch.object(build,'SIZE',[8]), patch.object(build,'DIGEST',[digest]):
                build.write_shard(records,1,{'fixture':(source,0,'U8',[8],8)},path,Raw)
            output = json.loads((path/'index.json').read_text())
            self.assertEqual(output['keys']['fixture'][-1], digest)
            self.assertEqual(output['blocks'][1][5], 4)
            self.assertEqual((path/'weights.bin').read_bytes(),payload)
