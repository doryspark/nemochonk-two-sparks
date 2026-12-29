"""Data checks run without the checkpoint, tokenizer, CUDA or network."""
from html import unescape
import json
from pathlib import Path
import re
import sys
import unittest
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import r05_report as report


class R05(unittest.TestCase):
    def test_rebuild(self):
        for path, content in report.files():
            self.assertEqual(content,path.read_text(),path.name)
            if path.suffix=='.svg':
                self.assertTrue(ET.fromstring(content).tag.endswith('svg'))

    def test_ab(self):
        for policy,count in [('fixed8',4),('elastic',6)]:
            data=report.read(policy)
            self.assertEqual(data['replicated']['start_slots'],data['sharded']['start_slots'])
            pairs=list(report.pairs(data))
            self.assertEqual(len(pairs),count)
            pct=[report.delta(a['wall_s'],b['wall_s']) for _,a,b in pairs]
            self.assertGreater(min(pct),10)
            self.assertLess(max(pct),14)
            for _,a,b in pairs:
                for x in (a,b):
                    self.assertEqual(x['prechecked_prompt_range'],[x['target_prompt_tokens']]*2)
                    self.assertEqual(x['after']['swap_B'],0)
                    if policy=='fixed8':
                        self.assertEqual(x['after']['cache_slots'],[256,256])
            if policy=='elastic':
                self.assertEqual([round(min(pct),1),round(max(pct),1)],[10.8,13.3])
                _,a,b=pairs[-1]
                self.assertEqual(sum(b['after']['cache_slots'])-sum(a['after']['cache_slots']),128)
                self.assertEqual(round(b['total_comp_tokens']/(b['wall_s']-b['ttft_p50_ms']/1000),2),24.79)
            for k,x in data['replicated']['single'].items():
                self.assertGreater(x['decode_tok_s'],data['sharded']['single'][k]['decode_tok_s'])

    def test_reject_missing_shared_steps(self):
        data=report.read('elastic')
        data['sharded']['batches']['b16_3750_d1']['paired_2way_steps_range'][0]=0
        with self.assertRaises(ValueError):
            list(report.pairs(data))

    def test_admission(self):
        for d in report.read('elastic').values():
            self.assertEqual(len(d['boundary']),5)
            for key,x in d['boundary'].items():
                peak=1 if 'fallback' in key else 2
                self.assertEqual(x['passed_slots'],'2/2')
                self.assertEqual(x['max_batch_seen_per_slot'],[peak]*2)
                self.assertEqual(x['paired_2way_steps_range'][0]>0,peak==2)
                self.assertEqual(x['missing_telemetry_slots'],0)

    def test_retrieval(self):
        r=report.read('retrieval')
        x=r['cold'][-1]
        self.assertEqual(x['prompt_tokens'],312707)
        self.assertEqual(x['followup']['prefix_reused'],x['prompt_tokens'])
        self.assertTrue(all(i['passed'] for i in r['cold']))
        self.assertTrue(x['followup']['passed'] and r['short_after']['passed'])
        self.assertEqual(x['after']['kv_cap'],((312707+8191)//8192)*8192)
        self.assertEqual(r['pages_after'],16384)

    def test_output_quality(self):
        d=report.read('long_form')
        self.assertEqual(len(d['runs']),6)
        for x in d['runs']:
            self.assertEqual(x['finish_reason'],'stop')
            self.assertEqual(x['fallback'],x['mtp'])
            self.assertLess(x['ttft_s'],x['first_formal_s'])
            self.assertLess(x['first_formal_s'],x['wall_s'])
        self.assertEqual(sum(x.get('executable_full_deliverable_pass',False) for x in d['runs']),2)
        self.assertEqual(sum(x.get('strict_row_bound_pass',False) for x in d['runs']),3)
        self.assertTrue(all(d['rejected_controls'].values()))
        m=d['mtp_boundary']
        self.assertEqual(m['generated_tokens']-m['generated'],m['main_decode_steps'])
        self.assertEqual(m['mtp_pos'],16384)

    def test_scores(self):
        a=report.rows('capability.csv')
        self.assertEqual(len({x['case'] for x in a}),156)
        misses={x['case'] for x in a if x['passed']=='False'}
        self.assertEqual(len(misses),5)
        self.assertEqual(misses,{x['case'] for x in a if x['truncated']=='True'})
        v=report.read('verification')
        self.assertEqual(misses,{x['case'] for x in v['reruns'] if x['expanded_pass']})
        self.assertEqual(sum(a!=b for a,b in v['overlap_counts']),29)
        for mode,x in v['paired'].items():
            self.assertEqual(len(x['items']),6)
            for i in x['items']:
                self.assertTrue(i['passed'])
                self.assertEqual(i['paired_2way_steps']>0,mode=='batch2_on')

    def test_soak(self):
        x=report.read('mixed')
        r=x['requests']
        self.assertEqual((len(r),sum(i['passed'] for i in r)),(42,38))
        self.assertEqual((x['health_probes'],x['health_errors'],x['max_swap_B']),(522,0,0))
        self.assertFalse(x['safety_abort'])
        self.assertEqual(sum(i['timed_out'] and i.get('inserted_pair')=='short_during_32k' for i in r),4)

    def test_selector(self):
        d=report.read('dsa')
        self.assertEqual(len(d['single_layer']),13)
        self.assertTrue(all(x['topk_match']==x['n_sel'] for x in d['single_layer']))
        self.assertEqual(sum(max(x['n1_max_abs'],x['n2_max_abs'])>0 for x in d['single_layer']),11)
        self.assertEqual(len(d['selector']),6)
        self.assertTrue(all(n==eq and k==2048 for n,eq,k in d['selector']))

    def test_data_minimization(self):
        blocked={'gen_ids','prompt','prompt_ids','formal','formal_answer','messages','reasoning_content','response_file','stream_file','hostname','address','tool_calls','arguments','token_ids','top5_ids'}
        def inspect(d):
            if isinstance(d,dict):
                self.assertFalse(blocked & set(d))
                for child in d.values():inspect(child)
            elif isinstance(d,list):
                for child in d:inspect(child)
        for path in (ROOT/'results/r05').glob('*.json'):
            inspect(json.loads(path.read_text()))

    def test_local_doc_links(self):
        for path in [ROOT/'README.md',ROOT/'CHANGELOG.md',*(ROOT/'docs').rglob('*.md'),ROOT/'results/r05/README.md']:
            for link in re.findall(r'\]\(([^) ]+)\)',path.read_text()):
                name=unescape(link).split('#')[0]
                if name and '://' not in name:
                    self.assertTrue((path.parent/name).exists(),f'{path.name} -> {name}')
