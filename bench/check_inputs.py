"""Tokenizer-only checks for the published synthetic prompts. No inference or SSH."""
import json
from pathlib import Path
import r05

data = Path(__file__).resolve().parents[1] / 'results/r05'
cold = r05.make_doc_lines(int(250000 / 32.5), 31, 913, 487, 'REL-256K-COLD')
count = r05.exact_prompt_len([{'role': 'user', 'content': cold}])
assert count == 312707, count
print('Cold corpus:', count)
runs = json.loads((data/'elastic.json').read_text())['sharded']
for key, record in {**runs['boundary'], **runs['batches']}.items():
    label = key.upper().replace('4095_STREAM', '4095_STR').replace('4096_NONSTREAM', '4096_NS')
    label = label.replace('4097_TOKENS_FILE', '4097_FILE').replace('8192_ADMIT', 'SUM8192')
    label = label.replace('8193_FALLBACK', 'SUM8193').replace('4850_FILE', '4850')
    lengths = []
    for i in range(record['batch']):
        code = f"{label}-{i:02d}-{(i * 53 + 17) % 97:02d}"
        doc, length = r05.make_exact_tok_doc(record['target_prompt_tokens'], 700+i, 100+i*7, 200+i*11, code)
        lengths.append(length)
    print(label, min(lengths), max(lengths))
    assert [min(lengths), max(lengths)] == record['prechecked_prompt_range']
