"""Vocabulary table for the output rules. usage: make_table.py tekken.json OUT"""
import base64, hashlib, json, struct, sys

KNOWN = {'27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c': '8fa05c83426cadb0c3ff5a7914d4f546eb455e40e384798139fe3cbd894b3aea'}  # tekken.json -> table used in the tests


def main(src, out):
    raw = open(src, 'rb').read(); t = json.loads(raw); c = t['config']
    n, ns = c['default_vocab_size'], c['default_num_special_tokens']
    special = [None] * ns
    for x in t['special_tokens']:
        s = x['token_str']
        special[x['rank']] = ('<' + s[1:-1] + '>' if s.startswith('[') and s.endswith(']') else s).encode()  # llguidance knows special tokens as <NAME>
    tokens = special + [None] * (n - ns)
    for x in t['vocab']:
        if x['rank'] < n - ns:
            tokens[ns + x['rank']] = base64.b64decode(x['token_bytes'])
    assert None not in tokens, 'tekken.json is incomplete'
    pattern, eos = c['pattern'].encode(), special.index(b'</s>')
    b = b'NCTK1\n' + struct.pack('<IIII', n, ns, eos, len(pattern)) + pattern + struct.pack(f'<{n}I', *map(len, tokens)) + b''.join(tokens)
    want = KNOWN.get(hashlib.sha256(raw).hexdigest())
    if want is None:
        print('note: this tekken.json is not the tested one')
    elif hashlib.sha256(b).hexdigest() != want:
        sys.exit('the table differs from the tested one')
    open(out, 'wb').write(b); print(out, len(b), 'bytes')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
