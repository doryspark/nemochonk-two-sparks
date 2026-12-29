"""Generate the fixed shard layout for the pinned preview revision."""
import json
import struct
from pathlib import Path
from layout import ITEM, HALF, SCALE, PACK

REVISION = '9f04c09b0444936bcae65aff4709310582a5650a'
META = Path(__file__).resolve().parents[1] / 'meta'
LAYERS = [5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,
          47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86]
LIMIT = 5632 * 2048
N = 8
SIZE = [110301664214, 111484483136]
DIGEST = ['fc7aaf3c01278e8df6ee33aca4fe212035999e241353252848f5036ee2077e32',
          'd76dc64dd8a98f5041852b4fc82a7ea0279b2a0b457020a83ce91e3eaa527860']

def file(name):
    return json.loads((META / (name + '.json')).read_text())

L = file('layout')
T = sum(L['tariff'], [])
IDS = [sorted(a+b) for a,b in zip(L['packed'], file('additions'), strict=True)]
assert sorted(sum(IDS, [])) == list(range(18432))

def parts(layer,i):
    name='mtp_layers.0' if layer is None else 'layers.'+str(layer)
    for j,(r,c) in enumerate(((7168,1536),(1536,7168)),1):
        k=f'{name}.experts.{i}.w{j}.weight'
        yield (k,'U8',[r,c//2],PACK)
        yield (k+'_scale','U8',[r,c//32],SCALE)
def plans(i,mini):
    # Each row: group, encoding, numerical id, offset in original key, useful bytes, original schema
    rows=[]
    if i==1:
        for g,name in enumerate(('dense','vision','mtp')):
            seen=set()
            for j,key in enumerate(file(name)):
                k,t,shape,n=key
                bf=g<2 and t=='BF16' and n>=1<<20 and k not in ('output.weight','gate.weight') and not k.endswith('.gate.weight')
                mode='bf' if bf else 'raw'
                if mini and (mode in seen or n>LIMIT):continue
                seen.add(mode)
                for off in range(0,n,LIMIT):
                    rows.append([g,mode,j,off,min(n-off,LIMIT),[key]])
    else:
        for j in range(N if mini else 512):
            rows.append([3,'bank',j,0,ITEM,list(map(list,parts(None,j)))])
    for k in (IDS[i-1][:N] if mini else IDS[i-1]):
        rows.append([4,'text',k,0,ITEM,list(map(list,parts(LAYERS[k//512],k%512)))])
    return rows
def batches(rows):
    b=[]
    for r in rows:
        if b and (len(b)==N or b[0][0]!=r[0]):
            yield b
            b=[]
        b.append(r)
    if b:yield b
def counts(rows):
    return [sum(len(r[5]) for r in rows if not r[3]),sum(r[4] for r in rows),sum(r[0]==4 for r in rows),len(rows)]
