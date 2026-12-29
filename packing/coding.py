import pack,torch,ctypes as C
from schema import *
from pack import ptr,I,P,cuda
BF=torch.bfloat16
q=torch.cuda
def init():
    if not hasattr(pack,'mod'):
        pack.mod=pack.Module()
def tensor(view):
    return torch.frombuffer(view,dtype=torch.uint8)
def mem(t):
    return memoryview(t.cpu().numpy()).cast('B')
def seal(x,bf):
    n=x.numel()
    assert n%128==0 and 0<n<=LIMIT//2
    head=((n+511)//512)*4
    limit=head+(n//128)*(64 if bf else 32)
    tmp=torch.zeros(limit,dtype=torch.int32,device='cuda')
    counts=cuda(n//128,dtype=torch.int32)
    def run(v,write):
        pack.mod.call('seal',n//4,1,ptr(x),I(n),ptr(tmp),ptr(v),I(write),I(bf))
    run(counts,0)
    ends=counts.cumsum(0,dtype=torch.int32)+head
    size=ends[-1].item()
    assert head<=size<=limit<4<<20
    run(ends-counts,1)
    return tmp[:size].view(torch.uint8)
def fixed(mode,buf):
    if mode=='raw':return buf
    x=tensor(buf).cuda()
    if mode=='bf':return mem(seal(x.view(BF),1))
    assert mode=='bank'
    x=x.view(2,HALF)
    return mem(torch.cat([x[:,:PACK].flatten(),seal(x[:,PACK:].contiguous().flatten(),0)]))
def encode(group,raw):
    if group[0][1]=='text':
        x=tensor(raw).view(len(group),ITEM)
        output=[]
        for r,(p,d) in zip(group,pack.Bundle(x).rows,strict=True):
            assert len(p)==T[r[2]]
            output.append((mem(p),list(d)))
        return output
    out=[]
    at=0
    for r in group:
        n=r[4]
        out.append((fixed(r[1],raw[at:at+n]),[]))
        at+=n
    assert at==len(raw)
    return out
def decode(group,encoded):
    if group[0][1]=='text':
        rows=[]
        for r,(v,d) in zip(group,encoded,strict=True):
            desc=list(struct.unpack_from('<4i',v))
            assert desc==d and len(v)==128+sum(map(abs,d))==T[r[2]] and not any(v[16:128])
            rows.append((tensor(v).cuda(),desc))
        return [mem(t) for t in pack.decode(rows).cpu()]
    out=[]
    for r,(buf,d) in zip(group,encoded,strict=True):
        n=r[4]
        if r[1]=='raw':
            out.append(buf)
            continue
        x=tensor(buf).cuda()
        if r[1]=='bf':
            y=cuda(n)
            pack.mod.call('openbf',n//8,1,ptr(x),I(n//2),ptr(y),I(0))
        else:
            assert r[1]=='bank'
            sc=cuda(2*SCALE)
            addr=(P*10)(x[2*PACK:].data_ptr())
            pack.mod.call('opensc',2*SCALE//4,1,addr,I(2*SCALE),ptr(sc))
            y=torch.cat([x[:2*PACK].view(2,PACK),sc.view(2,SCALE)],dim=1)
        out.append(mem(y))
    return out
