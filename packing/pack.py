"""S04 signed masked rANS packets. Four independent integer segments, 128-byte alignment."""
from warp_module import Module,P
import struct,torch
from layout import HALF,PACK,SCALE as SC,ITEM
import ctypes as ct
I=ct.c_int
q=torch.cuda
host=ct.CDLL('./watch.so')
host.headers.restype=None
def buf(*dims,device='cpu',dtype=torch.uint8):return torch.empty(dims,device=device,dtype=dtype)
def cuda(*dims,dtype=torch.uint8):return buf(*dims,device='cuda',dtype=dtype)
def ptr(x):return P(x.data_ptr())
def align(n):return (n+127)//128*128
class Bundle:
    def __init__(self,raw):
        global mod
        if 'mod' not in globals():
            q.init()
            cuda(1).zero_()
            q.synchronize()
            mod=Module()
        n=len(raw)
        assert 1<=n<=10 and raw.shape==(n,ITEM) and raw.dtype==torch.uint8 and raw.is_contiguous() and not raw.is_cuda
        header=buf(2*n,8064)
        tables=buf(2*n,352,dtype=torch.int32)
        host.headers(n,ptr(raw),ptr(header),ptr(tables))
        hdr=header.cuda()
        enc=tables.cuda()
        raw=raw.cuda()
        self.rows=[]
        work=cuda(336*(32768+128))
        tmp=cuda(2*PACK+100000)
        for i,r in enumerate(raw):
            record=[]
            sizes=[]
            for j,a in enumerate(r.view(2,HALF)):
                h=hdr[2*i+j]
                table=enc[2*i+j]
                for sc in [0,1]:
                    x=a[PACK:] if sc else a[:PACK]
                    n=42 if sc else 336
                    lens=cuda(n,dtype=torch.int32)
                    mod.call('emit8',n*32,1,*map(ptr,(a,h,table,work,lens)),I(j),I(sc))
                    ends=((lens+3)&-4).cumsum(0,dtype=torch.int32)
                    hd=h[7040:] if sc else h[:7040]
                    size=len(hd)+4*n+ends[-1].item()
                    assert len(hd)+132*n<=size<=tmp.numel()
                    sizes.append(size)
                    plain=size>=len(x)
                    if plain:y=x
                    else:
                        tmp[:len(hd)].copy_(hd)
                        mod.call('compact',128*n,1,*map(ptr,(work,lens,ends,tmp)),I(sc))
                        y=tmp[:size]
                    b=cuda(align(len(y))).zero_()
                    b[:len(y)].copy_(y)
                    record.append((b,plain))
            # Signed lengths encode raw fallback; first 128 bytes include directory.
            desc=tuple(-len(v) if plain else len(v) for v,plain in record)
            meta=buf(128).zero_()
            struct.pack_into('<4i',meta.numpy(),0,*desc)
            self.rows.append((torch.cat([meta.cuda()]+[v for v,_ in record]),desc))
def decode(rows):
    assert 1<=len(rows)<=10
    y=cuda(len(rows),ITEM)
    fail=torch.zeros(1,dtype=torch.int32,device='cuda')
    args=[[],[]]
    for x,desc in rows:
        assert x.is_contiguous() and x.is_cuda and len(desc)==4
        off=128
        for k,n in enumerate(desc):
            assert 0<abs(n)<=(PACK,SC)[k%2] and n%128==0
            args[k%2].append((x.data_ptr()+off,n<0))
            off+=abs(n)
        assert off==len(x)
    for sc in [1,0]:
        pages=(P*20)(*(a for a,_ in args[sc]))
        plain=sum(int(v)<<k for k,(_,v) in enumerate(args[sc]))
        mod.call('read8',(42 if sc else 336)*32,len(args[sc]),pages,I(plain),ptr(y),ptr(fail),I(sc))
    assert fail.item()==0
    return y
def test():
    r=buf(1,ITEM).fill_(136)
    r.view(2,HALF)[:,PACK:].fill_(119)
    r[0,PACK-1]=0x07
    rows=Bundle(r).rows
    y=decode(rows).cpu()
    assert torch.equal(y,r)
    y[0,0]^=8
    assert not torch.equal(y,r)
