"""Small NVRTC launcher derived from c16, no disk cache."""
import ctypes as C
from pathlib import Path
import torch
SRC=b'struct P { const unsigned char *b[10]; };\n'+Path('codec.cu').read_bytes()+Path('warp.cu').read_bytes()
def ok(rc):
    if rc:raise RuntimeError('CUDA API error',rc)
P=C.c_void_p
class Module:
    def __init__(self):
        nv=C.CDLL('/usr/local/cuda/lib64/libnvrtc.so.13')
        self.cu=cu=C.CDLL('libcuda.so.1')
        prog=P()
        ok(nv.nvrtcCreateProgram(C.byref(prog),SRC,b'pairs.cu',0,None,None))
        try:
            options=(C.c_char_p*1)(b'--gpu-architecture=sm_121')
            rc=nv.nvrtcCompileProgram(prog,1,options)
            n=C.c_size_t()
            if rc:
                ok(nv.nvrtcGetProgramLogSize(prog,C.byref(n)))
                e=C.create_string_buffer(n.value)
                ok(nv.nvrtcGetProgramLog(prog,e))
                raise RuntimeError(e.value)
            ok(nv.nvrtcGetCUBINSize(prog,C.byref(n)))
            code=C.create_string_buffer(n.value)
            ok(nv.nvrtcGetCUBIN(prog,code))
        finally:
            ok(nv.nvrtcDestroyProgram(C.byref(prog)))
        self.module=P()
        ok(cu.cuModuleLoadData(C.byref(self.module),code))
        self.fns={}
    def call(self,name,n,batch,*args):
        if name not in self.fns:
            fn=P()
            ok(self.cu.cuModuleGetFunction(C.byref(fn),self.module,name.encode()))
            self.fns[name]=fn
        v=(P*len(args))(*(C.addressof(a) for a in args))
        ok(self.cu.cuLaunchKernel(self.fns[name],(n+127)//128,batch,1,128,1,1,0,
            P(torch.cuda.current_stream().cuda_stream),v,None))
