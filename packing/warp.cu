struct P20 {const unsigned char* b[20];};
// E8M0: 42 warps of 32x256. FP4: 336 warps of 32x1024.
// One stream per warp, 32 independent rANS states. Renormalize at most once.
// Packed inverse entry = symbol | (frequency<<8) | (slot-lo)<<17.
constexpr unsigned LOW=1u<<23;
constexpr int PACKED=5505024, SCALARS=344064, STRIDE=5849088;
__device__ __forceinline__ unsigned ctx8(const byte *hdr,const byte *sc,int g,int l,bool down){
    unsigned k=min(4,max(0,int(sc[g])-117));
    if(down && ((((const unsigned*)(hdr+6144))[g%224]>>l)&1))k=5;
    return k;
}
template<bool SC>
__device__ void compress8(const byte *a,const byte *hdr,const unsigned *tab,byte *work,int *lens,int down){
    constexpr int K=SC?256:1024;
    int lane=threadIdx.x%32, w=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(w>=(SC?42:336))return;
    unsigned x=LOW;
    byte *end=work+(w+1)*(128+K*32);
    int p=0;
    #pragma unroll 4
    for(int j=K-1;j>=0;j--){
        int g=w*K+j;
        unsigned s=SC?a[PACKED+32*g+lane]:(a[16*g+lane/2]>>(4*(lane&1)))&15;
        unsigned k=SC?0:ctx8(hdr,a+PACKED,g,lane,down);
        unsigned info=tab[(SC?96:k*16)+s],f=info&511;
        bool emit=x>=LOW*f;
        unsigned m=__ballot_sync(FULLMASK,emit);
        p-=__popc(m);
        if(emit){
            end[p+__popc(m&((1u<<lane)-1))]=x;
            x>>=8;
        }
        unsigned q=x/f;
        x=q*256+(x-q*f)+(info>>16);
    }
    int n=(3-p)&~3;
    ((unsigned*)(end-n-128))[lane]=x;
    // compact() moves the trailing valid bytes to follow the states
    if(!lane)lens[w]=128-p;
}
extern "C" __global__ void emit8(const byte* a,const byte *h,const unsigned *tab,byte *work,int *lens,int down,int sc){
    if(sc)compress8<true>(a,h,tab,work,lens,down);
    else compress8<false>(a,h,tab,work,lens,down);
}
extern "C" __global__ void compact(const byte* work,const int* lens,const int *ends,byte* dst,int sc){
    int w=blockIdx.x,i=threadIdx.x,n=lens[w],span=(n+3)&~3;
    int head=sc?1024:7040,at=head+(sc?42:336)*4+ends[w]-span;
    const byte* p=work+(w+1)*(128+(sc?8192:32768));
    if(i==0)((int*)(dst+head))[w]=at;
    dst[at+i]=p[i-span];
    for(int j=i+128;j<span;j+=128)dst[at+j]=j<n?p[j-n]:0;
}
template<bool SC,bool DOWN>
__device__ void decode8(P20 p,unsigned raws,byte* out,unsigned* fail){
    constexpr int K=SC?256:1024, W=SC?42:336, HEAD=SC?1024:7040;
    int lane=threadIdx.x%32,w=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(w>=W)return;
    const byte* h=p.b[blockIdx.y];
    byte* a=out+STRIDE*blockIdx.y;
    if(raws>>blockIdx.y&1){
        constexpr int B=SC?SCALARS:PACKED;
        for(int j=w*32+lane;j<B/4;j+=W*32)
            ((unsigned*)(a+(SC?PACKED:0)))[j]=((const unsigned*)h)[j];
        return;
    }
    int at=((const int*)(h+HEAD))[w];
    unsigned x=((const unsigned*)(h+at))[lane];
    int ptr=at+128;
    #pragma unroll 8
    for(int j=0;j<K;j++){
        int g=w*K+j;
        unsigned k=SC?0:ctx8(h,a+PACKED,g,lane,DOWN);
        unsigned info=((const unsigned*)h)[256*k+(x&255)];
        unsigned sym=info&255;
        x=((info>>8)&511)*(x>>8)+(info>>17);
        if(SC)a[PACKED+32*g+lane]=sym;
        else {
            unsigned hi=__shfl_xor_sync(FULLMASK,sym,1);
            if(!(lane&1))a[16*g+lane/2]=sym|(hi<<4);
        }
        bool take=x<LOW;
        unsigned m=__ballot_sync(FULLMASK,take);
        if(take)x=(x<<8)|h[ptr+__popc(m&((1u<<lane)-1))];
        ptr+=__popc(m);
    }
    if(x!=LOW || (w+1<W && ((ptr+3)&~3)!=((const int*)(h+HEAD))[w+1]))atomicAdd(fail,1u);
}
extern "C" __global__ void read8(P20 p,unsigned raws,byte* out,unsigned* fail,int scale){
    if(scale)decode8<true,false>(p,raws,out,fail);
    else if(blockIdx.y&1)decode8<false,true>(p,raws,out,fail);
    else decode8<false,false>(p,raws,out,fail);
}
