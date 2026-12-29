// A warp transposes 4 x 32 unsigned deltas into bit planes. All strides
// and offsets count 32-bit words. In BF16 mode the sign and mantissa
// are a byte plane per value. No arithmetic on floating-point data.
typedef unsigned char byte;
typedef unsigned short u16;
#define FULLMASK 0xffffffffu
template<bool BF>
__device__ void pack128(const byte *src, int n, unsigned *dst, unsigned *lengths,int write) {
    int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if(warp*128>=n) return;
    int lo=255,hi=0;
    unsigned e[4],side=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int i=warp*128+32*j+lane;
        unsigned v=i<n ? (BF? ((const u16*)src)[i]:src[i]) : 0;
        e[j]=BF?(v>>7)&255:v;
        side|=((v&127)|((v>>8)&128))<<(8*j);
        if(i<n){ lo=min(lo,(int)e[j]);hi=max(hi,(int)e[j]); }
    }
    lo=__reduce_min_sync(FULLMASK,lo);
    hi=__reduce_max_sync(FULLMASK,hi);
    int bits=32-__clz(hi-lo);
    unsigned at=0;
    if(!lane){
        if(!write)lengths[warp]=(BF?32:0)+4*bits;
        else { at=lengths[warp];
        dst[warp]=((at/4)<<12)|(bits<<8)|lo; }
    }
    if(!write)return;
    at=__shfl_sync(FULLMASK,at,0);
    if(BF) dst[at+lane]=side;
    for(int k=0;k<bits;k++){
        #pragma unroll
        for(int j=0;j<4;j++){
            unsigned word=__ballot_sync(FULLMASK,((e[j]-lo)>>k)&1);
            if(lane==4*k+j) dst[at+(BF?32:0)+4*k+j]=word;
        }
    }
}
template<bool BF>
__device__ void expand128(const unsigned *src,int n,byte *dst,int base) {
    int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(warp*128>=n) return;
    unsigned h=src[warp+base], off=(h>>12)*4,bits=(h>>8)&15;
    unsigned side=BF?src[off+lane]:0;
    unsigned word=lane<bits*4 ? src[off+(BF?32:0)+lane] : 0;
    unsigned v=0;
    for(unsigned k=0;k<bits;k++){
        unsigned m=0;
        #pragma unroll
        for(int j=0;j<4;j++)
            m|=((__shfl_sync(FULLMASK,word,4*k+j)>>lane)&1)<<(8*j);
        v|=m<<k;
    }
    v+=(h&255)*0x01010101u;
    #pragma unroll
    for(int j=0;j<4;j++){
        int i=warp*128+32*j+lane;
        unsigned e=(v>>(8*j))&255, b=(side>>(8*j))&255;
        if(i<n){
            if(BF) ((u16*)dst)[i]=(e<<7)|(b&127)|((b&128)<<8);
            else dst[i]=e;
        }
    }
}
extern "C" __global__ void seal(const byte *src,int n,unsigned *dst,unsigned *lengths,int write,int bf){
    if(bf) pack128<true>(src,n,dst,lengths,write); else pack128<false>(src,n,dst,lengths,write);
}
extern "C" __global__ void openbf(const unsigned *src,int n,byte *dst,int base){
    expand128<true>(src,n,dst,base);
}
extern "C" __global__ void opensc(P p,int n,byte *dst){
    expand128<false>((const unsigned*)p.b[blockIdx.y],n,dst+blockIdx.y*n,0);
}
