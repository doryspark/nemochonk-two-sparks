#include <array>
#include <cstdint>
#include <cmath>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cassert>
#include <string>
#include <map>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
using namespace std;
using U=uint8_t;
using V=vector<U>;
constexpr unsigned B=12,M=1<<B,L=1<<23;
struct Table{
 unsigned cnt[256]={},sum=0,fr[256]={},lo[256]={};
 U inv[M];
};
// CPU reference. Table::prep and normalized-state rules from full/alltest.cpp.
// Integer symbols only. Input is a contiguous, untiled 11698176-byte record.
#include <omp.h>
constexpr int P=5505024,S=344064,H=P+S,E=2*H;
struct Record {uint64_t offset; uint32_t length,mode;};
static_assert(sizeof(Record)==16);
struct Stat {int fp,sc,cols,neg,signs,h0,h1,hs,lo,hi,flip;};
static_assert(sizeof(Stat)==44);
constexpr int AUX=6*256*4+896+1024;
static unsigned code(const U* a,int i){return (a[i/2]>>((i&1)*4))&15;}
static void count(Table& r,unsigned c){++r.cnt[c];++r.sum;}
static void table8(const Table& r,int n,unsigned* dst){
 // Largest component absorbs shortfalls. Decrease current largest on overflow.
 unsigned f[256]={},a=0;
 if(!r.sum) {memset(dst,0,1024);return;}
 for(int j=0;j<n;j++)if(r.cnt[j]){f[j]=max(1u,unsigned((uint64_t(r.cnt[j])*256+r.sum/2)/r.sum));a+=f[j];}
 while(a>256){auto v=max_element(f,f+n);assert(*v>=2);--*v;--a;}
 *max_element(f,f+n)+=256-a;
 int b=0;
 for(int j=0;j<n;j++){
   for(unsigned l=0;l<f[j];l++)dst[b+l]=j|(f[j]<<8)|(l<<17);
   b+=f[j];
 }
 assert(b==256);
}
static void make_enc(const unsigned* src,unsigned* dst,int n){
 memset(dst,0,n*4);
 for(int j=0;j<256;j++)if(src[j] && !(src[j]>>17))dst[src[j]&255]=((src[j]>>8)&511)|(j<<16);
}
static void encode_one(const U* a,U* out,Record* d,Stat& r,U* hdr,unsigned* enc,bool second,bool apply){
 // U8 header for warp streams. Encoder-only tables are separate.
 U* flags=hdr+6144;
 memset(flags,0,896);
 r={};r.lo=255;
 if(second){
   unsigned char live[3584]={};
   for(int j=0;j<1536;j++)for(int i=0;i<3584;i++)live[i]|=a[j*3584+i];
   for(int i=0;i<7168;i++)if(!(code(live,i)&7)){flags[i>>3]|=1<<(i&7);r.cols++;}
 }
 vector<Table> u(6);
 for(int g=0;g<S;g++){
   int v=a[P+g];count(u[5],v); // overwritten below; use separate scale table
   int k=clamp(v-117,0,4);
   for(int j=0;j<32;j++){
     int i=g*32+j;
     if(second && (flags[(i%7168)>>3]>>(i&7)&1)) continue;
     count(u[k],code(a,i));
   }
 }
 Table scale=u[5];u[5]=Table{};
 count(u[5],0);count(u[5],8);
 for(int k=0;k<6;k++){
   auto t=(unsigned*)hdr+256*k;table8(u[k],16,t);make_enc(t,enc+16*k,16);
 }
 auto lut=(unsigned*)(hdr+7040);table8(scale,256,lut);make_enc(lut,enc+96,256);
}
extern "C" void headers(int n,const U* raw,U* hdr,unsigned* enc){
 assert(n>0 && n<=10);
 #pragma omp parallel for num_threads(8) schedule(dynamic)
 for(int j=0;j<2*n;j++){
   Stat r;
   encode_one(raw+j*H,nullptr,nullptr,r,hdr+j*AUX,enc+j*352,j%2,true);
 }
}
