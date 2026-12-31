// blind seed search: score(seed) = sum_k w_k * noise_k(seed) over the K latent cells with the largest |value|; in stages: a seed goes on only above the stage's cut
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#define B 512
static inline void noise(const uint32_t*restrict s,uint32_t idx,float*restrict o,int n){
  uint32_t a[B],b[B];
  #pragma omp simd
  for(int i=0;i<n;i++){ uint32_t c0=0,c1=0,c2=idx,c3=0,k0=s[i],k1=0;
    for(int r=0;r<10;r++){ uint64_t p0=(uint64_t)c0*0xD2511F53u,p1=(uint64_t)c2*0xCD9E8D57u;
      uint32_t n0=(uint32_t)(p1>>32)^c1^k0,n2=(uint32_t)(p0>>32)^c3^k1; c1=(uint32_t)p1;c3=(uint32_t)p0;c0=n0;c2=n2;k0+=0x9E3779B9u;k1+=0xBB67AE85u;}
    a[i]=c0;b[i]=c1;}
  #pragma omp simd
  for(int i=0;i<n;i++){ float u=a[i]*2.3283064365386963e-10f+1.1641532e-10f,v=b[i]*2.3283064365386963e-10f*6.2831853f; o[i]=sqrtf(-2.f*logf(u))*sinf(v);}
}
int main(int c,char**v){ // weights file: int32 S,K then S*(int32 cells,float cut) then K*(int32 idx,float w); the last stage has all K cells ; lo hi
  FILE*f=fopen(v[1],"rb");int S,K;if(!f||fread(&S,4,1,f)!=1||fread(&K,4,1,f)!=1)return 1;
  int*sk=malloc(4*S),*id=malloc(4*K);float*cut=malloc(4*S),*w=malloc(4*K);
  for(int i=0;i<S;i++)if(fread(sk+i,4,1,f)!=1||fread(cut+i,4,1,f)!=1)return 1;
  for(int i=0;i<K;i++)if(fread(id+i,4,1,f)!=1||fread(w+i,4,1,f)!=1)return 1;
  if(sk[S-1]!=K)return 1;
  double n=0;for(int k=0,j=0;k<K;k++){n+=w[k]*w[k];while(j<S&&k+1==sk[j]){cut[j]*=sqrt(n);j++;}} // cuts in standard deviations of a wrong seed's sum
  uint64_t lo=strtoull(v[2],0,10),hi=strtoull(v[3],0,10);double top[5]={-99,-99,-99,-99,-99};uint32_t ts[5]={0};double t=omp_get_wtime();
  #pragma omp parallel for schedule(dynamic,64)
  for(uint64_t b=lo/B;b<(hi+B-1)/B;b++){ uint32_t s[B];float z[B],q[B]={0};int m=B,k=0;for(int i=0;i<B;i++)s[i]=(uint32_t)(b*B+i);
    for(int j=0;j<S&&m;j++){ for(;k<sk[j];k++){noise(s,id[k],z,m);for(int i=0;i<m;i++)q[i]+=w[k]*z[i];}
      int r=0;for(int i=0;i<m;i++)if(q[i]>cut[j]){s[r]=s[i];q[r++]=q[i];} m=r;}
    for(int i=0;i<m;i++){double y=q[i]/sqrt(n);
      #pragma omp critical
      if(y>top[4]){int j=4;while(j>0&&top[j-1]<y){top[j]=top[j-1];ts[j]=ts[j-1];j--;} top[j]=y;ts[j]=s[i];}}}
  t=omp_get_wtime()-t;printf("%.1f s, %.1f M seeds/s |",t,(hi-lo)/t/1e6);for(int j=0;j<5;j++)printf(" %u:%.2f",ts[j],top[j]);puts("");return 0;}
