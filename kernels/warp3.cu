// Warp per output row, packed uint32 bitplanes, 8-entry antisymmetric LUT4.
// Independent CUDA implementation; no cuBLAS/cuSPARSE includes.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float lookup(const float* tab, int code, int p) {
    int ix=(code&8)?15-code:code;
    float v=tab[(p*8+ix)^((p>>3)&31)];
    return code&8?-v:v;
}
__device__ __forceinline__ float part(const uint32_t* w,const float* tab,int words,int bits,int lane,int basep) {
    float a=0.f,b=0.f,c=0.f;
    // Each lane reads a contiguous 32-bit word = 32 binary weights.
    for(int j=lane;j<words;j+=32) {
        uint32_t q=w[j];
        #pragma unroll
        for(int d=0;d<8;++d) a+=lookup(tab,(q>>(4*d))&15,basep+j*8+d);
        if(bits>=2){
            q=w[words+j];
            #pragma unroll
            for(int d=0;d<8;++d) b+=lookup(tab,(q>>(4*d))&15,basep+j*8+d);
        }
        if(bits==3){
            q=w[2*words+j];
            #pragma unroll
            for(int d=0;d<8;++d) c+=lookup(tab,(q>>(4*d))&15,basep+j*8+d);
        }
    }
    return bits==3?a+2.f*b+4.f*c:a+2.f*b;
}

__device__ __forceinline__ int popdot(uint32_t q,const int* a) {
    int s=0;
    #pragma unroll
    for(int b=0;b<7;++b)s+=__popc(q&static_cast<uint32_t>(a[b]))*(1<<b);
    s-=__popc(q&static_cast<uint32_t>(a[7]))*128;
    return 2*s-a[8];
}
__device__ __forceinline__ float part_pop(const uint32_t* w,const int* tab,int words,int bits,int lane) {
    float acc=0.f;
    for(int j=lane;j<words;j+=32){
        const int* a=tab+j*10;
        int z=popdot(w[j],a);
        if(bits>=2)z+=2*popdot(w[words+j],a);
        if(bits==3)z+=4*popdot(w[2*words+j],a);
        acc=fmaf(static_cast<float>(z),__int_as_float(a[9]),acc);
    }
    return acc;
}

template<int WARPS,int RP,bool SHARED,bool POP>
__global__ void fused(const uint32_t* __restrict__ p,const half* __restrict__ a,const float* __restrict__ lut,
        const int* __restrict__ map,const int* __restrict__ gr,half* __restrict__ y,
        int n,int np,int nb,int kt,int groups,int k0,int k1,int b0,int b1) {
    extern __shared__ __align__(16) unsigned char smem[];
    float* table=reinterpret_cast<float*>(smem);
    const int t=threadIdx.x,lane=t&31,warp=t>>5,m=blockIdx.y;
    const int start=blockIdx.x*(WARPS*RP),g=gr[start/32];
    const int nt=POP?kt/32*10:kt*2;
    const float* src=lut+(static_cast<int64_t>(m)*groups+g)*nt;
    const float* tab=src;
    if constexpr(SHARED){
        // Aligned float4 copy, reused by all output rows in CTA.
        const float4* s4=reinterpret_cast<const float4*>(src);
        float4* d4=reinterpret_cast<float4*>(table);
        // nt is always divisible by 4 for LUT, but may not be for tiny A8 shapes.
        if constexpr(POP){
            for(int i=t;i<nt;i+=WARPS*32)reinterpret_cast<int*>(table)[i]=reinterpret_cast<const int*>(src)[i];
        }else{
            for(int i=t;i<nt/4;i+=WARPS*32)d4[i]=s4[i];
        }
        __syncthreads();tab=table;
    }
    #pragma unroll
    for(int r=0;r<RP;++r){
        int row=start+warp+r*WARPS;
        if(row>=np)continue;
        int id=map[row];if(id<0)continue; // warp-uniform
        const uint32_t* w=p+static_cast<int64_t>(row)*nb;
        float v;
        if constexpr(POP){
            const int* at=reinterpret_cast<const int*>(tab);
            v=part_pop(w,at,k0/32,b0,lane)*__half2float(a[2*row]);
            if(k1)v+=part_pop(w+b0*k0/32,at+k0/32*10,k1/32,b1,lane)*__half2float(a[2*row+1]);
        }else{
            v=part(w,tab,k0/32,b0,lane,0)*__half2float(a[2*row]);
            if(k1)v+=part(w+b0*k0/32,tab,k1/32,b1,lane,k0/4)*__half2float(a[2*row+1]);
        }
        #pragma unroll
        for(int d=16;d;d>>=1)v+=__shfl_down_sync(0xffffffff,v,d);
        if(lane==0)y[static_cast<int64_t>(m)*n+id]=__float2half_rn(v);
    }
}

// Row-tiled POP: reuse each activation bitplane across RP vocabulary rows.
// Preserve per-row word order, FMA order, and final FP16 rounding of fused POP.
// An optional tuning candidate: extra registers may hurt some shapes/GPUs.
template<int RP>
__device__ __forceinline__ void part_pop_rows(const uint32_t* const (&w)[RP],
        const bool (&valid)[RP], const int* tab, int words, int bits, int lane,
        float (&acc)[RP]) {
    for(int j=lane;j<words;j+=32) {
        const int* a=tab+j*10;
        uint32_t q0[RP],q1[RP],q2[RP]; int sum0[RP]={},sum1[RP]={},sum2[RP]={};
        #pragma unroll
        for(int r=0;r<RP;++r){
            q0[r]=valid[r]?w[r][j]:0;
            q1[r]=(valid[r]&&bits>=2)?w[r][words+j]:0;
            q2[r]=(valid[r]&&bits==3)?w[r][2*words+j]:0;
        }
        #pragma unroll
        for(int b=0;b<8;++b){
            uint32_t plane=static_cast<uint32_t>(a[b]);
            int mult=b==7?-128:(1<<b);
            #pragma unroll
            for(int r=0;r<RP;++r){
                sum0[r]+=__popc(q0[r]&plane)*mult;
                if(bits>=2)sum1[r]+=__popc(q1[r]&plane)*mult;
                if(bits==3)sum2[r]+=__popc(q2[r]&plane)*mult;
            }
        }
        int asum=a[8];float scale=__int_as_float(a[9]);
        #pragma unroll
        for(int r=0;r<RP;++r){
            int z=2*sum0[r]-asum;
            if(bits>=2)z+=2*(2*sum1[r]-asum);
            if(bits==3)z+=4*(2*sum2[r]-asum);
            acc[r]=fmaf(static_cast<float>(z),scale,acc[r]);
        }
    }
}

template<int WARPS,int RP,bool SHARED>
__global__ void fused_pop_reuse(const uint32_t* __restrict__ p,const half* __restrict__ a,
        const int* __restrict__ lut,const int* __restrict__ map,const int* __restrict__ gr,
        half* __restrict__ y,int n,int np,int nb,int kt,int groups,int k0,int k1,int b0,int b1){
    extern __shared__ __align__(16) unsigned char smem[];
    const int t=threadIdx.x,lane=t&31,warp=t>>5,m=blockIdx.y;
    const int start=blockIdx.x*(WARPS*RP),g=gr[start/32],nt=kt/32*10;
    const int* src=lut+(static_cast<int64_t>(m)*groups+g)*nt;
    const int* tab=src;
    if constexpr(SHARED){
        int* dst=reinterpret_cast<int*>(smem);
        for(int i=t;i<nt;i+=WARPS*32)dst[i]=src[i];
        __syncthreads();tab=dst;
    }
    const uint32_t* ptr[RP]; bool valid[RP]; int ids[RP],rows[RP];
    float u[RP]={},v[RP]={};
    #pragma unroll
    for(int r=0;r<RP;++r){
        rows[r]=start+warp+r*WARPS;
        ids[r]=rows[r]<np?map[rows[r]]:-1;
        valid[r]=ids[r]>=0;
        ptr[r]=p+static_cast<int64_t>(valid[r]?rows[r]:0)*nb;
    }
    part_pop_rows<RP>(ptr,valid,tab,k0/32,b0,lane,u);
    if(k1){
        #pragma unroll
        for(int r=0;r<RP;++r)ptr[r]+=b0*k0/32;
        part_pop_rows<RP>(ptr,valid,tab+k0/32*10,k1/32,b1,lane,v);
    }
    #pragma unroll
    for(int r=0;r<RP;++r){
        if(!valid[r])continue;
        float z=u[r]*__half2float(a[2*rows[r]]);
        if(k1)z+=v[r]*__half2float(a[2*rows[r]+1]);
        #pragma unroll
        for(int d=16;d;d>>=1)z+=__shfl_down_sync(0xffffffff,z,d);
        if(!lane)y[static_cast<int64_t>(m)*n+ids[r]]=__float2half_rn(z);
    }
}

// M-tiled POP route: one packed weight load serves MT tokens.
// All activation bitplanes are staged in shared memory, per token and group.
template<int MT>
__device__ __forceinline__ void part_multi(const uint32_t* w,const int* tab,int words,int bits,int lane,int nt,float (&acc)[MT]) {
    for(int j=lane;j<words;j+=32){
        uint32_t q0=w[j],q1=bits>=2?w[words+j]:0,q2=bits==3?w[2*words+j]:0;
        #pragma unroll
        for(int t=0;t<MT;++t){
            const int* a=tab+t*nt+j*10;
            int z=popdot(q0,a);if(bits>=2)z+=2*popdot(q1,a);if(bits==3)z+=4*popdot(q2,a);
            acc[t]=fmaf(static_cast<float>(z),__int_as_float(a[9]),acc[t]);
        }
    }
}
template<int WARPS,int RP,int MT>
__global__ void fused_pop_multi(const uint32_t* __restrict__ p,const half* __restrict__ a,const int* __restrict__ lut,
        const int* __restrict__ map,const int* __restrict__ gr,half* __restrict__ y,
        int n,int np,int nb,int kt,int groups,int k0,int k1,int b0,int b1,int mcount) {
    extern __shared__ __align__(16) unsigned char smem[];
    int* table=reinterpret_cast<int*>(smem);
    const int t=threadIdx.x,lane=t&31,warp=t>>5,m0=blockIdx.y*MT;
    const int start=blockIdx.x*(WARPS*RP),g=gr[start/32],nt=kt/32*10;
    for(int i=t;i<nt*MT;i+=WARPS*32){
        int m=m0+i/nt;
        table[i]=m<mcount?lut[(static_cast<int64_t>(m)*groups+g)*nt+i%nt]:0;
    }
    __syncthreads();
    #pragma unroll
    for(int r=0;r<RP;++r){
        int row=start+warp+r*WARPS;if(row>=np)continue;
        int id=map[row];if(id<0)continue;
        const uint32_t* w=p+static_cast<int64_t>(row)*nb;
        float u[MT]={},v[MT]={};
        part_multi<MT>(w,table,k0/32,b0,lane,nt,u);
        if(k1)part_multi<MT>(w+b0*k0/32,table+k0/32*10,k1/32,b1,lane,nt,v);
        float a0=__half2float(a[2*row]),a1=__half2float(a[2*row+1]);
        #pragma unroll
        for(int j=0;j<MT;++j){
            float z=u[j]*a0+v[j]*a1;
            #pragma unroll
            for(int d=16;d;d>>=1)z+=__shfl_down_sync(0xffffffff,z,d);
            if(!lane&&m0+j<mcount)y[static_cast<int64_t>(m0+j)*n+id]=__float2half_rn(z);
        }
    }
}

// Same original-FP16 rescoring, one warp/candidate, half2 loads and FP32 FMA.
template<int WARPS,typename ID,bool COMPACT>
__global__ void rescore(const half* __restrict__ x,const half* __restrict__ w,const ID* __restrict__ ids,
                        half* __restrict__ y,int n,int k,int top){
    int lane=threadIdx.x&31,j=blockIdx.x*WARPS+(threadIdx.x>>5),m=blockIdx.y;
    if(j>=top)return;
    int row=ids[static_cast<int64_t>(m)*top+j];if(row<0||row>=n)return;
    const half2* a=reinterpret_cast<const half2*>(x+static_cast<int64_t>(m)*k);
    const half2* b=reinterpret_cast<const half2*>(w+static_cast<int64_t>(row)*k);
    float u=0.f,v=0.f;
    for(int i=lane;i<k/2;i+=32){
        float2 aa=__half22float2(a[i]),bb=__half22float2(b[i]);
        u=fmaf(aa.x,bb.x,u);v=fmaf(aa.y,bb.y,v);
    }
    u+=v;
    #pragma unroll
    for(int d=16;d;d>>=1)u+=__shfl_down_sync(0xffffffff,u,d);
    if(!lane)y[static_cast<int64_t>(m)*(COMPACT?top:n)+(COMPACT?j:row)]=__float2half_rn(u);
}

#define CHECK(t,typ) TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==typ,#t " invalid tensor")

torch::Tensor forward(torch::Tensor p,torch::Tensor a,torch::Tensor lut,torch::Tensor map,torch::Tensor gr,
                    int64_t n,int64_t k0,int64_t k1,int64_t b0,int64_t b1,int64_t warps,int64_t rp,bool shared,bool pop,int64_t mt,bool reuse){
    CHECK(p,torch::kUInt8);CHECK(a,torch::kFloat16);TORCH_CHECK(lut.is_cuda()&&lut.is_contiguous()&&lut.scalar_type()==(pop?torch::kInt32:torch::kFloat32));CHECK(map,torch::kInt32);CHECK(gr,torch::kInt32);
    TORCH_CHECK(p.device()==a.device()&&p.device()==lut.device()&&p.device()==map.device()&&p.device()==gr.device());
    TORCH_CHECK(p.dim()==2&&a.dim()==2&&lut.dim()==3&&map.dim()==1&&gr.dim()==1);
    int np=p.size(0),nb=p.size(1)/4,m=lut.size(0),g=lut.size(1),kt=k0+k1;
    TORCH_CHECK(n>0&&np>=n&&np%32==0&&k0>0&&k1>=0&&k0%32==0&&k1%32==0&&(b0>=1&&b0<=3)&&((k1==0&&b1==0)||(k1>0&&(b1>=1&&b1<=3))));
    TORCH_CHECK(p.size(1)==(k0*b0+k1*b1)/8&&a.size(0)==np&&a.size(1)==2&&map.numel()==np&&gr.numel()==np/32&&lut.size(2)==(pop?kt/32*10:kt*2));
    TORCH_CHECK(m>0&&m<=65535&&g>0&&(warps==4||warps==8)&&(rp==1||rp==2||rp==4));
    TORCH_CHECK(mt==1||((mt==2||mt==4)&&shared&&pop));
    TORCH_CHECK(!reuse||(pop&&mt==1));
    int shared_bytes=(pop?kt/32*40:kt*8)*mt;
    TORCH_CHECK(!shared||shared_bytes<=48*1024,"shared LUT exceeds 48 KiB; use global or Triton route");
    c10::cuda::CUDAGuard guard(p.device());auto stream=c10::cuda::getCurrentCUDAStream(p.get_device()).stream();
    auto out=torch::empty({m,n},a.options());
    auto pp=reinterpret_cast<const uint32_t*>(p.data_ptr<uint8_t>());auto aa=reinterpret_cast<const half*>(a.data_ptr<at::Half>());
    auto ll=pop?reinterpret_cast<const float*>(lut.data_ptr<int>()):lut.data_ptr<float>();auto mm=map.data_ptr<int>();auto gg=gr.data_ptr<int>();auto yy=reinterpret_cast<half*>(out.data_ptr<at::Half>());
    dim3 grid((np+warps*rp-1)/(warps*rp),(m+mt-1)/mt);
    #define RUN(W,R,S,P) fused<W,R,S,P><<<grid,W*32,S?shared_bytes:0,stream>>>(pp,aa,ll,mm,gg,yy,n,np,nb,kt,g,k0,k1,b0,b1)
    #define MULTI(W,R,T) fused_pop_multi<W,R,T><<<grid,W*32,shared_bytes,stream>>>(pp,aa,reinterpret_cast<const int*>(ll),mm,gg,yy,n,np,nb,kt,g,k0,k1,b0,b1,m)
    #define REUSE(W,R,S) fused_pop_reuse<W,R,S><<<grid,W*32,S?shared_bytes:0,stream>>>(pp,aa,reinterpret_cast<const int*>(ll),mm,gg,yy,n,np,nb,kt,g,k0,k1,b0,b1)
    #define PICK(W,R) if(reuse){if(shared){REUSE(W,R,true);}else{REUSE(W,R,false);}}else if(mt==2){MULTI(W,R,2);}else if(mt==4){MULTI(W,R,4);}else if(pop){if(shared){RUN(W,R,true,true);}else{RUN(W,R,false,true);}}else{if(shared){RUN(W,R,true,false);}else{RUN(W,R,false,false);}}
    if(warps==4){if(rp==1){PICK(4,1)}else if(rp==2){PICK(4,2)}else{PICK(4,4)}}
    else{if(rp==1){PICK(8,1)}else if(rp==2){PICK(8,2)}else{PICK(8,4)}}
    #undef RUN
    #undef MULTI
    #undef PICK
    #undef REUSE
    C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}

torch::Tensor refine_impl(torch::Tensor x,torch::Tensor w,torch::Tensor ids,torch::Tensor y,int64_t warps,bool compact){
    CHECK(x,torch::kFloat16);CHECK(w,torch::kFloat16);CHECK(y,torch::kFloat16);
    TORCH_CHECK(ids.is_cuda()&&ids.is_contiguous()&&(ids.scalar_type()==torch::kInt32||ids.scalar_type()==torch::kInt64));
    TORCH_CHECK(x.device()==w.device()&&x.device()==ids.device()&&x.device()==y.device());
    TORCH_CHECK(x.dim()==2&&w.dim()==2&&ids.dim()==2&&y.dim()==2);
    int m=x.size(0),k=x.size(1),n=w.size(0),top=ids.size(1);
    TORCH_CHECK(k%2==0&&k>0&&w.size(1)==k&&ids.size(0)==m&&y.size(0)==m&&y.size(1)==(compact?top:n)&&top>0&&m>0&&m<=65535&&(warps==4||warps==8));
    c10::cuda::CUDAGuard guard(x.device());auto stream=c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    auto xx=reinterpret_cast<const half*>(x.data_ptr<at::Half>());auto ww=reinterpret_cast<const half*>(w.data_ptr<at::Half>());auto yy=reinterpret_cast<half*>(y.data_ptr<at::Half>());
    dim3 grid((top+warps-1)/warps,m);
    #define REF(W,T) if(compact){rescore<W,T,true><<<grid,W*32,0,stream>>>(xx,ww,ids.data_ptr<T>(),yy,n,k,top);}else{rescore<W,T,false><<<grid,W*32,0,stream>>>(xx,ww,ids.data_ptr<T>(),yy,n,k,top);}
    if(ids.scalar_type()==torch::kInt32){if(warps==4){REF(4,int);}else{REF(8,int);}}
    else{if(warps==4){REF(4,int64_t);}else{REF(8,int64_t);}}
    #undef REF
    C10_CUDA_KERNEL_LAUNCH_CHECK();return y;
}
torch::Tensor refine(torch::Tensor x,torch::Tensor w,torch::Tensor ids,torch::Tensor y,int64_t warps){return refine_impl(x,w,ids,y,warps,false);}
torch::Tensor refine_compact(torch::Tensor x,torch::Tensor w,torch::Tensor ids,int64_t warps){
    TORCH_CHECK(ids.dim()==2&&x.dim()==2);
    auto y=torch::empty({x.size(0),ids.size(1)},x.options());
    return refine_impl(x,w,ids,y,warps,true);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("forward",&forward);m.def("refine",&refine);m.def("refine_compact",&refine_compact);}
