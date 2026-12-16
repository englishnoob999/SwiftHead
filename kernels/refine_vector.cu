// FP16 pair refinement: 128-bit loads and FP32 accumulation.
// A logical subgroup of L lanes handles P jobs. Equal token IDs in a sorted
// chunk share each weight vector in registers. No dynamic launch or allocation.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <climits>

__device__ __forceinline__ float2 unpack2(unsigned int u) {
    return make_float2(__half2float(__ushort_as_half(static_cast<unsigned short>(u))),
                       __half2float(__ushort_as_half(static_cast<unsigned short>(u>>16))));
}

// Different FP32 sum order from warp4 is intentional. All eight elements of
// each vector are used; conversion and accumulation never use FP16 arithmetic.
template<int L, int P, int WARPS, bool RUN_HEAD=false>
__global__ void vector_refine(const half* __restrict__ x,
        const half* __restrict__ w, const int32_t* __restrict__ ids,
        const int64_t* __restrict__ order, half* __restrict__ y,
        int64_t jobs, int k, int c, int n) {
    constexpr int GROUPS=WARPS*32/L;
    const int lane=threadIdx.x%L;
    const int warp_lane=threadIdx.x&31;
    // Each subgroup has a disjoint sync mask. Other subgroups may have exited
    // or be on different token runs. All lanes in this subgroup stay active.
    const unsigned mask=(0xffffffffu >> (32-L)) << (warp_lane/L*L);
    const int64_t base=(static_cast<int64_t>(blockIdx.x)*GROUPS+threadIdx.x/L)*(RUN_HEAD?1:P);
    if(base>=jobs) return;
    // Run-head mode gives each job its own subgroup but skips jobs covered by
    // an earlier equal-token run. Split at fixed P boundaries for bounded
    // register usage; distinct token IDs never serialize in the same subgroup.
    if constexpr(RUN_HEAD) {
        if(base%P!=0 && ids[base]==ids[base-1]) return;
    }
    const int limit=RUN_HEAD?P-static_cast<int>(base%P):P;
    const int count=static_cast<int>(jobs-base<limit?jobs-base:limit);
    for(int s=0;s<count;) {
        const int tok=ids[base+s];
        int run=1;
        while(s+run<count && ids[base+s+run]==tok) ++run;
        int64_t pos[P];
        const uint4* a[P];
        float accum[P][4];
        #pragma unroll
        for(int j=0;j<P;++j) {
            pos[j]=j<run?(order?order[base+s+j]:base+s+j):0;
            a[j]=reinterpret_cast<const uint4*>(x+(pos[j]/c)*static_cast<int64_t>(k));
            #pragma unroll
            for(int z=0;z<4;++z) accum[j][z]=0.f;
        }
        if(tok>=0 && tok<n) {
            const uint4* b=reinterpret_cast<const uint4*>(w+static_cast<int64_t>(tok)*k);
            for(int i=lane;i<k/8;i+=L) {
                const uint4 bv=b[i];
                const float2 b0=unpack2(bv.x), b1=unpack2(bv.y), b2=unpack2(bv.z), b3=unpack2(bv.w);
                #pragma unroll
                for(int j=0;j<P;++j) if(j<run) {
                    const uint4 av=a[j][i];
                    const float2 a0=unpack2(av.x), a1=unpack2(av.y), a2=unpack2(av.z), a3=unpack2(av.w);
                    accum[j][0]=fmaf(a0.y,b0.y,fmaf(a0.x,b0.x,accum[j][0]));
                    accum[j][1]=fmaf(a1.y,b1.y,fmaf(a1.x,b1.x,accum[j][1]));
                    accum[j][2]=fmaf(a2.y,b2.y,fmaf(a2.x,b2.x,accum[j][2]));
                    accum[j][3]=fmaf(a3.y,b3.y,fmaf(a3.x,b3.x,accum[j][3]));
                }
            }
            #pragma unroll
            for(int j=0;j<P;++j) if(j<run) {
                float v=(accum[j][0]+accum[j][1])+(accum[j][2]+accum[j][3]);
                #pragma unroll
                for(int d=L/2;d;d>>=1) v+=__shfl_down_sync(mask,v,d,L);
                if(!lane)y[pos[j]]=__float2half_rn(v);
            }
        } else if(!lane) {
            for(int j=0;j<run;++j)y[pos[j]]=__float2half_rn(__int_as_float(0x7fc00000));
        }
        if constexpr(RUN_HEAD) break;
        s+=run;
    }
}

torch::Tensor refine(torch::Tensor x,torch::Tensor w,torch::Tensor ids,
                     torch::Tensor order,int64_t c,int64_t lanes,int64_t p,int64_t warps,bool run_head) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda() && ids.is_cuda() && order.is_cuda());
    TORCH_CHECK(x.device()==w.device() && x.device()==ids.device() && x.device()==order.device());
    TORCH_CHECK(x.scalar_type()==torch::kFloat16 && w.scalar_type()==torch::kFloat16 && ids.scalar_type()==torch::kInt32 && order.scalar_type()==torch::kInt64);
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && ids.is_contiguous() && order.is_contiguous());
    TORCH_CHECK(x.dim()==2 && w.dim()==2 && ids.dim()==1 && order.dim()==1);
    TORCH_CHECK(c>0 && c<=INT_MAX && x.size(0)>0 && x.size(1)>0 && x.size(1)<=INT_MAX && w.size(0)<=INT_MAX && x.size(1)==w.size(1) && x.size(1)%8==0);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr())%16==0 && reinterpret_cast<uintptr_t>(w.data_ptr())%16==0,"vector alignment");
    const int64_t jobs=x.size(0)*c;
    TORCH_CHECK(ids.numel()==jobs && (order.numel()==0 || order.numel()==jobs));
    TORCH_CHECK((lanes==8||lanes==16||lanes==32) && (p==1||p==2||p==4||p==8) && (warps==4||warps==8));
    if(run_head) {
        TORCH_CHECK(order.numel()==jobs && warps==4 && ((p==4&&(lanes==16||lanes==32))||(p==8&&lanes==32)),"unsupported run-head geometry");
    } else TORCH_CHECK(p<=4);
    const int64_t groups=warps*32/lanes;
    const int64_t jobs_per_cta=groups*(run_head?1:p);
    const int64_t blocks=(jobs+jobs_per_cta-1)/jobs_per_cta;
    TORCH_CHECK(blocks<=INT_MAX);
    c10::cuda::CUDAGuard guard(x.device());
    auto stream=c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    auto y=torch::empty({x.size(0),c},x.options());
    auto xx=reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    auto ww=reinterpret_cast<const half*>(w.data_ptr<at::Half>());
    auto yy=reinterpret_cast<half*>(y.data_ptr<at::Half>());
    const int64_t* oo=order.numel()?order.data_ptr<int64_t>():nullptr;
    #define RUN(L,P,W) vector_refine<L,P,W><<<static_cast<unsigned int>(blocks),W*32,0,stream>>>(xx,ww,ids.data_ptr<int32_t>(),oo,yy,jobs,x.size(1),c,w.size(0))
    #define PICK_P(L,W) if(p==1){RUN(L,1,W);}else if(p==2){RUN(L,2,W);}else{RUN(L,4,W);}
    #define PICK_L(W) if(lanes==8){PICK_P(8,W)}else if(lanes==16){PICK_P(16,W)}else{PICK_P(32,W)}
    #define RUN_HEAD(L,P) vector_refine<L,P,4,true><<<static_cast<unsigned int>(blocks),128,0,stream>>>(xx,ww,ids.data_ptr<int32_t>(),oo,yy,jobs,x.size(1),c,w.size(0))
    if(run_head) {
        if(lanes==16){RUN_HEAD(16,4);}else if(p==4){RUN_HEAD(32,4);}else{RUN_HEAD(32,8);}
    } else if(warps==4){PICK_L(4)}else{PICK_L(8)}
    #undef RUN_HEAD
    #undef PICK_L
    #undef PICK_P
    #undef RUN
    C10_CUDA_KERNEL_LAUNCH_CHECK();return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("refine",&refine);}
