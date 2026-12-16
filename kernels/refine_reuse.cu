// Sorted candidate jobs, fixed-size groups. Identical FP32 FMA order to warp4.
// Only shared token runs within a group reuse the FP16 weight load. No dynamic
// allocation, CPU synchronization, or data-dependent launch geometry.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

// P consecutive sorted jobs per warp. Runs spanning a group boundary are split.
template<int P, int WARPS>
__global__ void sorted_refine(const half* __restrict__ x,
                             const half* __restrict__ w,
                             const int32_t* __restrict__ ids,
                             const int64_t* __restrict__ order,
                             half* __restrict__ y,
                             int64_t jobs, int k, int c, int n) {
    int lane=threadIdx.x&31;
    int64_t base=(static_cast<int64_t>(blockIdx.x)*WARPS+(threadIdx.x>>5))*P;
    if(base>=jobs) return;
    int count=(jobs-base<P)?static_cast<int>(jobs-base):P;
    for(int s=0;s<count;) {
        int token=ids[base+s];
        int run=1;
        while(s+run<count && ids[base+s+run]==token) ++run;
        // All lanes in a warp have the same token/run; no divergent shuffles.
        int64_t pos[P];
        const half2* a[P];
        float u[P],v[P];
        #pragma unroll
        for(int j=0;j<P;++j) {
            pos[j]=j<run?order[base+s+j]:0;
            a[j]=reinterpret_cast<const half2*>(x+(pos[j]/c)*static_cast<int64_t>(k));
            u[j]=0.f;v[j]=0.f;
        }
        if(token<0||token>=n) {
            if(!lane) {
                for(int j=0;j<run;++j) y[pos[j]]=__float2half_rn(__int_as_float(0x7fc00000));
            }
            s+=run;continue;
        }
        const half2* b=reinterpret_cast<const half2*>(w+static_cast<int64_t>(token)*k);
        for(int i=lane;i<k/2;i+=32) {
            float2 bb=__half22float2(b[i]);
            #pragma unroll
            for(int j=0;j<P;++j) if(j<run) {
                float2 aa=__half22float2(a[j][i]);
                u[j]=fmaf(aa.x,bb.x,u[j]);v[j]=fmaf(aa.y,bb.y,v[j]);
            }
        }
        #pragma unroll
        for(int j=0;j<P;++j) if(j<run) {
            float z=u[j]+v[j];
            #pragma unroll
            for(int d=16;d;d>>=1) z+=__shfl_down_sync(0xffffffff,z,d);
            if(!lane) y[pos[j]]=__float2half_rn(z);
        }
        s+=run;
    }
}

torch::Tensor refine(torch::Tensor x,torch::Tensor w,torch::Tensor sorted_ids,
                     torch::Tensor order,int64_t c,int64_t p,int64_t warps) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type()==torch::kFloat16);
    TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.scalar_type()==torch::kFloat16);
    TORCH_CHECK(sorted_ids.is_cuda() && sorted_ids.is_contiguous() && sorted_ids.scalar_type()==torch::kInt32);
    TORCH_CHECK(order.is_cuda() && order.is_contiguous() && order.scalar_type()==torch::kInt64);
    TORCH_CHECK(x.device()==w.device() && x.device()==sorted_ids.device() && x.device()==order.device());
    TORCH_CHECK(x.dim()==2 && w.dim()==2 && sorted_ids.dim()==1 && order.dim()==1);
    TORCH_CHECK(c>0 && x.size(0)>0 && x.size(1)>0 && x.size(1)%2==0 && w.size(1)==x.size(1));
    TORCH_CHECK(x.size(1)<=INT32_MAX && w.size(0)<=INT32_MAX && c<=INT32_MAX);
    int64_t jobs=x.size(0)*c;
    TORCH_CHECK(sorted_ids.numel()==jobs && order.numel()==jobs);
    TORCH_CHECK((p==1||p==4||p==8||p==16) && (warps==4||warps==8));
    int64_t blocks=(jobs+p*warps-1)/(p*warps);
    TORCH_CHECK(blocks<=INT32_MAX);
    c10::cuda::CUDAGuard guard(x.device());
    auto stream=c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    auto y=torch::empty({x.size(0),c},x.options());
    auto xx=reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    auto ww=reinterpret_cast<const half*>(w.data_ptr<at::Half>());
    auto yy=reinterpret_cast<half*>(y.data_ptr<at::Half>());
    #define RUN(P,W) sorted_refine<P,W><<<static_cast<unsigned int>(blocks),W*32,0,stream>>>(xx,ww,sorted_ids.data_ptr<int32_t>(),order.data_ptr<int64_t>(),yy,jobs,x.size(1),c,w.size(0))
    #define PICK(W) if(p==1){RUN(1,W);}else if(p==4){RUN(4,W);}else if(p==8){RUN(8,W);}else{RUN(16,W);}
    if(warps==4){PICK(4)}else{PICK(8)}
    #undef PICK
    #undef RUN
    C10_CUDA_KERNEL_LAUNCH_CHECK();return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("refine",&refine);}
