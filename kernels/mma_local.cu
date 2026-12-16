// Direct warp-level FP16 MMA. No expanded W in global/shared memory.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_fp16.h>
#include <cstdint>

__device__ __forceinline__ uint32_t binary2(uint32_t v) {
    // Two binary signs -> two exact FP16 values (+1/-1).
    v=~v;
    return 0x3c003c00u | ((v&1u)<<15) | ((v&2u)<<30);
}
__device__ __forceinline__ uint32_t signed3(uint32_t a,uint32_t b) {
    // q = (2a-1)+2(2b-1); sign from b; abs=3 if a==b else 1.
    uint32_t same=~(a^b), neg=~b;
    uint32_t h0=(same&1u)?0x4200u:0x3c00u;
    uint32_t h1=(same&2u)?0x42000000u:0x3c000000u;
    return h0|h1|((neg&1u)<<15)|((neg&2u)<<30);
}
// Three planes encode the eight odd signed levels -7,-5,-3,-1,1,3,5,7.
__device__ __forceinline__ uint32_t signed7_half(uint32_t a,uint32_t b,uint32_t c){
    uint32_t code=(a&1u)+2u*(b&1u)+4u*(c&1u);
    uint32_t mag=code>=4u?2u*code-7u:7u-2u*code;
    uint32_t h=mag==1u?0x3c00u:mag==3u?0x4200u:mag==5u?0x4500u:0x4700u;
    return h | ((code<4u)?0x8000u:0u);
}
__device__ __forceinline__ uint32_t signed7(uint32_t a,uint32_t b,uint32_t c){
    return signed7_half(a,b,c)|(signed7_half(a>>1,b>>1,c>>1)<<16);
}
__device__ __forceinline__ void mma(float (&d)[4],uint4 a,uint32_t b0,uint32_t b1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
                 : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
template<bool PACKED>
__device__ __forceinline__ uint4 load_a(const void* av,int g,int mt,int step,int mp,int kp,int lane){
    if(PACKED){
        const uint4* a=reinterpret_cast<const uint4*>(av);
        return a[((g*(mp/16)+mt)*(kp/16)+step)*32+lane];
    }else{
        const uint32_t* a=reinterpret_cast<const uint32_t*>(av);
        const int r=mt*16+lane/4,t=lane%4;
        const uint32_t* p=a+((g*mp+r)*kp+step*16)/2+t;
        return make_uint4(p[0],p[4*kp],p[4],p[4*kp+4]);
    }
}
// Each warp owns NW consecutive N8 tiles and MT M16 tiles. All M tiles use
// the SAME decoded B registers, not another packed-weight load/decode.
template<int MT,int NW,int WARPS,bool PACKED>
__global__ void kernel(const uint32_t* __restrict__ w,const void* __restrict__ a,
                       const half* __restrict__ scales,const int* __restrict__ map,
                       const int* __restrict__ gr,half* __restrict__ y,int* __restrict__ ids_out, int local, int tiles,
                       int n,int np,int m,int mp,int p0,int p1,int bits0,int bits1,int slots){
    int lane=threadIdx.x&31,warp=threadIdx.x/32;
    int nt=(blockIdx.x*WARPS+warp)*NW, mt=blockIdx.y*MT;
    int kp=p0+p1;
    // Each tile contains 8 rows. A warp group must be in one row-scale group.
    if(nt*8>=np)return; // uniform per warp; no CTA barriers
    int g=gr[nt/4];
    float total[MT][NW][4]={};
    int woff=0,koff=0;
    for(int part=0;part<(p1?2:1);++part){
        int pc=part?p1:p0, bits=part?bits1:bits0;
        float d[MT][NW][4]={};
        for(int kb=0;kb<pc/128;++kb){
            uint32_t word0[NW],word1[NW],word2[NW];
            #pragma unroll
            for(int j=0;j<NW;++j){
                // Offline layout: coalesced 128B read of each K128 plane.
                if((nt+j)*8<np){
                    const uint32_t* p=w+((nt+j)*slots+woff+kb*bits)*32+lane;
                    word0[j]=p[0];word1[j]=bits>=2?p[32]:0;word2[j]=bits==3?p[64]:0;
                }else{word0[j]=0;word1[j]=0;word2[j]=0;}
            }
            #pragma unroll
            for(int step=0;step<8;++step){
                uint32_t b0[NW],b1[NW];
                #pragma unroll
                for(int j=0;j<NW;++j){
                    const uint32_t u=word0[j]>>(step*4),v=word1[j]>>(step*4),z=word2[j]>>(step*4);
                    b0[j]=bits==3?signed7(u,v,z):bits==2?signed3(u,v):binary2(u);
                    b1[j]=bits==3?signed7(u>>2,v>>2,z>>2):bits==2?signed3(u>>2,v>>2):binary2(u>>2);
                }
                #pragma unroll
                for(int i=0;i<MT;++i){
                    uint4 af=make_uint4(0,0,0,0);
                    if(mt+i<mp/16)af=load_a<PACKED>(a,g,mt+i,koff/16+kb*8+step,mp,kp,lane);
                    #pragma unroll
                    for(int j=0;j<NW;++j)mma(d[i][j],af,b0[j],b1[j]);
                }
            }
        }
        #pragma unroll
        for(int j=0;j<NW;++j){
            const int col=(nt+j)*8+(lane%4)*2;
            float s0=col<np?__half2float(scales[col*2+part]):0.f;
            float s1=col+1<np?__half2float(scales[(col+1)*2+part]):0.f;
            #pragma unroll
            for(int i=0;i<MT;++i){
                total[i][j][0]=fmaf(d[i][j][0],s0,total[i][j][0]);
                total[i][j][1]=fmaf(d[i][j][1],s1,total[i][j][1]);
                total[i][j][2]=fmaf(d[i][j][2],s0,total[i][j][2]);
                total[i][j][3]=fmaf(d[i][j][3],s1,total[i][j][3]);
            }
        }
        woff+=pc/128*bits;koff+=pc;
    }
    // Each 4-lane subgroup owns one row and NW*8 vocabulary entries.
    // All lanes participate, including padded M rows. No CTA synchronization.
    #pragma unroll
    for(int i=0;i<MT;++i){
        #pragma unroll
        for(int halfrow=0;halfrow<2;++halfrow){
            int r=(mt+i)*16+lane/4+8*halfrow;
            float scores[2*NW]; int ids[2*NW];
            #pragma unroll
            for(int j=0;j<NW;++j){
                int c=(nt+j)*8+(lane%4)*2;
                #pragma unroll
                for(int h=0;h<2;++h){
                    int col=c+h;
                    ids[2*j+h]=col<np?map[col]:-1;
                    scores[2*j+h]=ids[2*j+h]>=0?__half2float(__float2half_rn(total[i][j][2*halfrow+h])):-CUDART_INF_F;
                }
            }
            for(int l=0;l<local;++l){
                float best=-CUDART_INF_F; int best_id=0x7fffffff;
                #pragma unroll
                for(int h=0;h<2*NW;++h){
                    if(ids[h]>=0 && (scores[h]>best || (scores[h]==best && ids[h]<best_id))){best=scores[h];best_id=ids[h];}
                }
                #pragma unroll
                for(int delta=2;delta>0;delta>>=1){
                    float v=__shfl_xor_sync(0xffffffff,best,delta,4);
                    int id=__shfl_xor_sync(0xffffffff,best_id,delta,4);
                    if(v>best || (v==best && id<best_id)){best=v;best_id=id;}
                }
                if((lane%4)==0 && r<m){
                    int64_t off=(int64_t(r)*tiles+nt/NW)*local+l;
                    y[off]=__float2half_rn(best);ids_out[off]=best_id==0x7fffffff?-1:best_id;
                }
                #pragma unroll
                for(int h=0;h<2*NW;++h)if(ids[h]==best_id)ids[h]=-1;
            }
        }
    }
}

// Dispatch only a bounded set of templates to keep compile time reasonable.
template<int MT,int NW,int W>
void launch(bool packed,dim3 grid,cudaStream_t stream,const uint32_t* p,const void* a,const half* s,const int* map,const int* gr,half* y,int* ids_out,int local,int tiles,int n,int np,int m,int mp,int p0,int p1,int b0,int b1,int slots){
    TORCH_CHECK(packed,"experimental fused path requires packed activations"); kernel<MT,NW,W,true><<<grid,W*32,0,stream>>>(p,a,s,map,gr,y,ids_out,local,tiles,n,np,m,mp,p0,p1,b0,b1,slots);

}
#define ARGS packed,grid,stream,wp,a.data_ptr(),sp,map.data_ptr<int>(),gr.data_ptr<int>(),yp,ids.data_ptr<int>(),local,tiles,n,np,m,mp,p0,p1,b0,b1,slots
#define CALL(MT,NW,W) launch<MT,NW,W>(ARGS)
#define DISPATCH_NW(MT,W) if(nw==1){CALL(MT,1,W);}else if(nw==2){CALL(MT,2,W);}else if(nw==4){if constexpr(MT<=4){CALL(MT,4,W);}else TORCH_CHECK(false,"NW4 requires MT<=4");}else TORCH_CHECK(false,"unsupported N tiles")
#define DISPATCH_MT(W) if(mt==1){DISPATCH_NW(1,W);}else if(mt==2){DISPATCH_NW(2,W);}else if(mt==4){DISPATCH_NW(4,W);}else if(mt==8){DISPATCH_NW(8,W);}else TORCH_CHECK(false,"unsupported M tiles")

std::vector<torch::Tensor> forward(torch::Tensor p,torch::Tensor a,torch::Tensor s,torch::Tensor map,torch::Tensor gr,int64_t n,int64_t m,int64_t p0,int64_t p1,int64_t b0,int64_t b1,int64_t warps,int64_t mt,int64_t nw,bool packed,int64_t local){
    TORCH_CHECK(p.is_cuda()&&a.is_cuda()&&s.is_cuda()&&map.is_cuda()&&gr.is_cuda(),"CUDA tensors required");
    TORCH_CHECK(p.device()==a.device()&&p.device()==s.device()&&p.device()==map.device()&&p.device()==gr.device(),"same CUDA device required");
    TORCH_CHECK(p.is_contiguous()&&a.is_contiguous()&&s.is_contiguous()&&map.is_contiguous()&&gr.is_contiguous(),"contiguous required");
    TORCH_CHECK(p.scalar_type()==torch::kInt32&&s.scalar_type()==torch::kFloat16&&map.scalar_type()==torch::kInt32&&gr.scalar_type()==torch::kInt32,"dtype");
    TORCH_CHECK(a.scalar_type()==(packed?torch::kInt32:torch::kFloat16),"activation dtype");
    TORCH_CHECK(p.dim()==3&&p.size(2)==32&&p0>0&&p0%128==0&&p1>=0&&p1%128==0&&m>0&&n>0,"shape");
    TORCH_CHECK((b0>=1&&b0<=3)&&(!p1||(b1>=1&&b1<=3)),"bits");
    int np=p.size(0)*8,slots=p.size(1),mp=(m+15)/16*16;
    TORCH_CHECK(slots==p0/128*b0+p1/128*b1&&np%32==0&&s.numel()==np*2&&map.numel()==np&&gr.numel()==np/32,"layout");
    TORCH_CHECK(a.dim()==(packed?5:3)&&a.numel()==a.size(0)*mp*(p0+p1)/(packed?2:1),"activation layout");
    TORCH_CHECK((warps==4||warps==8)&&(mt==1||mt==2||mt==4||mt==8)&&(nw==1||nw==2||nw==4)&&mt*nw<=16,"tile");
    c10::cuda::CUDAGuard guard(p.device());auto stream=c10::cuda::getCurrentCUDAStream(p.get_device()).stream();
    TORCH_CHECK(local>=1&&local<=nw*8,"local cap");
    int tiles=(np+nw*8-1)/(nw*8);
    auto y=torch::empty({m,tiles*local},s.options());
    auto ids=torch::empty({m,tiles*local},map.options());
    const auto* wp=reinterpret_cast<const uint32_t*>(p.data_ptr<int>());
    const auto* sp=reinterpret_cast<const half*>(s.data_ptr<at::Half>());
    auto* yp=reinterpret_cast<half*>(y.data_ptr<at::Half>());
    dim3 grid((np+warps*nw*8-1)/(warps*nw*8),(m+mt*16-1)/(mt*16));
    TORCH_CHECK(warps==4,"experimental fused path requires four warps"); DISPATCH_MT(4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();return {y,ids};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward, "Packed MMA fused warp-local top-k");
}
