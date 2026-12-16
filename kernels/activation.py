import triton as tr
import triton.language as tl

@tr.jit
def activation(X,I,B,Z,K:tl.constexpr,KT:tl.constexpr,M:tl.constexpr,MP:tl.constexpr,
               K0:tl.constexpr,K1:tl.constexpr,P0:tl.constexpr,P1:tl.constexpr,PACKED:tl.constexpr):
    g=tl.program_id(2);mt=tl.program_id(0);p=tl.program_id(1)*512+tl.arange(0,512)
    KP=P0+P1
    if PACKED:
        # Four f16x2 registers per lane, m16n8k16 A fragment.
        step=p//128;lane=(p//4)%32;reg=p%4
        row=mt*16+lane//4+(reg%2)*8
        col=step*16+(lane%4)*2+(reg//2)*8
        c=tl.where(col<P0,col,col-P0+K0)
        valid=(row<M)&(col<KP)&(tl.where(col<P0,col,col-P0)<tl.where(col<P0,K0,K1))
        i0=tl.load(I+c,valid,other=0);i1=tl.load(I+c+1,valid,other=0)
        x0=tl.load(X+row*K+i0,valid,other=0).to(tl.float32)*tl.load(B+g*KT+c,valid,other=0).to(tl.float32)
        x1=tl.load(X+row*K+i1,valid,other=0).to(tl.float32)*tl.load(B+g*KT+c+1,valid,other=0).to(tl.float32)
        u=x0.to(tl.float16).to(tl.uint16,bitcast=True).to(tl.uint32)|(x1.to(tl.float16).to(tl.uint16,bitcast=True).to(tl.uint32)<<16)
        tl.store(Z+(g*(MP//16)+mt)*(KP*8)+p,u,p<KP*8)
    else:
        row=mt;col=p;c=tl.where(col<P0,col,col-P0+K0)
        valid=(row<M)&(col<KP)&(tl.where(col<P0,col,col-P0)<tl.where(col<P0,K0,K1))
        i=tl.load(I+c,valid,other=0)
        z=tl.load(X+row*K+i,valid,other=0).to(tl.float32)*tl.load(B+g*KT+c,valid,other=0).to(tl.float32)
        tl.store(Z+(g*MP+row)*KP+col,z,col<KP)
