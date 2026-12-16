"""Independent counter-based per-request uniform; no native RNG parity claim."""
import triton as tr
import triton.language as tl

@tr.jit
def request_uniform(S,P,M,I,U):
    row=tl.program_id(0)
    seed=tl.load(S+tl.load(M+row)).to(tl.int64)
    pos=tl.load(P+tl.load(I+row)).to(tl.uint32)
    key=(seed^(seed>>32)).to(tl.uint32)
    tl.store(U+row,tl.rand(key,pos))
