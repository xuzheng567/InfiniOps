"""NT definition of batched W/U matrix generation with split-FP16 products."""
import ninetoothed as nt
import ninetoothed.language as ntl
from ninetoothed.compiler import CompileRequest, DEFAULT_COMPILER


def arrangement(a, b, out):
    out = out.tile((1, 16, 64))
    a = a.tile((1, 16, 32)).tile((1, 1, -1)).expand((-1, -1, out.shape[2]))
    b = b.tile((1, 32, 64)).tile((1, -1, 1)).expand((-1, out.shape[1], -1))
    a.dtype = a.dtype.squeeze((0, 1))
    a.dtype.dtype = a.dtype.dtype.squeeze(0)
    b.dtype = b.dtype.squeeze((0, 2))
    b.dtype.dtype = b.dtype.dtype.squeeze(0)
    out.dtype = out.dtype.squeeze(0)
    return a, b, out


def application(a, b, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for i in range(a.shape[0]):
        av = a[i]
        bv = b[i]
        ah = av.to(ntl.float16)
        bh = bv.to(ntl.float16)
        al = (av - ah.to(ntl.float32)).to(ntl.float16)
        bl = (bv - bh.to(ntl.float32)).to(ntl.float16)
        acc = acc + ntl.dot(ah, bh) + ntl.dot(ah, bl) + ntl.dot(al, bh)
    out = acc


def application_fp16(a, b, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for i in range(a.shape[0]):
        acc = acc + ntl.dot(a[i].to(ntl.float16), b[i].to(ntl.float16))
    out = acc


def compile_wu(split=True):
    batch = nt.Symbol("BATCH")
    return DEFAULT_COMPILER.compile(CompileRequest(arrangement=arrangement,
        application=application if split else application_fp16, tensors=(nt.Tensor(shape=(batch, 32, 32), dtype="float32", other=0),
            nt.Tensor(shape=(batch, 32, 256), dtype="float32", other=0),
            nt.Tensor(shape=(batch, 32, 256), dtype="float32")),
        backend="triton", platform="metax-c550", kernel_name="nt_gdn_chunk_wu" if split else "nt_gdn_chunk_wu_fp16",
        num_warps=4, num_stages=1, max_num_configs=1))
