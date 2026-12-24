"""Export the staged chunk pipeline, including NineToothed W/U, to MACA AOT."""
import hashlib
import importlib.util
import itertools
import json
import pathlib
import sys
import torch
from ninetoothed.compiler import DEFAULT_COMPILER
from ninetoothed.compiler.runtime import _binding_value
from metax_aot import runtime_signature, scratch_arguments


def generate(output_dir):
    folder = pathlib.Path(output_dir) / "metax_chunk"
    folder.mkdir(parents=True, exist_ok=True)
    examples = pathlib.Path(__file__).resolve().parents[1] / "examples/ninetoothed_metax_gdn"
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    chunk = load("nt_chunk_definitions", examples / "chunk.py")
    nt_chunk = load("nt_chunk_wu_definitions", examples / "chunk_nt.py")
    declarations = []
    manifest = {"precision": "FP16 matrix operands; split-FP16 state update; FP32 accumulation/state", "chunk": 32, "kernels": {}}
    params = "const GdnArgs& p, void* qn, void* kn, void* cum, void* inverse, void* rhs, void* combined, void* stream"
    def export(name, kernel, expressions, grid, identifier):
        signature = runtime_signature(kernel)
        body, args = [], []
        for i,(n,dtype) in enumerate(signature.items()):
            if n not in expressions: raise RuntimeError(f"Unmapped chunk ABI: {name}:{n}:{dtype}")
            ctype = "const void*" if dtype.startswith("*") else {"i32":"int", "fp32":"float"}[dtype]
            body.append(f"  {ctype} a{i} = {expressions[n]};")
            args.append(f"&a{i}")
        for scratch in scratch_arguments(kernel):
            body.append(f"  void* {scratch} = nullptr;")
            args.append(f"&{scratch}")
        binary = kernel.asm["mcfatbin"]
        declarations.append(f'''
alignas(16) static const unsigned char data_{name}[] = {{{','.join(str(b) for b in binary)}}};
bool {name}({params}) {{
  auto* kernel = GetChunkKernel({identifier}, data_{name}, "{kernel.metadata.name}", stream);
  if (!kernel) return false;
{chr(10).join(body)}
  void* args[] = {{{','.join(args)}}};
  CheckLaunch(mcModuleLaunchKernel(kernel->function, {grid}, 256, 1, 1,
       {kernel.metadata.shared}, static_cast<mcStream_t>(stream), args, nullptr));
  return true;
}}
''')
        manifest["kernels"][name] = {"sha256":hashlib.sha256(binary).hexdigest(),"signature":signature,"shared":kernel.metadata.shared,"symbol":kernel.metadata.name}
    q = torch.empty((127,8,128),device="cuda")
    v = torch.empty((1,127,24,128),device="cuda",dtype=torch.bfloat16)
    g = torch.empty((1,127,24),device="cuda")
    state = torch.empty((3,24,128,128),device="cuda",dtype=torch.bfloat16)
    cum = torch.empty((24,5,32),device="cuda")
    inverse = torch.empty((120,32,32),device="cuda")
    rhs = torch.empty((120,32,256),device="cuda")
    combined = torch.empty_like(rhs)
    exp = {"Q":"qn","K":"kn","V":"p.v","G":"p.g","Beta":"p.beta","State":"p.state","Out":"p.out","Final":"p.final_state",
           "Cu":"p.cu","Initial":"p.initial","Dest":"p.dest","Pool":"p.pool","T":"p.tokens","VS":"p.v_stride","NC":"((p.tokens+31)/32)",
           "Cum":"cum","Inv":"inverse","Rhs":"rhs","W":"combined"}
    for index, dtype in enumerate((None,torch.int32,torch.int64)):
        cu = None if dtype is None else torch.tensor([0,127],device="cuda",dtype=dtype)
        gates = chunk.chunk_gates.run(g,cum,127,5,BT=32,Cu=cu,PACKED=dtype is not None,
            grid=(5,24),num_warps=4,num_stages=1,warmup=True)
        export(f"Gates{index}",gates,exp,"(p.tokens+31)/32, 24, 1",index)
        prepare = chunk.prepare_chunks.run(q,v,g,g,None,None,cum,inverse,rhs,127,5120,5,
            BT=32,SPLIT=2,FUSED=False,Cu=cu,PACKED=dtype is not None,
            grid=(5,24),num_warps=4,num_stages=1,warmup=True)
        export(f"Prepare{index}",prepare,exp,"(p.tokens+31)/32, 24, 1",10+index)
    comp = nt_chunk.compile_wu(False)
    source = folder / "wu.py"
    source.write_text(comp.artifact.primary_source)
    emitted = load("nt_chunk_emitted_wu",source)
    jit = getattr(emitted,"nt_gdn_chunk_wu_fp16_kernel")
    public = dict(zip(comp.launch_abi.public_args,(inverse,rhs,combined)))
    bindings = [b for b in comp.launch_abi.kernel_args if b.kind not in ("meta","constexpr")]
    values = {b.name:_binding_value(b,public) for b in bindings}
    expressions = {}
    for b in bindings:
        if b.kind=="tensor":expressions[b.name]={"a":"inverse","b":"rhs","out":"combined"}[b.source]
        elif b.kind=="shape" and b.dim==0:expressions[b.name]="24*((p.tokens+31)/32)"
        else:expressions[b.name]=str(int(values[b.name]))
    compiled = jit.run(*values.values(),BLOCK=1,grid=(120*8,),num_warps=4,num_stages=1,warmup=True)
    export("WU",compiled,expressions,"24*((p.tokens+31)/32)*8, 1, 1",20)
    for index64,packed,indexed,write_pool in itertools.product((False,True),repeat=4):
        index = int(index64)*8+int(packed)*4+int(indexed)*2+int(write_pool)
        dtype=torch.int64 if index64 else torch.int32
        cu=torch.tensor([0,127],device="cuda",dtype=dtype) if packed else None
        initial=torch.tensor([2],device="cuda",dtype=dtype) if indexed else None
        dest=torch.tensor([1],device="cuda",dtype=dtype) if write_pool else None
        kernel=chunk.chunk_state_output.run(q,q,combined,None,cum,state,v,None if write_pool else state[:1],127,5,
            BT=32,BV=16,SPLIT=2,COMBINED=True,Cu=cu,Initial=initial,Dest=dest,Pool=3,
            PACKED=packed,INDEXED=indexed,WRITE_POOL=write_pool,
            grid=(24,8),num_warps=4,num_stages=1,warmup=True)
        export(f"State{index}",kernel,exp,"24, 8, 1",30+index)
    # Private cache; cold capture falls back before any state/output write.
    runtime='''
#include "ninetoothed/metax/gdn.h"
#include "ninetoothed/metax/norms_runtime.h"
#include <map>
#include <memory>
#include <string>
namespace infini::ops::ninetoothed::metax { namespace {
Kernel* GetChunkKernel(int id,const void* data,const char* symbol,void* stream) {
  static thread_local std::map<std::pair<int,int>,std::unique_ptr<Kernel>> cache;
  int device; CheckLaunch(mcGetDevice(&device));
  auto key=std::make_pair(device,id);auto found=cache.find(key);
  if(found!=cache.end())return found->second.get();
  mcStreamCaptureStatus capture;
  CheckLaunch(mcStreamIsCapturing(static_cast<mcStream_t>(stream),&capture));
  if(capture!=mcStreamCaptureStatusNone)return nullptr;
  mcDeviceProp_t props{};CheckLaunch(mcGetDeviceProperties(&props,device));
  if(std::string(props.name).find("C550")==std::string::npos || props.warpSize!=64)return nullptr;
  auto kernel=std::make_unique<Kernel>();CheckLaunch(mcModuleLoadData(&kernel->module,data));
  CheckLaunch(mcModuleGetFunction(&kernel->function,kernel->module,symbol));
  return cache.emplace(key,std::move(kernel)).first->second.get();
}
'''
    calls="\n".join(f"case {i}: return State{i}(p,qn,kn,cum,inverse,rhs,combined,stream);" for i in range(16))
    runtime += "\n".join(declarations)+'''
}
bool LaunchChunkGdn(const GdnArgs& p,void* qn,void* kn,void* scratch,void* stream) {
  const int nc=(p.tokens+31)/32;
  auto* cum=static_cast<float*>(scratch);
  auto* inverse=cum+24*nc*32;
  auto* rhs=inverse+24*nc*32*32;
  auto* combined=rhs+24*nc*32*256;
  int kind=p.packed ? (p.index64?2:1) : 0;
  auto gates=kind==0?Gates0:kind==1?Gates1:Gates2;
  auto prepare=kind==0?Prepare0:kind==1?Prepare1:Prepare2;
  if(!gates(p,qn,kn,cum,inverse,rhs,combined,stream) ||
     !prepare(p,qn,kn,cum,inverse,rhs,combined,stream) ||
     !WU(p,qn,kn,cum,inverse,rhs,combined,stream))return false;
  int index=int(p.index64)*8+int(p.packed)*4+int(p.indexed)*2+int(p.write_pool);
  switch(index) {
''' +calls+'''
  } return false;
}
}
'''
    output=folder/"chunk.cpp";output.write_text(runtime)
    (folder/"manifest.json").write_text(json.dumps(manifest,indent=2))
    return [str(output)]
