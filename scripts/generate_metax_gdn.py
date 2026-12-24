"""AOT export for experimental NT preparation + handwritten Triton recurrence."""
import hashlib
import importlib.util
import itertools
import json
import pathlib
import sys

import ninetoothed as nt
import torch
import triton
from ninetoothed.compiler import CompileRequest, DEFAULT_COMPILER
from ninetoothed.compiler.runtime import _binding_value
from metax_aot import runtime_signature, scratch_arguments


def generate(output_dir):
    target = triton.runtime.driver.active.get_current_target()
    if (target.backend, target.arch, target.warp_size) != ("maca", 80, 64):
        raise RuntimeError(f"GDN export requires C550: {target}")
    folder = pathlib.Path(output_dir) / "metax_gdn"
    folder.mkdir(parents=True, exist_ok=True)
    path = pathlib.Path(__file__).resolve().parents[1] / "examples/ninetoothed_metax_gdn/kernels.py"
    spec = importlib.util.spec_from_file_location("nt_metax_gdn_definitions", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    manifest = {"target": repr(target), "kernels": {}, "recurrence_origin": "handwritten Triton; only preparation is NT-generated"}
    declarations = []

    def export(name, compiled, expressions, grid, identifier, parameters):
        binary = compiled.asm["mcfatbin"]
        signature = runtime_signature(compiled)
        args, body = [], []
        for i, (n, dtype) in enumerate(signature.items()):
            if n not in expressions:
                raise RuntimeError(f"Unmapped GDN launch argument {name}: {n}:{dtype}")
            ctype = "const void*" if dtype.startswith("*") else {"i32": "int", "fp32": "float"}[dtype]
            body.append(f"  {ctype} a{i} = {expressions[n]};")
            args.append(f"&a{i}")
        for scratch in scratch_arguments(compiled):
            body.append(f"  void* {scratch} = nullptr;")
            args.append(f"&{scratch}")
        data = ",".join(str(b) for b in binary)
        declarations.append(f'''
alignas(16) static const unsigned char data_{name}[] = {{{data}}};
bool {name}({parameters}) {{
  auto* kernel = GetGdnKernel({identifier}, data_{name}, "{compiled.metadata.name}", stream);
  if (!kernel) return false;
{chr(10).join(body)}
  void* args[] = {{{','.join(args)}}};
  CheckLaunch(mcModuleLaunchKernel(kernel->function, {grid}, 256, 1, 1,
      {compiled.metadata.shared}, static_cast<mcStream_t>(stream), args, nullptr));
  return true;
}}
''')
        manifest["kernels"][name] = {"sha256": hashlib.sha256(binary).hexdigest(),
            "signature": signature, "shared_bytes": compiled.metadata.shared,
            "symbol": compiled.metadata.name, "warps": 4}

    # Odd runtime sizes avoid value==1/divisibility specialization in the ABI.
    tokens = nt.Symbol("TOKENS")
    tensors = (nt.Tensor(shape=(tokens, 8, 128), dtype="bfloat16", other=0),
               nt.Tensor(0, dtype="float32"), nt.Tensor(shape=(tokens, 8, 128), dtype="float32"))
    x = torch.empty((127, 5120), device="cuda", dtype=torch.bfloat16)[:, :1024].view(127, 8, 128)
    normalized = torch.empty((127, 8, 128), device="cuda", dtype=torch.float32)
    for norm, app in enumerate((module.prepare_unnormalized, module.prepare_normalized)):
        name = f"Prepare{norm}"
        comp = DEFAULT_COMPILER.compile(CompileRequest(arrangement=module.prepare_layout,
            application=app, tensors=tensors, backend="triton", platform="metax-c550",
            kernel_name=f"nt_gdn_prepare_{norm}", num_warps=4, num_stages=1, max_num_configs=1))
        source = folder / (name + ".py")
        source.write_text(comp.artifact.primary_source)
        spec = importlib.util.spec_from_file_location(name, source)
        emitted = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(emitted)
        kernel = getattr(emitted, f"nt_gdn_prepare_{norm}_kernel")
        public = dict(zip(comp.launch_abi.public_args, (x, .125, normalized)))
        bindings = [b for b in comp.launch_abi.kernel_args if b.kind not in ("meta", "constexpr")]
        values = {b.name: _binding_value(b, public) for b in bindings}
        compiled = kernel.run(*values.values(), BLOCK=128, grid=(127 * 8,),
                              num_warps=4, num_stages=1, warmup=True)
        expressions = {}
        for b in bindings:
            if b.kind == "tensor": expressions[b.name] = "input" if b.source == "x" else "output"
            elif b.kind == "scalar": expressions[b.name] = "scale"
            elif b.kind == "shape" and b.dim == 0: expressions[b.name] = "p.tokens"
            elif b.kind == "stride" and b.source == "x" and b.dim == 0: expressions[b.name] = "input_stride"
            else: expressions[b.name] = str(int(values[b.name]))
        export(name, compiled, expressions, "p.tokens * 8, 1, 1", norm,
               "const GdnArgs& p, void* input, void* output, int input_stride, float scale, void* stream")

    # Only FP32 gates in the first native provider. Other dtypes fall back.
    q = normalized; v = torch.empty((1, 127, 24, 128), device="cuda", dtype=torch.bfloat16)
    g = torch.empty((1, 127, 24), device="cuda", dtype=torch.float32)
    state = torch.empty((3, 24, 128, 128), device="cuda", dtype=torch.bfloat16)
    final = torch.empty_like(state[:1])
    for index64, packed, indexed, write_pool in itertools.product((False, True), repeat=4):
        selector = int(index64) * 8 + int(packed) * 4 + int(indexed) * 2 + int(write_pool)
        dtype = torch.int64 if index64 else torch.int32
        cu = torch.tensor([0, 127], device="cuda", dtype=dtype) if packed else None
        ii = torch.tensor([2], device="cuda", dtype=dtype) if indexed else None
        dest = torch.tensor([1], device="cuda", dtype=dtype) if write_pool else None
        compiled = module.register_recurrence.run(q, q, v, g, g, state, v,
            None if write_pool else final, cu, ii, dest, 127, 3, 5120,
            HK=8, HV=24, PACKED=packed, INDEXED=indexed, WRITE_POOL=write_pool,
            BV=16, grid=(24, 8), num_warps=4, num_stages=1, enable_fp_fusion=False, warmup=True)
        expressions = {"Q": "qn", "K": "kn", "V": "p.v", "G": "p.g", "Beta": "p.beta",
            "State": "p.state", "Out": "p.out", "Final": "p.final_state", "Cu": "p.cu",
            "Initial": "p.initial", "Dest": "p.dest", "T": "p.tokens", "Pool": "p.pool", "VS": "p.v_stride"}
        export(f"State{selector}", compiled, expressions, "24, 8, 1", 10 + selector,
               "const GdnArgs& p, void* qn, void* kn, void* stream")
    runtime = '''
#include "ninetoothed/metax/gdn.h"
#include "ninetoothed/metax/norms_runtime.h"
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
namespace infini::ops::ninetoothed::metax {
namespace {
Kernel* GetGdnKernel(int id, const void* image, const char* symbol, void* stream) {
  static thread_local std::map<std::pair<int,int>, std::unique_ptr<Kernel>> cache;
  int device; CheckLaunch(mcGetDevice(&device));
  auto key = std::make_pair(device, id);
  auto found = cache.find(key);
  if (found != cache.end()) return found->second.get();
  mcStreamCaptureStatus capture;
  CheckLaunch(mcStreamIsCapturing(static_cast<mcStream_t>(stream), &capture));
  if (capture != mcStreamCaptureStatusNone) return nullptr;
  mcDeviceProp_t properties{}; CheckLaunch(mcGetDeviceProperties(&properties, device));
  if (std::string(properties.name).find("C550") == std::string::npos || properties.warpSize != 64) return nullptr;
  auto kernel = std::make_unique<Kernel>();
  CheckLaunch(mcModuleLoadData(&kernel->module, image));
  CheckLaunch(mcModuleGetFunction(&kernel->function, kernel->module, symbol));
  return cache.emplace(key, std::move(kernel)).first->second.get();
}
'''
    calls = "\n".join(f"    case {i}: return State{i}(p, qn, kn, stream);" for i in range(16))
    runtime += "\n".join(declarations) + '''
}  // namespace
bool LaunchGdn(const GdnArgs& p, void* scratch, void* stream) {
  const char* enabled = std::getenv("INFINI_OPS_ENABLE_NINETOOTHED_METAX_GDN");
  if (!enabled || (std::string(enabled) != "1" && std::string(enabled) != "chunk")) return false;
  auto* qn = static_cast<float*>(scratch);
  auto* kn = qn + p.tokens * 8 * 128;
  auto prepare = p.norm ? Prepare1 : Prepare0;
  if (!prepare(p, p.q, qn, p.q_stride, .08838834764831845f, stream) ||
      !prepare(p, p.k, kn, p.k_stride, 1.f, stream)) return false;
  if (std::string(enabled) == "chunk" && p.tokens <= 1024)
    return LaunchChunkGdn(p, qn, kn, kn + p.tokens * 8 * 128, stream);
  int selector = int(p.index64)*8 + int(p.packed)*4 + int(p.indexed)*2 + int(p.write_pool);
  switch (selector) {
''' + calls + '''
  }
  return false;
}
}
'''
    output = folder / "gdn.cpp"
    output.write_text(runtime)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return [str(output)]
