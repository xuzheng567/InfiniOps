"""Build C550 BF16 row norms from NineToothed and embed their MACA binaries."""
import hashlib
import importlib.util
import json
import pathlib

import ninetoothed as nt
import ninetoothed.language as ntl
import torch
import triton
from ninetoothed.compiler import CompileRequest, DEFAULT_COMPILER
from ninetoothed.compiler.runtime import _binding_value
from metax_aot import runtime_signature, scratch_arguments


def arrangement(x, residual, weight, epsilon, output):
    x = x.tile((1, 8192))
    residual = residual.tile((1, 8192))
    weight = weight.tile((1, 8192)).expand((x.shape[0], -1))
    return x, residual, weight, epsilon, output.tile((1, 8192))


def rms(x, residual, weight, epsilon, output):
    value = x.to(ntl.float32)
    scale = ntl.rsqrt(ntl.sum(value * value) / 5120 + epsilon)
    # Match the native RMS kernel's multiplication order.
    output = (value * weight.to(ntl.float32) * scale).to(output.dtype)


def fused(x, residual, weight, epsilon, output):
    value = (x.to(ntl.float32) + residual.to(ntl.float32)).to(residual.dtype)
    value = value.to(ntl.float32)
    scale = ntl.rsqrt(ntl.sum(value * value) / 5120 + epsilon)
    residual = value.to(residual.dtype)
    output = (value * scale * weight.to(ntl.float32)).to(output.dtype)


def generate(output_dir):
    target = triton.runtime.driver.active.get_current_target()
    if (target.backend, target.arch, target.warp_size) != ("maca", 80, 64):
        raise RuntimeError(f"MetaX row norm currently requires C550: {target}")
    output_dir = pathlib.Path(output_dir) / "metax_norms"
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = []
    manifest = {"target": repr(target), "torch": torch.__version__,
                "triton": triton.__version__, "ninetoothed": nt.__file__, "kernels": {}}
    # An odd row count avoids specializing ROWS as 1 or a multiple of 16.
    warm_rows = 127
    for name, application in (("rms", rms), ("fused", fused)):
        rows = nt.Symbol("ROWS")
        kernel_name = f"nt_metax_{name}_bf16_5120"
        comp = DEFAULT_COMPILER.compile(CompileRequest(
            arrangement=arrangement, application=application,
            tensors=(nt.Tensor(shape=(rows, 5120), dtype="bfloat16", other=0),
                     nt.Tensor(shape=(rows, 5120), dtype="bfloat16", other=0),
                     nt.Tensor(shape=(1, 5120), dtype="bfloat16", other=0),
                     nt.Tensor(0, dtype="float32"),
                     nt.Tensor(shape=(rows, 5120), dtype="bfloat16")),
            backend="triton", platform="metax-c550", kernel_name=kernel_name,
            num_warps=4, num_stages=1, max_num_configs=1))
        if comp.artifact.metadata["ssa_schedule"]["reduction"]["mode"] != "row-vector":
            raise RuntimeError("MetaX norms require a proved vector reduction schedule")
        source = output_dir / (name + ".py")
        source.write_text(comp.artifact.primary_source)
        spec = importlib.util.spec_from_file_location(kernel_name, source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        kernel = getattr(module, kernel_name + "_kernel")
        inputs = (torch.empty((warm_rows, 5120), device="cuda", dtype=torch.bfloat16),
                  torch.empty((warm_rows, 5120), device="cuda", dtype=torch.bfloat16),
                  torch.empty((1, 5120), device="cuda", dtype=torch.bfloat16), 1e-6,
                  torch.empty((warm_rows, 5120), device="cuda", dtype=torch.bfloat16))
        public = dict(zip(comp.launch_abi.public_args, inputs))
        bindings = [b for b in comp.launch_abi.kernel_args if b.kind not in ("meta", "constexpr")]
        args = [_binding_value(b, public) for b in bindings]
        compiled = kernel.run(*args, BLOCK=8192, grid=(warm_rows,), num_warps=4,
                              num_stages=1, warmup=True)
        binary = compiled.asm["mcfatbin"]
        native = runtime_signature(compiled)
        values = dict(zip((b.name for b in bindings), args))
        expressions = {"x": "input", "residual": "residual", "weight": "weight",
                       "epsilon": "epsilon", "output": "output", "ROWS": "rows"}
        declarations, parameters = [], []
        for index, (argument, dtype) in enumerate(native.items()):
            if dtype.startswith("*"):
                if argument not in expressions:
                    raise RuntimeError(f"Unknown pointer argument: {argument}")
                ctype, value = "const void*", expressions[argument]
            elif dtype == "fp32" and argument == "epsilon":
                ctype, value = "float", "epsilon"
            elif dtype == "i32":
                ctype = "int"
                value = "rows" if argument == "ROWS" else str(int(values[argument]))
            else:
                raise RuntimeError(f"Unsupported MetaX norm native ABI: {argument}={dtype}")
            declarations.append(f"  {ctype} arg{index} = {value};")
            parameters.append(f"&arg{index}")
        for scratch in scratch_arguments(compiled):
            declarations.append(f"  void* {scratch} = nullptr;")
            parameters.append(f"&{scratch}")
        if "ROWS" not in native or "epsilon" not in native:
            raise RuntimeError("Runtime rows/epsilon were unexpectedly specialized")
        data = ",".join(str(b) for b in binary)
        function = name.title()
        text = f'''#include "ninetoothed/metax/norms_runtime.h"
namespace infini::ops::ninetoothed::metax {{
alignas(16) static const unsigned char data[] = {{{data}}};
bool Launch{function}(void* input, void* residual, const void* weight,
                     float epsilon, void* output, int rows, void* stream) {{
  auto* kernel = GetKernel({str(name == "fused").lower()}, data, "{compiled.metadata.name}", stream);
  if (!kernel) return false;
{chr(10).join(declarations)}
  void* args[] = {{{','.join(parameters)}}};
  CheckLaunch(mcModuleLaunchKernel(kernel->function, rows, 1, 1, 256, 1, 1,
              {compiled.metadata.shared}, static_cast<mcStream_t>(stream), args, nullptr));
  return true;
}}
}}
'''
        native_source = output_dir / (name + ".cpp")
        native_source.write_text(text)
        sources.append(str(native_source))
        manifest["kernels"][name] = {"sha256": hashlib.sha256(binary).hexdigest(),
            "signature": native, "shared_bytes": compiled.metadata.shared,
            "symbol": compiled.metadata.name, "num_warps": 4}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    sources.append(str(pathlib.Path(__file__).resolve().parents[1] /
                       "src/ninetoothed/metax/norms_runtime.cc"))
    return sources
