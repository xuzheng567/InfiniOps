"""Export guarded C550 GEMV binaries from NineToothed, for the opt-in example."""
import argparse
import hashlib
import importlib.util
import json
import pathlib

import torch
import triton
import ninetoothed as nt
import ninetoothed.language as ntl
from ninetoothed.compiler import CompileRequest, DEFAULT_COMPILER
from ninetoothed.compiler.runtime import _binding_value


def arrangement(vector, matrix, output, width=8192):
    matrix_tiled = matrix.tile((1, width))
    vector_tiled = vector.tile((1, width)).expand((matrix_tiled.shape[0], -1))
    return vector_tiled, matrix_tiled, output.tile((1,))


def application(vector, matrix, output):
    product = vector.to(ntl.float32) * matrix.to(ntl.float32)
    output = ntl.sum(product, axis=1).to(output.dtype)


def export(directory):
    target = triton.runtime.driver.active.get_current_target()
    if (target.backend, target.arch, target.warp_size) != ("maca", 80, 64):
        raise RuntimeError(f"Requires the tested MetaX C550 vendor Triton target, got {target}")
    metadata = {"torch": torch.__version__, "triton": triton.__version__,
                "ninetoothed_source": nt.__file__, "target": repr(target), "kernels": {}}
    for k in (5120, 8704):
        width = 1 << (k - 1).bit_length()
        rows = nt.Symbol("ROWS")

        def arrange(vector, matrix, output):
            return arrangement(vector, matrix, output, width=width)

        name = f"nt_metax_gemv_bf16_k{k}"
        compilation = DEFAULT_COMPILER.compile(CompileRequest(
            arrangement=arrange, application=application,
            tensors=(nt.Tensor(shape=(1, k), dtype="bfloat16", other=0),
                     nt.Tensor(shape=(rows, k), dtype="bfloat16", other=0),
                     nt.Tensor(shape=(rows,), dtype="bfloat16")),
            backend="triton", platform="metax-c550", kernel_name=name,
            num_warps=4, num_stages=1, max_num_configs=1))
        output = directory / str(k)
        output.mkdir(parents=True, exist_ok=True)
        source = output / "kernel.py"
        source.write_text(compilation.artifact.primary_source)
        spec = importlib.util.spec_from_file_location(name, source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        kernel = getattr(module, name + "_kernel")
        inputs = (torch.empty((1, k), dtype=torch.bfloat16, device="cuda"),
                  torch.empty((5120, k), dtype=torch.bfloat16, device="cuda"),
                  torch.empty((5120,), dtype=torch.bfloat16, device="cuda"))
        public = dict(zip(compilation.launch_abi.public_args, inputs))
        bindings = [b for b in compilation.launch_abi.kernel_args
                    if b.kind not in ("meta", "constexpr")]
        args = [_binding_value(b, public) for b in bindings]
        compiled = kernel.run(*args, BLOCK=width, grid=(5120,), num_warps=4,
                              num_stages=1, warmup=True)
        native = {n: t for n, t in compiled.src.signature.items()
                  if n not in compiled.src.constants}
        if list(native.values()) != ["*bf16", "*bf16", "*bf16", "i32", "i32", "i32"]:
            raise RuntimeError(f"Unsupported native argument ABI: {native}")
        if compiled.metadata.shared != 16 or compiled.metadata.num_warps != 4:
            raise RuntimeError("Native launch geometry changed; update and revalidate the launcher")
        binary = compiled.asm["mcfatbin"]
        (output / "kernel.mcfatbin").write_bytes(binary)
        metadata["kernels"][str(k)] = {
            "sha256": hashlib.sha256(binary).hexdigest(), "symbol": compiled.metadata.name,
            "signature": native, "constants": compiled.src.constants,
            "specialization": "16-byte aligned pointers, ROWS divisible by 16, contiguous rows",
            "num_warps": 4, "warp_size": 64, "shared_bytes": 16}
        print(f"exported k={k}: {len(binary)} bytes", flush=True)
    (directory / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=pathlib.Path)
    export(parser.parse_args().output_dir)
