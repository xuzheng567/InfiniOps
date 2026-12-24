import itertools
import os

import ninetoothed
import ntops

_BLOCK_SIZES = (256, 512)

_DTYPES = ("float32", "float16", "bfloat16")

_DEFAULT_NDIMS = (2, 3, 4)

_CONFIGS = tuple(
    (
        (),
        {
            "ndim": ndim,
            "num_normalized_dims": 1,
            "input_dtype": dtype,
            "weight_dtype": dtype,
            "output_dtype": dtype,
            "block_size": block_size,
        },
        {},
    )
    for ndim, dtype, block_size in itertools.product(
        _DEFAULT_NDIMS,
        (getattr(ninetoothed, name) for name in _DTYPES),
        _BLOCK_SIZES,
    )
)


def build(output_dir):
    variant_dir = output_dir / "rms_norm"
    variant_dir.mkdir(parents=True, exist_ok=True)
    premake, configs = ntops.kernels.rms_norm.premake, _CONFIGS
    if os.environ.get("NINETOOTHED_PLATFORM") == "metax-c550":
        from ntops.kernels.row_rms_norm import premake

        configs = tuple(((), dict(ndim=ndim, num_normalized_dims=1,
                                 input_dtype=dtype, weight_dtype=dtype,
                                 output_dtype=dtype, block_size=8192,
                                 eps_dtype="float64"), {})
                        for ndim, dtype in itertools.product(_DEFAULT_NDIMS,
                            (getattr(ninetoothed, name) for name in _DTYPES)))
    ninetoothed.build(
        premake,
        configs,
        meta_parameters=("block_size",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_rms_norm",
        output_dir=variant_dir,
        lazy=False,
        num_warps=4,
        num_stages=1,
        max_num_configs=1,
    )
