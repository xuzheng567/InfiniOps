"""Native launch argument selection for MetaX AOT exports."""


def runtime_signature(compiled):
    # Compile-time arguments never appear in the module's launch ABI.
    # Some compilers key constants by argument position rather than name.
    return {
        name: dtype
        for name, dtype in compiled.src.signature.items()
        if dtype != "constexpr" and name not in compiled.src.constants
    }


def scratch_arguments(compiled):
    # Compilers exposing scratch metadata append these pointers to the ABI,
    # even when no storage is required. Reject nonempty scratch until the
    # native provider owns an allocation with the required lifetime/alignment.
    metadata = getattr(compiled, "metadata", None)
    names = []
    for name in ("global_scratch", "profile_scratch"):
        size = getattr(metadata, name + "_size", None)
        if size is None:
            continue
        if size != 0:
            raise ValueError(f"Native MetaX AOT does not support {name} size {size}")
        names.append(name)
    return names
