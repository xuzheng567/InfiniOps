"""Native launch argument selection for MetaX AOT exports."""


def runtime_signature(compiled):
    # Compile-time arguments never appear in the module's launch ABI.
    # Some compilers key constants by argument position rather than name.
    return {
        name: dtype
        for name, dtype in compiled.src.signature.items()
        if dtype != "constexpr" and name not in compiled.src.constants
    }
