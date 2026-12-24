import importlib.util
import pathlib
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("positional_constants", (False, True))
def test_compile_time_parameters_do_not_enter_native_launch(positional_constants):
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts/metax_aot.py"
    spec = importlib.util.spec_from_file_location("metax_aot_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    signature = {"input": "*bf16", "stride": "constexpr" if positional_constants else "i32",
                 "tokens": "i32", "scale": "fp32", "BLOCK": "constexpr"}
    constants = {(1,): 1, (4,): 128} if positional_constants else {"stride": 1, "BLOCK": 128}
    compiled = SimpleNamespace(src=SimpleNamespace(signature=signature, constants=constants))
    result = module.runtime_signature(compiled)
    assert list(result.items()) == [("input", "*bf16"), ("tokens", "i32"), ("scale", "fp32")]


def _load_helper():
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts/metax_aot.py"
    spec = importlib.util.spec_from_file_location("metax_aot_scratch_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scratch_pointers_follow_explicit_parameters_even_for_zero_bytes():
    helper = _load_helper()
    old = SimpleNamespace(metadata=SimpleNamespace(shared=0))
    current = SimpleNamespace(metadata=SimpleNamespace(
        global_scratch_size=0, profile_scratch_size=0))
    assert helper.scratch_arguments(old) == []
    assert helper.scratch_arguments(current) == ["global_scratch", "profile_scratch"]


@pytest.mark.parametrize("scratch", ("global_scratch", "profile_scratch"))
def test_nonempty_scratch_requires_an_owned_allocation(scratch):
    helper = _load_helper()
    metadata = SimpleNamespace(global_scratch_size=0, profile_scratch_size=0)
    setattr(metadata, scratch + "_size", 256)
    with pytest.raises(ValueError, match=scratch):
        helper.scratch_arguments(SimpleNamespace(metadata=metadata))
