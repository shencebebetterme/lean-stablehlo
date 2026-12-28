"""Compile the actual serialized StableHLO through one or both CPU backends."""

from importlib.metadata import version
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import jax
import ml_dtypes
import numpy as np

from attention_gate import digest
from attention_ir import parse, static
from check_mlir import make_ir_context, require
from replay_qkv import CPU


DTYPES = {
    "i1": np.bool_, "i8": np.int8, "i16": np.int16, "i32": np.int32, "i64": np.int64,
    "ui8": np.uint8, "f16": np.float16, "bf16": ml_dtypes.bfloat16, "f32": np.float32,
}


def signature(data):
    with make_ir_context() as ctx:
        _, module, _ = parse(data, ctx)
        block = module.body.operations[0].body.blocks[0]
        return [static(x) for x in block.arguments], [static(x) for x in list(block.operations)[-1].operands]


def check_array(label, x, expected):
    shape, dtype = expected
    require(list(x.shape) == shape and x.dtype == DTYPES[dtype],
            f"{label} must have shape {shape} and dtype {dtype}")


def load_inputs(data, path):
    inputs, _ = signature(data)
    names = [f"arg{i}" for i in range(len(inputs))]
    with np.load(path, allow_pickle=False) as values:
        require(sorted(values.files) == sorted(names), f"expected NPZ keys {names}")
        args = []
        for name, (_, dtype) in zip(names, inputs, strict=True):
            x = values[name]
            # A NumPy archive does not preserve the registered bfloat16 type.
            if dtype == "bf16" and x.dtype == np.uint16:
                x = x.view(ml_dtypes.bfloat16)
            args.append(x)
    for name, array, expected in zip(names, args, inputs, strict=True):
        check_array(name, array, expected)
    return tuple(args)


class XLA(CPU):
    def __call__(self, *args):
        # A graph may carry an i64 input through the surrounding context.
        # JAX device_put defaults to narrowing those inputs to i32.
        with jax.enable_x64():
            return super().__call__(*args)


class IREE:
    def __init__(self, data, *, phases=None, keep_f64=False):
        try:
            import iree.runtime as rt
        except ImportError as error:
            raise ValueError("install requirements-iree.txt for IREE CPU") from error
        local = Path(sys.executable).with_name("iree-compile")
        compiler = str(local) if local.is_file() else shutil.which("iree-compile")
        require(compiler, "missing iree-compile, install requirements-iree.txt")
        extra = [f"--dump-compilation-phases-to={phases}"] if phases else []
        if keep_f64:
            extra.append("--iree-input-demote-f64-to-f32=false")
        result = subprocess.run(
            [compiler, "-", *extra, "--iree-input-type=stablehlo", "--iree-hal-target-backends=llvm-cpu",
             "--iree-llvmcpu-target-cpu=host", "-o", "-"], input=data, capture_output=True, timeout=180,
        )
        require(result.returncode == 0 and result.stdout,
                "IREE compilation failed: " + result.stderr.decode(errors="replace")[:1500])
        self.binary = result.stdout
        self.config = rt.Config("local-sync")
        module = rt.VmModule.copy_buffer(self.config.vm_instance, self.binary)
        self.executor = rt.load_vm_module(module, self.config)

    def __call__(self, *args):
        result = self.executor.main(*args)
        arrays = result if isinstance(result, (list, tuple)) else (result,)
        return tuple(np.asarray(x.to_host()).copy() for x in arrays)


def compile_cpu(data, backend, artifact=None, *, capture_flow=False, keep_f64=False):
    if backend == "iree":
        if capture_flow:
            require(artifact is not None, "Flow IR needs a destination")
            with tempfile.TemporaryDirectory() as phases:
                runner = IREE(data, phases=phases, keep_f64=keep_f64)
                files = list(Path(phases).glob("*.flow.mlir"))
                require(len(files) == 1, "expected one IREE Flow module")
                artifact.with_suffix(".flow.mlir").write_bytes(files[0].read_bytes())
        else:
            runner = IREE(data, keep_f64=keep_f64)
        if artifact:
            artifact.with_suffix(".vmfb").write_bytes(runner.binary)
    else:
        require(backend == "xla" and not keep_f64, "unknown CPU backend or IREE-only flag on XLA")
        runner = XLA(data)
        if artifact:
            artifact.with_suffix(".hlo").write_text(runner.hlo())
    return runner


def engines(name):
    require(name in ("iree", "xla", "both"), "unknown CPU backend")
    return ("xla", "iree") if name == "both" else (name,)


def versions(name):
    packages = ["jax", "jaxlib", "numpy"]
    if "iree" in engines(name):
        packages += ["iree-base-compiler", "iree-base-runtime"]
    return {key: version(key) for key in packages}


def difference(left, right):
    require(left.shape == right.shape and left.dtype == right.dtype, "output shape or dtype changed")
    raw = [x.tobytes(order="C") for x in (left, right)]
    old, new = (np.frombuffer(data, np.uint8).reshape(left.size, left.itemsize) for data in raw)
    changed = np.flatnonzero(np.any(old != new, axis=1))
    result = {"shape": left.shape, "dtype": str(left.dtype), "elements": left.size,
              "changed": len(changed), "before_sha256": digest(raw[0]), "after_sha256": digest(raw[1])}
    if len(changed):
        first = int(changed[0])
        result["first_index"] = tuple(map(int, np.unravel_index(first, left.shape)))
        result["first_bytes"] = [x[first].tobytes().hex() for x in (old, new)]
        if left.dtype.kind in "iub":
            lo, hi = np.minimum(left, right), np.maximum(left, right)
            # Unsigned subtraction is exact even across the signed i64 extremes.
            result["max_abs_finite"] = int((hi.astype(np.uint64) - lo.astype(np.uint64)).max())
            result["nonfinite_pairs"] = 0
            return result
        a, b = (x.astype(np.float64) for x in (left, right))
        finite = np.isfinite(a) & np.isfinite(b)
        result["max_abs_finite"] = float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else None
        result["nonfinite_pairs"] = int(np.count_nonzero(~finite))
    return result


def compare(before, after, arrays, backend, root=None):
    inputs, results = signature(before)
    require((inputs, results) == signature(after), "executable ABI changed")
    for i, (x, spec) in enumerate(zip(arrays, inputs, strict=True)):
        check_array(f"arg{i}", x, spec)
    observations = {}
    for engine in engines(backend):
        values = []
        for name, data in (("before", before), ("after", after)):
            executable = compile_cpu(data, engine, root / f"{engine}_{name}" if root else None)
            outputs = executable(*arrays)
            for i, (x, spec) in enumerate(zip(outputs, results, strict=True)):
                check_array(f"output {i}", x, spec)
            values.append(outputs)
        observations[engine] = [difference(a, b) for a, b in zip(*values, strict=True)]
    return {"outputs": observations, "versions": versions(backend),
            "inputs_sha256": [digest(x.tobytes(order="C")) for x in arrays],
            "equal_bytes": all(item["changed"] == 0 for checks in observations.values() for item in checks)}
