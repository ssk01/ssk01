"""Compare four programs on one ABI, target, FP mode and input set."""
import ctypes as C
import importlib.util
from pathlib import Path
import random
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

from llvmlite import binding as llvm
import numpy as np

from emit import STEPS, emit

ROOT = Path(__file__).resolve().parent
V13 = ROOT.parent / "v13-bitcode-jit"
spec = importlib.util.spec_from_file_location("tensor_jit", V13 / "demo.py")
v13 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v13)
SYMBOLS = ["column_logp", *(name for name, _ in STEPS)]


def target():
    return llvm.Target.from_default_triple().create_target_machine(
        cpu=llvm.get_host_cpu_name(), features=llvm.get_host_cpu_features().flatten())


def jit(module, entry, label, artifact_dir, vectorize=True):
    tm = target()
    module.verify()
    tuning = llvm.PipelineTuningOptions(speed_level=3)
    tuning.loop_vectorization = tuning.slp_vectorization = vectorize
    pb = llvm.create_pass_builder(tm, tuning)
    pb.getModulePassManager().run(module, pb)
    body = str(module.get_function(entry))
    left = [symbol for symbol in SYMBOLS if "@" + symbol + "(" in body]
    allocs = sum("call" in line and "@malloc(" in line for line in body.splitlines())
    print(label, "scalar_calls", left, "malloc_sites", allocs, "vector_fdiv_sites", body.count("fdiv <"))
    (artifact_dir / (label + ".ll")).write_text(str(module))
    engine = llvm.create_mcjit_compiler(module, tm)
    engine.finalize_object()
    return (engine, C.CFUNCTYPE(None, *v13.ABI)(engine.get_function_address(entry)),
            left, allocs)


def benchmark(runners):
    rng = np.random.default_rng(21)
    order = list(runners)
    shuffle = random.Random(21)
    for rows, cols in [(1, 3), (32, 128), (256, 1024)]:
        ids = np.arange(cols, dtype="i") % 17
        ids[-1] = ids[0]
        scores = rng.normal(size=(rows, cols)).astype("f")
        p = rng.uniform(0, 1.2, cols).astype("f")
        p[0] = 0
        out = np.empty_like(scores)
        expected = scores / np.float32(.75) - np.log(np.clip(p, 1e-6, 1))
        mask = ids[:rows,None] == ids[None,:]
        np.fill_diagonal(mask, False)
        expected[mask] += np.float32(-np.finfo("f").max/100)
        args = [a.ctypes.data for a in (scores,p,ids,out)] + [rows,cols,.75]
        times = {name: [] for name in runners}
        for i in range(45):
            shuffle.shuffle(order)
            for name in order:
                start = perf_counter_ns()
                runners[name](*args)
                elapsed = perf_counter_ns() - start
                if i < 4:
                    np.testing.assert_allclose(out, expected, rtol=2e-6, atol=2e-6)
                else:
                    times[name].append(elapsed / 1000)
        print((rows,cols), "median_us", {k:round(median(v),3) for k,v in times.items()})


def main(tmp):
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    ir = ROOT / "ir"
    ir.mkdir(exist_ok=True)
    (ir / "loop.cpp").write_text(emit())
    for src in (V13/"ops.cpp", V13/"dispatch.cpp", ROOT/"elements.cpp", ir/"loop.cpp"):
        shutil.copy(src, tmp)
    flags = [shutil.which("clang++"), "-std=c++17", "-O3", "-ffp-contract=off"]
    if sys.platform == "darwin":
        flags.append("-fno-stack-check")

    def bitcode(stem):
        subprocess.run([*flags, "-Xclang", "-disable-llvm-passes", "-emit-llvm",
                        "-c", stem+".cpp", "-o", stem+".bc"], cwd=tmp, check=True)
        return (tmp / (stem+".bc")).read_bytes()

    tensor_ops, elements, loop, hand = map(bitcode, ["ops", "elements", "loop", "dispatch"])
    subprocess.run([*flags, "-shared", "-fPIC", "elements.cpp", "-o", "elements.so"],
                   cwd=tmp, check=True)
    lib = C.CDLL(str(tmp / "elements.so"))
    for name in SYMBOLS:
        llvm.add_symbol(name, C.cast(getattr(lib,name), C.c_void_p).value)

    engines = []
    runners = {}
    e, runners["tensor"] = v13.compile_chain(tensor_ops, target(), "tensor", ir)
    engines.append(e)
    for label in ("opaque", "scalar", "manual", "scalar_novec", "manual_novec"):
        kind = label.split("_")[0]
        module = llvm.parse_bitcode(hand if kind == "manual" else loop)
        if kind == "scalar":
            module.link_in(llvm.parse_bitcode(elements))
            for name in SYMBOLS:
                module.get_function(name).linkage = "internal"
        entry = "manual" if kind == "manual" else "program"
        e, runners[label], left, allocs = jit(module, entry, label, ir, not label.endswith("_novec"))
        assert allocs == 1 and left == (SYMBOLS if label == "opaque" else [])
        engines.append(e)
    benchmark(runners)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        main(Path(directory))
