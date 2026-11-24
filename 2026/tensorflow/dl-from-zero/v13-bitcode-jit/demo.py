"""Run with Python, NumPy, llvmlite 0.47, and clang++ available."""
import ctypes as C
from pathlib import Path
import re
import random
import shutil
import statistics
import sys
import subprocess
import tempfile
import time

import numpy as np
from llvmlite import binding as llvm

ROOT = Path(__file__).resolve().parent
# (symbol, input slot, output slot); the JIT specializes this interpreter data.
OPS = [("correction", 1, 0), ("temperature_scale", 0, 1),
       ("subtract_correction", 3, 2), ("mask_duplicates", 4, 3)]
PTR = C.c_void_p
ABI = [PTR, PTR, PTR, PTR, C.c_int, C.c_int, C.c_float]


def wrapper():
    inputs = ["%scores", "%p", "%logp", "%a", "%b"]
    outputs = ["%logp", "%a", "%b", "%out"]
    calls = []
    signature = "ptr,ptr,ptr,ptr,i32,i32,float"
    declarations = [f"declare void @{name}({signature})" for name, _, _ in OPS]
    for name, src, dst in OPS:
        calls.append(f"call void @{name}(ptr {inputs[src]}, ptr {outputs[dst]}, "
                     "ptr %logp, ptr %ids, i32 %r, i32 %c, float %t)")
    return "\n".join(declarations + ["""
declare noalias ptr @malloc(i64)
declare void @free(ptr)
define void @program(ptr %scores,ptr %p,ptr %ids,ptr %out,i32 %r,i32 %c,float %t) {
  %width = zext i32 %c to i64
  %height = zext i32 %r to i64
  %colbytes = mul i64 %width,4
  %bytes = mul i64 %colbytes,%height
  %logp = call ptr @malloc(i64 %colbytes)
  %a = call ptr @malloc(i64 %bytes)
  %b = call ptr @malloc(i64 %bytes)
""", *calls, "call void @free(ptr %b)", "call void @free(ptr %a)",
                       "call void @free(ptr %logp)", "ret void", "}"])


def compile_chain(bitcode, target, label, artifacts):
    source = wrapper()
    if bitcode:
        kernels = llvm.parse_bitcode(bitcode)
        # Give the caller the same ISA contract as the C++ functions.
        attrs = b" ".join(kernels.get_function("correction").attributes).decode()
        target_attrs = " ".join(re.findall(r'"target-(?:cpu|features)"="[^"]*"', attrs))
        source = source.replace("float %t) {", "float %t) " + target_attrs + " {")
    mod = llvm.parse_assembly(source)
    mod.triple = llvm.get_default_triple()
    if bitcode:
        mod.link_in(kernels)
        for name, _, _ in OPS:
            mod.get_function(name).linkage = "internal"
    mod.verify()
    pb = llvm.create_pass_builder(target, llvm.PipelineTuningOptions(speed_level=3))
    pb.getModulePassManager().run(mod, pb)
    body = str(mod.get_function("program"))
    (artifacts / (label + ".ll")).write_text(str(mod))
    ops_left = [name for name, _, _ in OPS if "@" + name + "(" in body]
    allocations = sum("@malloc(" in ln and "call" in ln for ln in body.splitlines())
    print(label, "remaining_step_calls=", ops_left, "malloc_sites=", allocations)
    engine = llvm.create_mcjit_compiler(mod, target)
    engine.finalize_object()
    return engine, C.CFUNCTYPE(None, *ABI)(engine.get_function_address("program"))


def main(tmp):
    compiler = shutil.which("clang++")
    flags = [compiler, "-std=c++17", "-O3", "-ffp-contract=off"]
    if sys.platform == "darwin":
        flags.append("-fno-stack-check")  # LLVM MCJIT lacks the Apple stack probe.
    subprocess.run([*flags, "-fPIC", "-shared", "ops.cpp", "dispatch.cpp",
                    "-o", str(tmp / "ops.so")], cwd=ROOT, check=True)
    subprocess.run([*flags, "-Xclang", "-disable-llvm-passes", "-emit-llvm", "-c", "ops.cpp", "-o", str(tmp / "ops.bc")],
                   cwd=ROOT, check=True)
    lib = C.CDLL(str(tmp / "ops.so"))
    lib.manual.argtypes, lib.interpreted.argtypes = ABI, ABI + [PTR, PTR]
    lib.manual.restype = lib.interpreted.restype = None
    addresses = [C.cast(getattr(lib, n), PTR).value for n, _, _ in OPS]
    funcs = (PTR * 4)(*addresses)
    edges = (C.c_int * 8)(*[slot for _, src, dst in OPS for slot in (src, dst)])
    for (name, _, _), addr in zip(OPS, addresses):
        llvm.add_symbol(name, addr)
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    engines = []
    runners = {"dispatch": lambda *args: lib.interpreted(*args, funcs, edges),
               "manual": lib.manual}
    artifacts = ROOT / "ir"
    artifacts.mkdir(exist_ok=True)
    for label, definitions in [("calls", None), ("linked", (tmp / "ops.bc").read_bytes())]:
        tm = llvm.Target.from_default_triple().create_target_machine(
            cpu=llvm.get_host_cpu_name(), features=llvm.get_host_cpu_features().flatten())
        start = time.perf_counter()
        engine, runners[label] = compile_chain(definitions, tm, label, artifacts)
        engines.append(engine)
        print(label, "cold_ms(including_IR_dump)=", round((time.perf_counter()-start)*1000, 3))
    rng = np.random.default_rng(101)
    for rows, cols in [(1, 3), (32, 128), (256, 1024)]:
        ids = np.arange(cols, dtype=np.int32) % 17
        ids[-1] = ids[0]
        s = rng.normal(size=(rows, cols)).astype("f")
        p = rng.uniform(0, 1.25, cols).astype("f")
        p[0] = 0
        out = np.empty_like(s)
        ref = s / np.float32(.75) - np.log(np.clip(p, 1e-6, 1))
        mask = ids[:rows,None] == ids[None,:]
        mask[np.arange(rows), np.arange(rows)] = False
        ref[mask] += np.float32(-np.finfo(np.float32).max / 100)
        args = [v.ctypes.data for v in (s, p, ids, out)] + [rows, cols, .75]
        times = {name: [] for name in runners}
        order = list(runners)
        shuffle = random.Random(15)
        for turn in range(34):
            shuffle.shuffle(order)
            for key in order:
                begin = time.perf_counter_ns()
                runners[key](*args)
                end = time.perf_counter_ns()
                if turn < 3: np.testing.assert_allclose(out, ref, rtol=2e-6, atol=2e-6)
                else: times[key].append((end-begin)/1000)
        print((rows, cols), "median_us", {k: round(statistics.median(v),3) for k,v in times.items()})


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        main(Path(directory))
