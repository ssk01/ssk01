"""Build the Python adapter in a temporary directory and run the examples."""
import argparse
from pathlib import Path
import os
import runpy
import shutil
import subprocess
import sys
import sysconfig
import tempfile

import pybind11


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("script", nargs="?", type=Path, default=root / "demo.py")
    script = parser.parse_args().script.resolve()
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        raise SystemExit("A C++17 compiler is required")
    with tempfile.TemporaryDirectory() as dst:
        for name, src in (("_native", root.parent / "v18-eager-tracing/native.cpp"),
                          ("_rules", root / "rules.cpp")):
            module = Path(dst) / (name + sysconfig.get_config_var("EXT_SUFFIX"))
            cmd = [compiler, "-std=c++17", "-O3", "-ffp-contract=off", "-shared", "-fPIC",
                   "-I" + pybind11.get_include(), "-I" + sysconfig.get_path("include"),
                   f'-DLF_CXX="{compiler}"', str(src), "-o", str(module)]
            cmd += ["-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-ldl"]
            subprocess.run(cmd, check=True)
        sys.path.insert(0, dst)
        sys.dont_write_bytecode = True
        sys.path.insert(1, str(script.parent))
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
