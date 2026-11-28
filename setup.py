"""Builds csrc/h618_neon.* and ships it inside the h618_torch package.

The library is plain C with NEON paths, so it builds for any CPU: on the H618 (Cortex-A53) it
uses a hand-scheduled 12x8 kernel, elsewhere portable code. When no compiler is available the
package installs anyway and every op falls back to torch.
"""
import os
import platform
import shutil
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py

HERE = os.path.dirname(os.path.abspath(__file__))
_NAMES = {"win32": "h618_neon.dll", "darwin": "libh618_neon.dylib"}


def _lib_name():
    return _NAMES.get(sys.platform, "libh618_neon.so")


def build_library():
    """Compile the kernel library; returns the built file name or None."""
    csrc = os.path.join(HERE, "csrc")
    src = os.path.join(csrc, "h618_neon.c")
    if not os.path.exists(src):
        print("h618-torch: csrc/h618_neon.c is missing; installing without the kernels")
        return None
    name = _lib_name()
    out = os.path.join(csrc, name)
    cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc:
        print("h618-torch: no C compiler found; installing without the kernels "
              "(pure PyTorch fallback)")
        return None
    cmd = [cc, "-O3", "-shared", "-fPIC", "-pthread", "-fno-math-errno"]
    if sys.platform == "darwin":
        cmd += ["-dynamiclib"]
    tail = ["-o", out, src, "-lm"]
    tune = (["-mcpu=cortex-a53"]
            if platform.machine().lower() in ("aarch64", "arm64") else [])
    try:
        subprocess.check_call(cmd + tune + tail)
    except subprocess.CalledProcessError:
        subprocess.check_call(cmd + tail)
    return name


class BuildWithLib(build_py):
    def run(self):
        super().run()
        name = build_library()
        if name is None:
            return
        dst = os.path.join(self.build_lib, "h618_torch")
        os.makedirs(dst, exist_ok=True)
        shutil.copy2(os.path.join(HERE, "csrc", name), dst)


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(cmdclass={"build_py": BuildWithLib}, distclass=BinaryDistribution)
