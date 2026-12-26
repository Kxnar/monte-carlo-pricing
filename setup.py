"""Build configuration with optional C++17 native kernel extension."""
from __future__ import annotations

import os
from pathlib import Path
import platform
import warnings

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.errors import CCompilerError, CompileError, LinkError, PlatformError


def _is_x86_64() -> bool:
    machine = platform.machine().lower()
    return machine in ("x86_64", "amd64", "x64")


class OptionalBuildExt(build_ext):
    """Build C++17 extension with per-file AVX2 flags; skip cleanly on failure."""

    def run(self) -> None:
        try:
            super().run()
        except (CCompilerError, CompileError, LinkError, PlatformError, OSError, ValueError) as exc:
            warnings.warn(
                f"Optional native extension mcpricing._native could not be built ({exc}); "
                "continuing with pure-Python installation.",
                RuntimeWarning,
                stacklevel=2,
            )

    def build_extensions(self) -> None:
        is_msvc = self.compiler.compiler_type == "msvc"
        # /GL- undoes the /GL of setuptools: with it the linker, not the compiler, would generate
        # the code, and the object files could not be checked for stray AVX2 instructions.
        base_flags = ["/O2", "/std:c++17", "/EHsc", "/GL-"] if is_msvc else ["-O3", "-std=c++17"]
        if not is_msvc and _is_x86_64():
            # The compiler's default target can already include AVX2. Keep the dispatcher
            # and scalar path usable before the CPU check, even on those build hosts.
            base_flags += ["-march=x86-64", "-mno-avx"]
        avx2_flags = ["/arch:AVX2"] if is_msvc else ["-mavx2", "-mfma"]

        compile_all = self.compiler.compile

        def compile_with_avx2_unit(sources, *args, extra_postargs=None, **kwargs):
            # setuptools sorts Extension.sources before calling compile. Set the
            # link order here so check_isa.py --reverse really puts AVX2 first.
            sources = sorted(sources, key=lambda s: Path(s).name == "kernel_avx2.cpp",
                             reverse=bool(os.environ.get("MCPRICING_AVX2_FIRST")))
            objects = []
            for source in sources:
                flags = avx2_flags if Path(source).name == "kernel_avx2.cpp" else []
                objects += compile_all([source], *args, extra_postargs=[*(extra_postargs or []), *flags], **kwargs)
            return objects

        self.compiler.compile = compile_with_avx2_unit

        for ext in self.extensions:
            ext.extra_compile_args = list(base_flags)

        super().build_extensions()


def _native_extensions() -> list[Extension]:
    if os.environ.get("MCPRICING_DISABLE_NATIVE", "").strip().lower() in ("1", "true", "yes"):
        return []
    try:
        import pybind11
    except ImportError:
        warnings.warn(
            "pybind11 is not installed; skipping optional mcpricing._native extension.",
            RuntimeWarning,
            stacklevel=2,
        )
        return []

    sources = ["native/engine.cpp", "native/kernel_scalar.cpp", "native/bindings.cpp"]
    define_macros: list[tuple[str, str | None]] = []
    if _is_x86_64() and os.path.exists("native/kernel_avx2.cpp"):
        sources.append("native/kernel_avx2.cpp")
        define_macros.append(("MCPRICING_HAS_AVX2_TU", "1"))
    else:
        define_macros.append(("MCPRICING_HAS_AVX2_TU", "0"))

    return [
        Extension(
            "mcpricing._native",
            sources=sources,
            include_dirs=[pybind11.get_include(), "native"],
            define_macros=define_macros,
            depends=[str(path) for path in Path("native").glob("*.hpp")],
            language="c++",
        )
    ]


setup(
    ext_modules=_native_extensions(),
    cmdclass={"build_ext": OptionalBuildExt},
)
