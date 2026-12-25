"""Build configuration with optional C++17 native kernel extension."""
from __future__ import annotations

import os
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
        base_flags = ["/O2", "/std:c++17", "/EHsc"] if is_msvc else ["-O3", "-std=c++17"]
        avx2_flags = ["/arch:AVX2"] if is_msvc else ["-mavx2", "-mfma"]

        orig_compile = self.compiler.compile

        def _compile_split(
            sources,
            output_dir=None,
            macros=None,
            include_dirs=None,
            debug=False,
            extra_preargs=None,
            extra_postargs=None,
            depends=None,
        ):
            normal_src = []
            avx2_src = []
            for src in sources:
                if src.replace("\\", "/").endswith("native/kernel_avx2.cpp"):
                    avx2_src.append(src)
                else:
                    normal_src.append(src)

            objs = []
            if normal_src:
                objs.extend(
                    orig_compile(
                        normal_src,
                        output_dir=output_dir,
                        macros=macros,
                        include_dirs=include_dirs,
                        debug=debug,
                        extra_preargs=extra_preargs,
                        extra_postargs=list(extra_postargs or []),
                        depends=depends,
                    )
                )
            if avx2_src:
                objs.extend(
                    orig_compile(
                        avx2_src,
                        output_dir=output_dir,
                        macros=macros,
                        include_dirs=include_dirs,
                        debug=debug,
                        extra_preargs=extra_preargs,
                        extra_postargs=list(extra_postargs or []) + avx2_flags,
                        depends=depends,
                    )
                )
            return objs

        self.compiler.compile = _compile_split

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

    sources = [
        "native/kernel_scalar.cpp",
        "native/bindings.cpp",
    ]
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
            language="c++",
        )
    ]


setup(
    ext_modules=_native_extensions(),
    cmdclass={"build_ext": OptionalBuildExt},
)
