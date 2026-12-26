"""Check that only the AVX2 unit of mcpricing._native contains AVX instructions.

Run from the repository root:  python native/check_isa.py [--reverse]

Builds the extension in a temporary folder and checks two things.

1. kernel_avx2 defines one external symbol, the table avx2_kernel. The linker can therefore not
   use its code in place of an inline function of another unit, whatever the order of the objects,
   and nothing reaches its code except through the table, which find_kernel hands out only after
   the CPU check.
2. In the linked extension every AVX instruction (VEX or EVEX encoded, mnemonic starting with v)
   lies in code that the linker map attributes to kernel_avx2. Parts of the C++ runtime that are
   linked in statically select their own instructions at run time; they are listed, not checked.

--reverse links the AVX2 object first, the order that turns a violation of 1 into one of 2.
Uses nm and objdump, or dumpbin with Visual C++. Exit status 1 if a check fails.
"""
import bisect
from collections import Counter
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import sysconfig
import tempfile

UNITS = ("engine", "kernel_scalar", "kernel_avx2", "bindings")
MSVC = sys.platform == "win32"
VEX = re.compile(r"^v[a-z0-9]+$")
NOT_VEX = {"verr", "verw", "vmcall", "vmlaunch", "vmresume", "vmxoff"}


def run(*command, **options):
    return subprocess.run(command, check=True, capture_output=True, text=True, errors="replace", **options).stdout


def dumpbin():
    root = Path(os.environ["ProgramFiles(x86)"], "Microsoft Visual Studio")
    studio = run(root/"Installer/vswhere.exe", "-latest", "-products", "*", "-property", "installationPath").strip()
    return str(sorted(Path(studio).glob("VC/Tools/MSVC/*/bin/Hostx64/x64/dumpbin.exe"))[-1])


def build(folder, reverse):
    """Compile and link; returns the object files, the extension and the linker map."""
    link_map = folder/"link.map"
    key, flag = ("_LINK_", f"/MAP:{link_map}") if MSVC else ("LDFLAGS", f"-Wl,-Map={link_map}")
    environment = {**os.environ, key: f'{os.environ.get(key, "")} {flag}'.strip()}
    if reverse:
        environment["MCPRICING_AVX2_FIRST"] = "1"
    run(sys.executable, "setup.py", "build_ext", "--force", "--build-temp", str(folder/"temp"),
        "--build-lib", str(folder/"lib"), env=environment)
    objects = {path.stem: path for path in folder.glob("temp/**/native/*.o*")}
    (extension,) = [path for path in folder.glob("lib/**/_native*") if path.suffix in (".pyd", ".so")]
    return objects, extension, link_map


def external_symbols(path):
    """Symbols the object file defines and other files can see, weak ones included."""
    if MSVC:
        rows = re.findall(r"^\S+ \S+ +(\S+) .*External +\| (\S+)", run(dumpbin(), "/nologo", "/symbols", str(path)), re.M)
        # String literals and floating-point constants are shared between units by value; not code.
        return [name for section, name in rows if section != "UNDEF" and not name.startswith(("??_C@", "__real@", "__xmm@", "__ymm@"))]
    rows = (line.split() for line in run("nm", "--extern-only", "--defined-only", str(path)).splitlines())
    return [row[-1] for row in rows if row]


def code_ranges(link_map):
    """Sorted (start address, origin) of the pieces of code in the linked file."""
    text = link_map.read_text(errors="replace")
    if MSVC:
        return sorted((int(address, 16), origin) for address, origin in
                      re.findall(r"^ 0001:\S+ +\S+ +([0-9a-f]{16}) f? ?i? *(\S+)$", text, re.M))
    pieces = re.findall(r"^ \.text\S*\s+0x([0-9a-f]+)\s+0x([0-9a-f]+) (\S+)$", text, re.M)
    return sorted((int(start, 16), origin) for start, size, origin in pieces if int(size, 16))


def avx_by_origin(extension, link_map):
    """Number of AVX instructions per object file of the linked extension."""
    if MSVC:
        listing = run(dumpbin(), "/nologo", "/disasm:nobytes", str(extension))
        rows = re.findall(r"^  ([0-9A-F]{16}): (\S+)", listing, re.M)
    else:
        listing = run("objdump", "-d", "--no-show-raw-insn", str(extension))
        rows = re.findall(r"^ *([0-9a-f]+):\s+(\S+)", listing, re.M)
    ranges = code_ranges(link_map)
    starts = [start for start, _ in ranges]
    if len(rows) < 1000 or not any("kernel_scalar" in origin for _, origin in ranges):
        raise RuntimeError("Could not read the disassembly or the linker map.")
    return Counter(ranges[max(bisect.bisect_right(starts, int(address, 16))-1, 0)][1]
                   for address, name in rows if VEX.match(name) and name not in NOT_VEX)


def print_defaults():
    """Whether the compiler, alone and with the flags of Python and the environment, would use AVX unasked."""
    compiler = (os.environ.get("CXX") or sysconfig.get_config_var("CXX") or "c++").split()
    flags = [flag for source in (sysconfig.get_config_var("CFLAGS"), os.environ.get("CFLAGS"), os.environ.get("CXXFLAGS"))
             for flag in (source or "").split() if flag.startswith("-m")]
    for name, extra in (("compiler alone", []), (f"with inherited flags {flags}", flags)):
        macros = run(*compiler, *extra, "-dM", "-E", "-x", "c++", os.devnull)
        print(f"AVX by default, {name}:", "yes" if "__AVX__" in macros else "no")


def main():
    if platform.machine().lower() not in ("x86_64", "amd64"):
        print("Not an x86-64 machine: there is no AVX2 unit.")
        return 0
    if not MSVC:
        print_defaults()
    with tempfile.TemporaryDirectory() as folder:
        objects, extension, link_map = build(Path(folder), "--reverse" in sys.argv[1:])
        symbols = external_symbols(objects["kernel_avx2"])
        counts = avx_by_origin(extension, link_map)
    ours = {origin: n for origin, n in counts.items() if any(unit+".o" in origin for unit in UNITS)}
    stray = {origin: n for origin, n in ours.items() if "kernel_avx2" not in origin}
    print("external symbols of kernel_avx2:", *symbols, sep="\n  ")
    print("AVX instructions by origin:", *(f"{n:6d}  {origin}" for origin, n in counts.most_common()), sep="\n  ")
    failed = len(symbols) != 1 or "avx2_kernel" not in symbols[0] or bool(stray) or not ours
    print("FAILED" if failed else "passed")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
