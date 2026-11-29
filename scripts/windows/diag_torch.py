"""Print facts that explain a failed 'import torch' on Windows (Python, DLL versions, traceback)."""
import importlib.util
import os
import sys
import traceback


def file_version(path):
    """File version of a Windows DLL, or None."""
    try:
        import ctypes
        from ctypes import wintypes
        ver = ctypes.windll.version
        size = ver.GetFileVersionInfoSizeW(path, None)
        if not size:
            return None
        buf = ctypes.create_string_buffer(size)
        ver.GetFileVersionInfoW(path, 0, size, buf)
        ptr, n = ctypes.c_void_p(), wintypes.UINT()
        ver.VerQueryValueW(buf, "\\", ctypes.byref(ptr), ctypes.byref(n))

        class FixedFileInfo(ctypes.Structure):
            _fields_ = [(f, wintypes.DWORD) for f in (
                "sig", "struc", "fv_ms", "fv_ls", "pv_ms", "pv_ls", "mask", "flags", "os",
                "type", "subtype", "date_ms", "date_ls")]

        fi = ctypes.cast(ptr, ctypes.POINTER(FixedFileInfo)).contents
        return "%d.%d.%d.%d" % (fi.fv_ms >> 16, fi.fv_ms & 0xFFFF, fi.fv_ls >> 16, fi.fv_ls & 0xFFFF)
    except Exception as e:  # diagnostics must never crash
        return "error: %s" % e


print("python:", sys.version)
print("executable:", sys.executable)
base = getattr(sys, "_base_executable", sys.executable)
print("base executable:", base)
dirs = {"base python folder": os.path.dirname(base),
        "System32": os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "System32"),
        "venv root": sys.prefix,
        "venv Library\\bin": os.path.join(sys.prefix, "Library", "bin")}
spec = importlib.util.find_spec("torch")
if spec and spec.submodule_search_locations:
    dirs["torch\\lib"] = os.path.join(list(spec.submodule_search_locations)[0], "lib")
for label, d in dirs.items():
    for name in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            print("%-18s %-20s %s" % (label, name, file_version(p)))
try:
    import importlib.metadata as md
    print("torch package:", md.version("torch"))
except Exception as e:
    print("torch package: not found (%s)" % e)
try:
    import torch
    print("import torch OK:", torch.__version__, "cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
except Exception:
    print("import torch FAILED:")
    traceback.print_exc(file=sys.stdout)
