"""Copy a current Microsoft Visual C++ runtime (installed by the PyPI package msvc-runtime) into the
folders that torch searches before System32 (venv\\Library\\bin and torch\\lib).
This fixes 'WinError 1114 ... c10.dll' when the system runtime is older than the one torch needs.
No admin rights are needed. Nothing outside the venv is changed."""
import importlib.util
import os
import shutil
import sys

NAMES = ["msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll",
         "msvcp140_codecvt_ids.dll", "vcruntime140.dll", "vcruntime140_1.dll", "concrt140.dll",
         "vcomp140.dll"]
found = {}
for d in (sys.prefix, os.path.join(sys.prefix, "Scripts"), os.path.join(sys.prefix, "Library", "bin")):
    for n in NAMES:
        p = os.path.join(d, n)
        if os.path.isfile(p) and n not in found:
            found[n] = p
print("runtime DLLs found:", ", ".join(sorted(found)) or "none")
targets = [os.path.join(sys.prefix, "Library", "bin")]
spec = importlib.util.find_spec("torch")
if spec and spec.submodule_search_locations:
    targets.append(os.path.join(list(spec.submodule_search_locations)[0], "lib"))
for t in targets:
    os.makedirs(t, exist_ok=True)
    n = 0
    for name, p in found.items():
        dst = os.path.join(t, name)
        if os.path.normcase(os.path.abspath(p)) != os.path.normcase(os.path.abspath(dst)):
            shutil.copy2(p, dst)
            n += 1
    print("copied %d DLLs to %s" % (n, t))
# The base Python (for example Anaconda) can ship an old msvcp140.dll in its own folder. Windows searches
# that folder first, so copies elsewhere are not used. A DLL that is already loaded is reused by name, so
# a .pth hook in the venv loads the new runtime by full path at interpreter start, before torch loads.
import sysconfig
site = sysconfig.get_paths()["purelib"]
hook = os.path.join(site, "repcov_msvc_preload.py")
with open(hook, "w", encoding="utf-8") as f:
    f.write('''"""Load a current MSVC C++ runtime at interpreter start (venv only, written by repcov fix_msvc.py)."""
import os
import sys
if os.name == "nt":
    import ctypes
    _d = os.path.join(sys.prefix, "Library", "bin")
    for _n in ("vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
               "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll", "concrt140.dll"):
        _p = os.path.join(_d, _n)
        if os.path.isfile(_p):
            try:
                ctypes.WinDLL(_p)
            except OSError:
                pass
''')
with open(os.path.join(site, "repcov_msvc_preload.pth"), "w", encoding="utf-8") as f:
    f.write("import repcov_msvc_preload\n")
print("wrote the preload hook in", site)
sys.exit(0 if found else 1)
