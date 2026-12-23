"""Wake-Sleep Memory Agent package."""

from __future__ import annotations

import ctypes
import os
import sys

if sys.platform == "win32":
    _sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    for _dll in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"):
        _dll_path = os.path.join(_sys32, _dll)
        if os.path.isfile(_dll_path):
            try:
                ctypes.WinDLL(_dll_path)
            except OSError:
                pass
