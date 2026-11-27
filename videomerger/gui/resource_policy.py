"""Stable per-process resource profiles; no torch import in the GUI policy."""
import os
import platform
import subprocess
from functools import lru_cache

@lru_cache(maxsize=1)
def memory_gib():
    try:
        if platform.system() == 'Darwin':
            return int(subprocess.check_output(['sysctl','-n','hw.memsize'], timeout=2))/2**30
        if platform.system() == 'Windows':
            import ctypes
            class Status(ctypes.Structure):
                _fields_ = [('length',ctypes.c_ulong),('load',ctypes.c_ulong)] + [(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
            s=Status(); s.length=ctypes.sizeof(s)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)): return s.total/2**30
        return os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')/2**30
    except Exception:
        return 8.0

def profile(ram, mode='auto'):
    if mode in ('fast','balanced','quality'):
        return {'fast':(16,640,640,8),'balanced':(32,960,960,16),'quality':(48,0,960,16)}[mode]
    if ram <= 8: return (12,640,640,6)
    if ram <= 16: return (24,960,768,12)
    if ram <= 32: return (32,960,960,16)
    return (48,0,960,24)

@lru_cache(maxsize=1)
def settings():
    return profile(memory_gib(),os.environ.get('ARAVOLA_SAM_MODE','auto').lower())
