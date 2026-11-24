"""Native file drag-and-drop for the Tk desktop editor.

Windows delivers dropped files through the ``WM_DROPFILES`` window message.
Handling it from Tk requires a tiny ctypes subclass of the window procedure;
no third-party package is needed.  When ``tkinterdnd2`` is already wrapped
around the Tk root, that is used as a fallback.
"""
from __future__ import annotations

import os

WM_DROPFILES = 0x0233
GWLP_WNDPROC = -4
_DND_FILES = "DND_Files"


class WindowsFileDrop:
    """Install a ``WM_DROPFILES`` handler on a Tk root window."""

    def __init__(self, root, callback):
        import ctypes
        from ctypes import wintypes

        self._ctypes = ctypes
        self._wintypes = wintypes
        self.root = root
        self.callback = callback
        self._hooks = []
        self._proc = None

        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._shell32 = ctypes.WinDLL("shell32", use_last_error=True)

        self._user32.GetParent.argtypes = [wintypes.HWND]
        self._user32.GetParent.restype = wintypes.HWND
        self._user32.SetWindowLongPtrW.argtypes = [
            wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        self._user32.SetWindowLongPtrW.restype = ctypes.c_void_p
        self._user32.CallWindowProcW.argtypes = [
            ctypes.c_void_p, wintypes.HWND, wintypes.UINT,
            wintypes.WPARAM, wintypes.LPARAM]
        self._user32.CallWindowProcW.restype = ctypes.c_ssize_t
        self._shell32.DragAcceptFiles.argtypes = [wintypes.HWND, wintypes.BOOL]
        self._shell32.DragAcceptFiles.restype = None
        self._shell32.DragQueryFileW.argtypes = [
            wintypes.HANDLE, wintypes.UINT, wintypes.LPWSTR, wintypes.UINT]
        self._shell32.DragQueryFileW.restype = wintypes.UINT
        self._shell32.DragFinish.argtypes = [wintypes.HANDLE]
        self._shell32.DragFinish.restype = None

        self._wndproc_type = ctypes.WINFUNCTYPE(
            ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT,
            wintypes.WPARAM, wintypes.LPARAM)
        self._proc = self._wndproc_type(self._handle_message)

        # Tk's top level is a wrapper around the client window returned by
        # winfo_id(); accepting drops on both guarantees the message reaches
        # us no matter which HWND Windows picks for the cursor position.
        root.update_idletasks()
        base = int(root.winfo_id())
        candidates = [base]
        try:
            parent = int(self._user32.GetParent(wintypes.HWND(base)) or 0)
        except Exception:
            parent = 0
        if parent:
            candidates.append(parent)

        for hwnd_value in dict.fromkeys(candidates):
            hwnd = wintypes.HWND(hwnd_value)
            try:
                old_proc = self._user32.SetWindowLongPtrW(
                    hwnd, GWLP_WNDPROC,
                    ctypes.cast(self._proc, ctypes.c_void_p))
            except Exception:
                old_proc = None
            if not old_proc:
                continue
            self._hooks.append((hwnd_value, ctypes.c_void_p(old_proc)))
            try:
                self._shell32.DragAcceptFiles(hwnd, True)
            except Exception:
                pass

        if not self._hooks:
            raise RuntimeError("could not install the Tk window procedure hook")

    def _old_proc_for(self, hwnd):
        value = int(getattr(hwnd, "value", hwnd) or 0)
        for hooked, old_proc in self._hooks:
            if int(hooked) == value:
                return old_proc
        return None

    def _read_paths(self, hdrop_value):
        wintypes = self._wintypes
        ctypes = self._ctypes
        hdrop = wintypes.HANDLE(hdrop_value)
        count = int(self._shell32.DragQueryFileW(hdrop, 0xFFFFFFFF, None, 0))
        paths = []
        for index in range(count):
            length = int(self._shell32.DragQueryFileW(hdrop, index, None, 0))
            buffer = ctypes.create_unicode_buffer(length + 1)
            self._shell32.DragQueryFileW(hdrop, index, buffer, length + 1)
            if buffer.value:
                paths.append(buffer.value)
        self._shell32.DragFinish(hdrop)
        return paths

    def _handle_message(self, hwnd, msg, wparam, lparam):
        if msg == WM_DROPFILES:
            try:
                paths = self._read_paths(wparam)
            except Exception:
                paths = []
            if paths:
                try:
                    # The callback only enqueues work for the Tk thread; never
                    # re-enter Tk from inside a Windows window-procedure call.
                    self.callback(paths)
                except Exception:
                    pass
            return 0
        old_proc = self._old_proc_for(hwnd)
        if old_proc is not None:
            return self._user32.CallWindowProcW(
                old_proc, hwnd, msg, wparam, lparam)
        return 0


def _install_tkdnd_fallback(root, callback):
    """Use ``tkinterdnd2`` when the app root already supports it."""
    register = getattr(root, "drop_target_register", None)
    dnd_bind = getattr(root, "dnd_bind", None)
    if register is None or dnd_bind is None:
        return None
    try:
        from tkinterdnd2 import DND_FILES  # type: ignore

        register(DND_FILES)
        dnd_bind("<<Drop>>", lambda event: callback(root.tk.splitlist(event.data)))
        return root
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"[DND] tkinterdnd2 fallback unavailable: {exc}")
        return None


def install_file_drop(root, callback):
    """Make *root* accept files dragged from Explorer/another application.

    Returns the installed handler (or ``None`` when no backend is available).
    The callback receives a list of absolute file paths on the Tk thread.
    """
    if os.name == "nt":
        try:
            return WindowsFileDrop(root, callback)
        except Exception as exc:  # pragma: no cover - platform specific
            print(f"[DND] Native Windows drop unavailable: {exc}")
    return _install_tkdnd_fallback(root, callback)
