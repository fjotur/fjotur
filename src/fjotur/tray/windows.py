"""The icon in the Windows notification area, through the system's own calls (user32, shell32), with no package.

A hidden window receives the icon's clicks and a timer; the menu is a popup menu. The mark is white on a dark
taskbar and black on a light one; fading is its opacity. When Explorer restarts, the icon is added again.
"""

from __future__ import annotations

import ctypes
import winreg
from ctypes import wintypes

from . import mark
from .menu import Menu

user32 = ctypes.WinDLL("user32", use_last_error=True)
shell32 = ctypes.WinDLL("shell32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

WM_DESTROY, WM_TIMER, WM_COMMAND, WM_APP = 0x0002, 0x0113, 0x0111, 0x8000
WM_LBUTTONUP, WM_RBUTTONUP = 0x0202, 0x0205
NIM_ADD, NIM_MODIFY, NIM_DELETE = 0, 1, 2
NIF_MESSAGE, NIF_ICON, NIF_TIP = 1, 2, 4
MF_STRING, MF_GRAYED, MF_SEPARATOR = 0x0, 0x1, 0x800
TPM_RIGHTBUTTON, TPM_RETURNCMD, TPM_NONOTIFY = 0x2, 0x100, 0x80
SM_CXSMICON = 49
CF_UNICODETEXT, GMEM_MOVEABLE = 13, 0x0002
HWND_MESSAGE = wintypes.HWND(-3)
CLICKED = WM_APP + 1
TIMER_ID, EVERY_MS = 1, 3000


class WNDCLASSW(ctypes.Structure):
    _fields_ = [("style", wintypes.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH), ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR)]


class NOTIFYICONDATAW(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("hWnd", wintypes.HWND), ("uID", wintypes.UINT), ("uFlags", wintypes.UINT),
                ("uCallbackMessage", wintypes.UINT), ("hIcon", wintypes.HICON), ("szTip", wintypes.WCHAR * 128),
                ("dwState", wintypes.DWORD), ("dwStateMask", wintypes.DWORD), ("szInfo", wintypes.WCHAR * 256),
                ("uVersion", wintypes.UINT), ("szInfoTitle", wintypes.WCHAR * 64), ("dwInfoFlags", wintypes.DWORD),
                ("guidItem", ctypes.c_byte * 16), ("hBalloonIcon", wintypes.HICON)]


user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.DefWindowProcW.restype = LRESULT
user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
user32.RegisterClassW.restype = wintypes.ATOM
user32.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.HMENU,
                                   wintypes.HINSTANCE, wintypes.LPVOID]
user32.CreateWindowExW.restype = wintypes.HWND
user32.RegisterWindowMessageW.argtypes = [wintypes.LPCWSTR]
user32.RegisterWindowMessageW.restype = wintypes.UINT
user32.CreateIconFromResourceEx.argtypes = [ctypes.c_char_p, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD,
                                            ctypes.c_int, ctypes.c_int, wintypes.UINT]
user32.CreateIconFromResourceEx.restype = wintypes.HICON
user32.DestroyIcon.argtypes = [wintypes.HICON]
user32.CreatePopupMenu.restype = wintypes.HMENU
user32.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
user32.TrackPopupMenu.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                  wintypes.HWND, wintypes.LPVOID]
user32.TrackPopupMenu.restype = ctypes.c_int
user32.DestroyMenu.argtypes = [wintypes.HMENU]
user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.SetTimer.argtypes = [wintypes.HWND, ctypes.c_size_t, wintypes.UINT, wintypes.LPVOID]
user32.SetTimer.restype = ctypes.c_size_t
user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
user32.DestroyWindow.argtypes = [wintypes.HWND]
user32.OpenClipboard.argtypes = [wintypes.HWND]
user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
user32.SetClipboardData.restype = wintypes.HANDLE
kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE
kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
kernel32.GlobalLock.restype = wintypes.LPVOID
kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
shell32.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.POINTER(NOTIFYICONDATAW)]
shell32.Shell_NotifyIconW.restype = wintypes.BOOL


def light_taskbar() -> bool:
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as key:
            return winreg.QueryValueEx(key, "SystemUsesLightTheme")[0] == 1
    except OSError:
        return False  # the taskbar is dark unless the owner chose light


def _icon(size: int, light: bool, faded: bool):
    data = mark.png(size, (0, 0, 0) if light else (255, 255, 255), mark.FADED_OPACITY if faded else 1.0)
    icon = user32.CreateIconFromResourceEx(data, len(data), True, 0x00030000, size, size, 0)
    if not icon:
        raise ctypes.WinError(ctypes.get_last_error())
    return icon


class NotificationArea:
    def __init__(self):
        self.menu: Menu | None = None
        self._icons: dict = {}
        self._commands: dict[int, str] = {}

    def run(self, menu: Menu) -> None:
        self.menu = menu
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  # sharp at the screen's own scale
        except (AttributeError, OSError):
            pass
        self._size = user32.GetSystemMetrics(SM_CXSMICON)
        self._proc = WNDPROC(self._message)  # kept: the window calls it as long as it lives
        instance = kernel32.GetModuleHandleW(None)
        kind = WNDCLASSW(lpfnWndProc=self._proc, hInstance=instance, lpszClassName="FjoturIcon")
        if not user32.RegisterClassW(ctypes.byref(kind)):
            raise ctypes.WinError(ctypes.get_last_error())
        # Known before the window is made: making it already calls _message (its first messages come before
        # CreateWindowExW returns), and one that fails there makes the window refuse to be made.
        self._explorer_came = user32.RegisterWindowMessageW("TaskbarCreated")
        self._window = user32.CreateWindowExW(0, "FjoturIcon", "Fjotur", 0, 0, 0, 0, 0, HWND_MESSAGE, None, instance, None)
        if not self._window:
            raise ctypes.WinError(ctypes.get_last_error())
        self._data = NOTIFYICONDATAW(cbSize=ctypes.sizeof(NOTIFYICONDATAW), hWnd=self._window, uID=1,
                                     uFlags=NIF_MESSAGE | NIF_ICON | NIF_TIP, uCallbackMessage=CLICKED)
        self._shown_icon = None
        self.refresh(adding=True)
        user32.SetTimer(self._window, TIMER_ID, EVERY_MS, None)
        message = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(message))
            user32.DispatchMessageW(ctypes.byref(message))
        shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(self._data))

    def refresh(self, adding: bool = False):
        shown = self.menu.shown()
        key = (light_taskbar(), shown.faded)
        if key not in self._icons:
            self._icons[key] = _icon(self._size, *key)
        self._data.hIcon = self._icons[key]
        self._data.szTip = f"Fjotur · {shown.line}"[:127]
        shell32.Shell_NotifyIconW(NIM_ADD if adding else NIM_MODIFY, ctypes.byref(self._data))
        return shown

    def _popup(self):
        shown = self.refresh()
        popup = user32.CreatePopupMenu()
        self._commands = {}
        for number, item in enumerate(shown.items, start=1):
            if not item.label:
                user32.AppendMenuW(popup, MF_SEPARATOR, 0, None)
                continue
            self._commands[number] = item.key
            user32.AppendMenuW(popup, MF_STRING | (0 if item.key else MF_GRAYED), number, item.label)
        at = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(at))
        user32.SetForegroundWindow(self._window)  # so the menu closes when the owner clicks elsewhere
        chosen = user32.TrackPopupMenu(popup, TPM_RIGHTBUTTON | TPM_RETURNCMD | TPM_NONOTIFY, at.x, at.y, 0, self._window, None)
        user32.DestroyMenu(popup)
        if self._commands.get(chosen):
            self.menu.choose(self._commands[chosen])
            self.refresh()

    def _message(self, window, message, wparam, lparam):
        if message == CLICKED and (lparam & 0xFFFF) in (WM_LBUTTONUP, WM_RBUTTONUP):
            self._popup()
            return 0
        if message == WM_TIMER:
            self.refresh()
            return 0
        if message == self._explorer_came:  # Explorer restarted: its notification area forgot the icon
            self.refresh(adding=True)
            return 0
        if message == WM_DESTROY:
            user32.PostQuitMessage(0)
            return 0
        return user32.DefWindowProcW(window, message, wparam, lparam)

    def copy(self, text: str) -> None:
        data = (text + "\0").encode("utf-16-le")
        if not user32.OpenClipboard(self._window):
            return
        try:
            user32.EmptyClipboard()
            handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
            ctypes.memmove(kernel32.GlobalLock(handle), data, len(data))
            kernel32.GlobalUnlock(handle)
            user32.SetClipboardData(CF_UNICODETEXT, handle)  # the clipboard owns it from here
        finally:
            user32.CloseClipboard()

    def quit(self) -> None:
        user32.DestroyWindow(self._window)


def preferred_languages() -> list[str]:
    from ..languages import windows

    return windows()
