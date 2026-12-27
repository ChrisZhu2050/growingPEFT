"""Protect the SQLCipher passphrase with the current Windows user's DPAPI."""

import ctypes
import os
import sys
from pathlib import Path
from ctypes import wintypes


KEY_FILE = Path(__file__).resolve().parent.parent / "data" / ".database-key"
ENVIRONMENT_VARIABLE = "GROWINGPEFT_DB_PASSWORD"


class DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _protect(data, decrypt=False):
    if sys.platform != "win32":
        raise RuntimeError("Stored database keys require Windows DPAPI; use the environment variable instead.")
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    operation = crypt32.CryptUnprotectData if decrypt else crypt32.CryptProtectData
    operation.argtypes = [
        ctypes.POINTER(DataBlob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(DataBlob),
    ]
    operation.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    buffer = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source = DataBlob(len(data), buffer)
    result = DataBlob()
    if not operation(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(result.pbData, result.cbData)
    finally:
        kernel32.LocalFree(result.pbData)


def get_password():
    password = os.environ.get(ENVIRONMENT_VARIABLE)
    if password is None:
        if not KEY_FILE.is_file():
            raise RuntimeError(f"Set {ENVIRONMENT_VARIABLE} or provision a Windows-protected database key.")
        password = _protect(KEY_FILE.read_bytes(), decrypt=True).decode("utf-8")
    if not password or "\0" in password:
        raise ValueError("Database password must be nonempty and cannot contain NUL.")
    return password


def remember_password():
    password = os.environ.get(ENVIRONMENT_VARIABLE)
    if not password or "\0" in password:
        raise ValueError(f"{ENVIRONMENT_VARIABLE} must contain a nonempty password.")
    protected = _protect(password.encode("utf-8"))
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with KEY_FILE.open("xb") as file:
        file.write(protected)


if __name__ == "__main__":
    if sys.argv[1:] != ["remember"]:
        raise SystemExit("Usage: python -m services.database_key remember")
    remember_password()
    print("Database password protected for the current Windows user.")
