"""Keep bootstrap checks in a file to avoid PowerShell 5 native quoting problems."""
import ensurepip
import platform
import ssl
import sys
import venv

if sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32:
    raise SystemExit('The managed dependency profile requires private CPython 3.12 x64')
print(f'Private Python {platform.python_version()} verified ({platform.machine()})', flush=True)
