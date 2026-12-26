"""Compiles a small C file the first time it is needed and loads it."""

import ctypes
import os
import subprocess
from pathlib import Path

DOUBLE = ctypes.c_double
INT = ctypes.c_int
DOUBLES = ctypes.POINTER(ctypes.c_double)
INTS = ctypes.POINTER(ctypes.c_int)


def load_c(source, *also_used, flags=()):
    """Compile `source` if it, or a file it includes, is newer than the library. Needs gcc."""
    source = Path(source)
    library = source.with_suffix(".so")
    newest = max(path.stat().st_mtime for path in (source, *map(Path, also_used)))
    if not library.exists() or library.stat().st_mtime < newest:
        temporary = library.with_suffix(f".{os.getpid()}.so")
        command = ["gcc", "-O3", "-march=native", *flags, "-shared", "-fPIC", "-o", temporary, source, "-lm"]
        subprocess.check_call([str(part) for part in command])
        os.replace(temporary, library)
    return ctypes.CDLL(str(library))
