"""Shared by all studies. Problems run side by side, so each process uses one thread."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
