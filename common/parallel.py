"""Runs one function on many problems, several at a time."""

import os
from concurrent.futures import ProcessPoolExecutor

WORKERS = int(os.environ.get("WORKERS", 4))


def run_all(function, jobs, chunksize=1):
    """Results in the order of the jobs. Set WORKERS=1 to use one process."""
    if WORKERS == 1:
        return [function(job) for job in jobs]
    with ProcessPoolExecutor(WORKERS) as pool:
        return list(pool.map(function, jobs, chunksize=chunksize))
