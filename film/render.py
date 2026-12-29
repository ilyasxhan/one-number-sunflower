"""Render the film: python -m film.render OUT_DIR   (add --res 0.5 --ss 1 --fps 30 --detail 0.6 for a draft)
Finished frames are kept, so a stopped render carries on where it left off."""
import argparse
import ctypes
import os
import sys
import time
from multiprocessing import Pool, TimeoutError
from pathlib import Path

STALL = 240                                  # seconds without a new frame before giving up


def one(job):
    from film.frame import frame
    path, t, res, ss, detail = job
    tmp = path.with_suffix(".part")
    frame(t, res, ss, detail).save(tmp, "PNG", compress_level=1)
    os.replace(tmp, path)
    return path.name


if __name__ == "__main__":
    from film.timeline import END
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--res", type=float, default=1)
    ap.add_argument("--ss", type=int, default=2)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--detail", type=float, default=1)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_NUM_THREADS", "2")
    if os.name == "nt":                      # keep the computer awake while this runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    jobs = [(a.out / f"{i:05d}.png", i / a.fps, a.res, a.ss, a.detail) for i in range(round(END * a.fps))]
    jobs = [j for j in jobs if not j[0].exists()]
    start = time.time()
    with Pool(a.workers) as pool:
        done = pool.imap_unordered(one, jobs)
        for n in range(1, len(jobs) + 1):
            try:
                done.next(timeout=STALL)
            except TimeoutError:
                sys.exit(f"Stalled: no new frame for {STALL} s. Run the same command to carry on.")
            if n % 60 == 0 or n == len(jobs):
                rate = n / (time.time() - start)
                print(f"{n}/{len(jobs)} {rate:.2f} frames/s, {(len(jobs) - n) / rate / 60:.1f} min left", flush=True)
