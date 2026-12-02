"""Run a list of shell commands on several GPUs at once, one job per GPU at a time.

    python scripts/run_queue.py --gpus 0 1 --log runs_full/logs jobs.txt

Kaggle's "GPU T4 x2" gives two GPUs but every training script here uses one, so this halves the
wall time. Each job gets CUDA_VISIBLE_DEVICES set; its output goes to <log>/<n>.log and is echoed
with a [gpuK] prefix. Jobs are independent and resumable (floodseg.train resumes from last.pt).
"""
import argparse
import os
import queue
import subprocess
import threading
import time
from pathlib import Path


def worker(gpu, jobs, logdir, status):
    while True:
        try:
            n, cmd = jobs.get_nowait()
        except queue.Empty:
            return
        t0 = time.time()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        print(f"[gpu{gpu}] start job {n}: {cmd}", flush=True)
        with open(Path(logdir) / f"{n:02d}.log", "a") as log:
            p = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                log.write(line); log.flush()
                if line.strip() and "Warning" not in line:
                    print(f"[gpu{gpu}] job {n}: {line.rstrip()}", flush=True)
            rc = p.wait()
        status[n] = rc
        print(f"[gpu{gpu}] job {n} finished rc={rc} in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", help="text file, one shell command per line")
    ap.add_argument("--gpus", nargs="*", default=["0", "1"])
    ap.add_argument("--log", default="runs_full/logs")
    a = ap.parse_args()
    Path(a.log).mkdir(parents=True, exist_ok=True)
    lines = [l.strip() for l in Path(a.jobs).read_text().splitlines() if l.strip() and not l.startswith("#")]
    q = queue.Queue()
    for n, c in enumerate(lines):
        q.put((n, c))
    status = {}
    ts = [threading.Thread(target=worker, args=(g, q, a.log, status)) for g in a.gpus]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    bad = {n: rc for n, rc in status.items() if rc}
    print("all jobs finished" + (f"; FAILED: {bad}" if bad else " OK"), flush=True)


if __name__ == "__main__":
    main()
