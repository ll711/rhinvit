"""Container-side job runner for RhinoViT development.

Polls jobs/queue/*.sh inside the project directory and executes each with bash
inside the Docker container (cwd=/workspace). Output -> jobs/logs/<name>.log,
exit status -> jobs/done/<name>.status. Stop it with the PyCharm Stop button.
Only shell files placed in jobs/queue/ of this repository are executed.
"""
import os, subprocess, time, pathlib, datetime, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
Q, RUN, DONE, LOGS = (ROOT / "jobs" / d for d in ("queue", "running", "done", "logs"))
for d in (Q, RUN, DONE, LOGS):
    d.mkdir(parents=True, exist_ok=True)

def main():
    hb = ROOT / "jobs" / "heartbeat.txt"
    print(f"[job_runner] watching {Q}", flush=True)
    while True:
        hb.write_text(datetime.datetime.now().isoformat())
        jobs = sorted(Q.glob("*.sh"))
        if not jobs:
            time.sleep(2)
            continue
        job = jobs[0]
        name = job.stem
        target = RUN / job.name
        try:
            job.replace(target)
        except OSError:
            time.sleep(1)
            continue
        log = LOGS / f"{name}.log"
        print(f"[job_runner] start {name}", flush=True)
        t0 = time.time()
        with open(log, "w", buffering=1) as f:
            f.write(f"# job {name} started {datetime.datetime.now().isoformat()}\n")
            p = subprocess.Popen(["bash", str(target)], cwd=str(ROOT), stdout=f,
                                 stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
            while p.poll() is None:
                hb.write_text(datetime.datetime.now().isoformat() + f" running {name}")
                time.sleep(5)
            f.write(f"\n# exit {p.returncode} after {time.time()-t0:.1f}s\n")
        (DONE / f"{name}.status").write_text(f"{p.returncode} {time.time()-t0:.1f}\n")
        target.replace(DONE / job.name)
        print(f"[job_runner] done {name} rc={p.returncode}", flush=True)

if __name__ == "__main__":
    sys.exit(main())
