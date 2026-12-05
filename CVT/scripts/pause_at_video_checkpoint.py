"""Complete a requested pause at a committed sustained-video result."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import os
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
STAGE = BENCH / "stages"
REQUEST = BENCH / "PAUSE_REQUEST.json"


def args(pid):
    path = Path("/proc") / str(pid) / "cmdline"
    try:
        return path.read_bytes().rstrip(b"\0").split(b"\0")
    except FileNotFoundError:
        return []


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def wait_stopped(pid, command):
    deadline = time.monotonic() + 8
    while args(pid) == command and time.monotonic() < deadline:
        time.sleep(0.1)
    if args(pid) == command:
        raise RuntimeError(f"Process {pid} is still active after a pause request")


def main():
    request = json.loads(REQUEST.read_text(encoding="utf-8-sig"))
    worker, coordinator = int(request["active_worker_pid"]), int(request["parked_coordinator_pid"])
    worker_cmd = [b"python", b"CVT/scripts/video.py", b"--phase", b"clips"]
    owner_cmd = [b"sh", b"CVT/scripts/run_benchmarks.sh"]
    receipt = ROOT / request["required_receipt"]
    while REQUEST.exists() and not receipt.exists():
        if args(worker) != worker_cmd:
            raise RuntimeError("The active video worker exited before the requested checkpoint")
        time.sleep(0.2)
    if not REQUEST.exists():
        print("Pause request released", flush=True)
        return
    summary = json.loads(receipt.read_text(encoding="utf-8"))
    if summary["protocol"] != "sustained" or summary["elapsed_s"] < 600:
        raise RuntimeError("The saved video run did not complete its sustained interval")

    # The metrics JSON is written atomically after all per-frame rows have closed.
    # The live worker predates the cooperative pause guard, so stop this exact worker.
    if args(worker) == worker_cmd:
        os.kill(worker, signal.SIGTERM)
    if args(coordinator) == owner_cmd:
        os.kill(coordinator, signal.SIGTERM)
        os.kill(coordinator, signal.SIGCONT)
    wait_stopped(worker, worker_cmd)
    wait_stopped(coordinator, owner_cmd)

    raw = receipt.with_suffix(".csv")
    with raw.open(newline="", encoding="utf-8") as stream:
        rows = sum(1 for _ in csv.DictReader(stream))
    if rows != summary["frames"]:
        raise RuntimeError("The sustained trace count differs from its completion receipt")
    (STAGE / "video_sequences.exit").write_text("75\n", encoding="utf-8")
    (BENCH / "TELEMETRY_DONE").write_text("paused at committed video checkpoint\n", encoding="utf-8")
    subprocess.run([sys.executable, "CVT/scripts/video.py", "--phase", "summarize"], check=True)
    completed = sorted(p.name for p in (BENCH / "video").glob("sequence_*.json") if not p.name.endswith("_examples.json"))
    marks = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "experiments").glob("*/TRAIN_DONE.json"))
    atomic_json(BENCH / "PAUSED.json", {"status": "paused", "paused_utc": datetime.now(timezone.utc).isoformat(),
                "reason": request["reason"], "completed_training": marks,
                "committed_sustained_result": receipt.relative_to(ROOT).as_posix(), "sustained_sha256": sha(receipt),
                "raw_trace_sha256": sha(raw), "seconds": summary["elapsed_s"], "frames": rows,
                "fps": summary["average_fps"], "one_percent_low_fps": summary["low_1pct_fps"],
                "frames_with_pose": summary["frames_with_pose_output"], "completed_sequence_cases": completed,
                "next_stage": "video_sequences", "resume_skips_completed_sustained_runs": True})
    print(f"Paused after {rows} frames and {summary['elapsed_s']:.2f}s. Resume starts at video_sequences.", flush=True)


if __name__ == "__main__":
    main()
