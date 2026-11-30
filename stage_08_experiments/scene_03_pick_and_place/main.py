"""Stage 8 / series 3: 10 reproducible pick-and-place trials."""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
SEEDS = list(range(42, 52))
rows = []
for index, seed in enumerate(SEEDS, 1):
    run_dir = OUT / f"run_{index:02d}_seed_{seed}"
    run_dir.mkdir(exist_ok=True)
    cmd = [sys.executable, str(ROOT / "worker.py"), "--seed", str(seed), "--output", str(run_dir)]
    started = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        elapsed = time.perf_counter() - started
        (run_dir / "stdout.txt").write_text(proc.stdout, encoding="utf-8")
        (run_dir / "stderr.txt").write_text(proc.stderr, encoding="utf-8")
        summary_file = run_dir / "summary.json"
        data = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {}
        success = bool(data.get("success", False)) and proc.returncode == 0
        status = "success" if success else ("criteria_failed" if proc.returncode == 0 else "execution_error")
        error = data.get("object_position_error_m")
        drift = data.get("object_drift_during_retreat_m")
        speed = data.get("final_object_speed_m_s")
        phases_ok = sum(bool(x.get("within_tolerance")) for x in data.get("phases", []))
        row = {"configuration": index, "seed": seed, "status": status, "success": success,
               "object_error_m": error, "drift_m": drift, "final_speed_m_s": speed,
               "phases_ok": phases_ok, "wall_time_s": elapsed, "return_code": proc.returncode}
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - started
        (run_dir / "timeout.txt").write_text(f"Timed out after {elapsed:.2f}s\n", encoding="utf-8")
        row = {"configuration": index, "seed": seed, "status": "timeout", "success": False,
               "object_error_m": None, "drift_m": None, "final_speed_m_s": None,
               "phases_ok": 0, "wall_time_s": elapsed, "return_code": None}
    rows.append(row)
    err_label = f"{row['object_error_m']*1000:.2f} mm" if row['object_error_m'] is not None else "n/a"
    print(f"Config {index:02d}/10: success={row['success']}, error={err_label}, "
          f"phases={row['phases_ok']}/6, wall={row['wall_time_s']:.2f} s", flush=True)

with (OUT / "configurations.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

valid_errors = [r["object_error_m"] for r in rows if r["object_error_m"] is not None]
summary = {"stage": 8, "series": "scene_03_pick_and_place", "configurations": len(rows),
           "seeds": SEEDS, "success_count": sum(r["success"] for r in rows),
           "success_rate": sum(r["success"] for r in rows)/len(rows),
           "mean_object_error_m": sum(valid_errors)/len(valid_errors) if valid_errors else None,
           "mean_wall_time_s": sum(r["wall_time_s"] for r in rows)/len(rows),
           "mean_successful_object_error_m": (sum(r["object_error_m"] for r in rows if r["success"])/sum(r["success"] for r in rows)) if any(r["success"] for r in rows) else None,
           "note": "Ten seeded pick/place joint-pose variations. Virtual fixed constraint, not physical grasp; robot-object and robot-support collisions disabled. Wall time includes subprocess startup, simulation and plotting. Failures are preserved per run."}
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
xs = [r["configuration"] for r in rows]
ys = [r["object_error_m"]*1000 if r["object_error_m"] is not None else float("nan") for r in rows]
axes[0].bar(xs, ys, color=["tab:blue" if r["success"] else "tab:red" for r in rows])
axes[0].axhline(45, linestyle="--", color="gray", label="Position tolerance: 45 mm")
axes[0].set_ylabel("Final object error (mm)")
axes[0].legend()
axes[0].grid(alpha=0.25)
axes[1].bar(xs, [r["wall_time_s"] for r in rows])
axes[1].set_ylabel("Wall time (s)")
axes[1].set_xlabel("Configuration")
axes[1].set_xticks(xs)
axes[1].grid(alpha=0.25)
fig.suptitle("Stage 8: Pick and place — 10 configurations")
fig.tight_layout()
fig.savefig(OUT / "experiment_results.png", dpi=160)
plt.close(fig)
print(json.dumps(summary, ensure_ascii=False, indent=2))
print("Saved:", OUT)
