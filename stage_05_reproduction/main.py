"""Stage 05: run the UNMODIFIED official ManipulaPy kinematics demo and save metrics.

Run from RobotArmLab using its venv. The author's source repository stays untouched.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(r"D:\ManipulaPy-source\Examples\basic_examples\kinematics_basic_demo.py"),
        help="Path to the author's ORIGINAL kinematics_basic_demo.py",
    )
    args = parser.parse_args()
    source = args.source.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Author example not found: {source}. Use --source PATH")
    RESULTS.mkdir(parents=True, exist_ok=True)

    # Import the author's original file; do not copy or edit it.
    spec = importlib.util.spec_from_file_location("manipulapy_author_kinematics_demo", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The official script defines OUTPUT_DIR for its own figure.
    module.OUTPUT_DIR = RESULTS

    demo = module.KinematicsBasicDemo()
    success = demo.run_demo()
    if not success:
        raise RuntimeError("Official example reported failure; results not accepted")

    fk = demo.fk_results
    ik = demo.ik_results
    jac = demo.jacobian_results
    good = [x for x in ik.values() if x["success"]]

    def number(x):
        x = float(x)
        return x if np.isfinite(x) else None

    summary = {
        "status": "success",
        "source_file": str(source),
        "source_kind": "unmodified_author_example_imported_and_executed",
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "joint_count": int(demo.n_joints),
        "fk_configurations": len(fk),
        "fk_average_time_ms": number(np.mean([v["computation_time"] for v in fk.values()]) * 1000),
        "ik_targets": len(ik),
        "ik_successes": len(good),
        "ik_success_rate": number(len(good) / len(ik)) if ik else None,
        "ik_average_time_ms_successful": number(np.mean([v["computation_time"] for v in good]) * 1000) if good else None,
        "ik_average_position_error_m_successful": number(np.mean([v["position_error"] for v in good])) if good else None,
        "ik_cases": {
            name: {
                "success": bool(v["success"]),
                "iterations": int(v["iterations"]),
                "time_ms": number(v["computation_time"] * 1000),
                "position_error_m": number(v["position_error"]) if v["success"] else None,
                "orientation_error_rad": number(v["orientation_error"]) if v["success"] else None,
            }
            for name, v in ik.items()
        },
        "jacobian_configurations": len(jac),
        "jacobian_near_singular": [name for name, v in jac.items() if v["is_near_singular"]],
        "workspace_points": int(len(demo.workspace_results["points"])) if hasattr(demo, "workspace_results") and "points" in demo.workspace_results else None,
        "figure": "kinematics_basic_demo.png",
    }
    output = RESULTS / "reproduction_summary.json"
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== STAGE 05 SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved: {output}")
    print(f"Figure: {RESULTS / 'kinematics_basic_demo.png'}")


if __name__ == "__main__":
    main()
