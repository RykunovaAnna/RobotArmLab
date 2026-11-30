"""Stage 06 / scene 01: visit three Cartesian targets with KUKA iiwa.

Run: python stage_06_scenes/scene_01_multi_target/main.py
Requires: pybullet, pybullet_data, numpy, matplotlib.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p
import pybullet_data

OUT = Path(__file__).resolve().parent / "results"
DT = 1.0 / 240.0
STEPS_PER_GOAL = 600
TOLERANCE_M = 0.025
# Three reachable targets are constructed from known valid joint configurations.
REFERENCE_JOINTS = [
    [0.20, 0.48, 0.12, -0.85, 0.03, 0.40, 0.0],
    [-0.25, 0.55, -0.12, -0.90, -0.02, 0.42, 0.0],
    [0.38, 0.36, 0.18, -0.72, 0.06, 0.52, 0.0],
]


def ee_position(robot: int, link: int) -> np.ndarray:
    return np.asarray(p.getLinkState(robot, link, computeForwardKinematics=True)[4], dtype=float)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cid = p.connect(p.DIRECT)
    if cid < 0:
        raise RuntimeError("Could not connect to PyBullet")
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(DT)
        p.loadURDF("plane.urdf")
        robot = p.loadURDF("kuka_iiwa/model.urdf", useFixedBase=True)
        joints = [i for i in range(p.getNumJoints(robot)) if p.getJointInfo(robot, i)[2] != p.JOINT_FIXED]
        if len(joints) != 7:
            raise RuntimeError(f"Expected 7 movable joints; found {len(joints)}")
        ee_link = joints[-1]
        limits = [(float(p.getJointInfo(robot, j)[8]), float(p.getJointInfo(robot, j)[9])) for j in joints]
        home = [0.0] * len(joints)
        for j, angle in zip(joints, home):
            p.resetJointState(robot, j, angle)

        # Construct Cartesian goals using FK of known valid configurations.
        targets = []
        for ref in REFERENCE_JOINTS:
            for j, angle in zip(joints, ref):
                p.resetJointState(robot, j, angle)
            targets.append(ee_position(robot, ee_link))
        for j, angle in zip(joints, home):
            p.resetJointState(robot, j, angle)

        trace = []
        summaries = []
        for goal_idx, xyz in enumerate(targets, start=1):
            current = [p.getJointState(robot, j)[0] for j in joints]
            # Position-only IK; orientation is not constrained in this scene.
            solution = p.calculateInverseKinematics(
                robot, ee_link, xyz.tolist(),
                lowerLimits=[a for a, _ in limits],
                upperLimits=[b for _, b in limits],
                jointRanges=[b - a for a, b in limits],
                restPoses=current,
                maxNumIterations=300,
                residualThreshold=1e-6,
            )
            q_goal = [float(x) for x in solution[:len(joints)]]
            if len(q_goal) != len(joints):
                raise RuntimeError("IK returned unexpected number of joints")
            if any(not (lo - 1e-6 <= q <= hi + 1e-6) for q, (lo, hi) in zip(q_goal, limits)):
                raise RuntimeError(f"IK goal {goal_idx} violates joint limits")

            for local_step in range(STEPS_PER_GOAL):
                p.setJointMotorControlArray(
                    robot, joints, p.POSITION_CONTROL,
                    targetPositions=q_goal,
                    forces=[200.0] * len(joints),
                )
                p.stepSimulation()
                xyz_actual = ee_position(robot, ee_link)
                q_actual = [p.getJointState(robot, j)[0] for j in joints]
                error = float(np.linalg.norm(xyz_actual - xyz))
                trace.append({
                    "goal": goal_idx,
                    "time_s": ((goal_idx - 1) * STEPS_PER_GOAL + local_step + 1) * DT,
                    "ee_x_m": xyz_actual[0], "ee_y_m": xyz_actual[1], "ee_z_m": xyz_actual[2],
                    "target_x_m": xyz[0], "target_y_m": xyz[1], "target_z_m": xyz[2],
                    "position_error_m": error,
                    **{f"joint_{i + 1}_rad": q for i, q in enumerate(q_actual)},
                })
            final_error = trace[-1]["position_error_m"]
            within_limits = all(
                lo - 1e-4 <= p.getJointState(robot, j)[0] <= hi + 1e-4
                for j, (lo, hi) in zip(joints, limits)
            )
            summaries.append({
                "goal": goal_idx,
                "target_xyz_m": xyz.tolist(),
                "final_xyz_m": ee_position(robot, ee_link).tolist(),
                "final_position_error_m": final_error,
                "success": bool(final_error <= TOLERANCE_M and within_limits),
                "final_joint_limits_ok": bool(within_limits),
            })

        fields = list(trace[0])
        with (OUT / "multi_target_trace.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(trace)

        fig = plt.figure(figsize=(12, 5))
        ax = fig.add_subplot(121, projection="3d")
        pts = np.asarray([[r["ee_x_m"], r["ee_y_m"], r["ee_z_m"]] for r in trace])
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], label="Actual path", linewidth=1.5)
        for idx, goal in enumerate(targets, start=1):
            ax.scatter(*goal, s=55, label=f"Goal {idx}")
        ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title="End-effector path")
        ax.legend(fontsize=8)
        ax2 = fig.add_subplot(122)
        times = [r["time_s"] for r in trace]
        errors = [r["position_error_m"] * 1000 for r in trace]
        ax2.plot(times, errors)
        ax2.axhline(TOLERANCE_M * 1000, linestyle="--", color="gray", label="Tolerance")
        for i in range(1, len(targets)):
            ax2.axvline(i * STEPS_PER_GOAL * DT, linestyle=":", color="gray")
        ax2.set(xlabel="Time (s)", ylabel="Position error (mm)", title="Error to current goal")
        ax2.grid(True)
        ax2.legend()
        fig.tight_layout()
        fig.savefig(OUT / "multi_target_plots.png", dpi=170)
        plt.close(fig)

        summary = {
            "scene": "01_multi_target", "robot": "KUKA iiwa 7-DOF",
            "simulator": "PyBullet DIRECT", "goals": summaries,
            "all_goals_reached": all(s["success"] for s in summaries),
            "tolerance_m": TOLERANCE_M,
            "steps_per_goal": STEPS_PER_GOAL,
            "time_step_s": DT,
            "note": "Targets are derived from FK of predefined valid configurations; position-only IK controls the robot.",
        }
        (OUT / "multi_target_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print("Saved:", OUT)
    finally:
        p.disconnect(cid)


if __name__ == "__main__":
    main()
