"""Stage 04: KUKA iiwa joint limits, FK, IK, smooth motion and error plots.

Run from project root using the virtual-environment Python interpreter.
CPU-only PyBullet DIRECT simulation; output in stage_04_basic_motion/results.
"""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p
import pybullet_data

OUT = Path(__file__).resolve().parent / "results"
DT = 1.0 / 240.0
STEPS_PER_SEGMENT = 480
POSITION_TOLERANCE_M = 0.025


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cid = p.connect(p.DIRECT)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
        p.setGravity(0, 0, -9.81, physicsClientId=cid)
        p.setTimeStep(DT, physicsClientId=cid)
        p.loadURDF("plane.urdf", physicsClientId=cid)
        robot = p.loadURDF("kuka_iiwa/model.urdf", useFixedBase=True, physicsClientId=cid)
        joints = [i for i in range(p.getNumJoints(robot, physicsClientId=cid))
                  if p.getJointInfo(robot, i, physicsClientId=cid)[2] != p.JOINT_FIXED]
        if len(joints) != 7:
            raise RuntimeError(f"Expected 7 movable joints, got {len(joints)}")
        ee_link = joints[-1]
        lower, upper = [], []
        for j in joints:
            info = p.getJointInfo(robot, j, physicsClientId=cid)
            lo, hi = float(info[8]), float(info[9])
            if lo >= hi:
                raise RuntimeError(f"Joint {j} has undefined limits; cannot validate motion")
            lower.append(lo)
            upper.append(hi)
        lower, upper = np.array(lower), np.array(upper)

        def set_configuration(q):
            for j, angle in zip(joints, q):
                p.resetJointState(robot, j, float(angle), physicsClientId=cid)

        def fk(q):
            # PyBullet FK is calculated from a configuration set without advancing physics.
            set_configuration(q)
            return np.asarray(p.getLinkState(robot, ee_link, computeForwardKinematics=True,
                                             physicsClientId=cid)[4], dtype=float)

        def measured_xyz():
            return np.asarray(p.getLinkState(robot, ee_link, computeForwardKinematics=True,
                                             physicsClientId=cid)[4], dtype=float)

        # Reachable Cartesian goals are generated with FK of known valid configurations.
        # Only their positions (not orientations) are imposed in the IK task.
        q_home = np.array([0.0, 0.35, 0.0, -0.75, 0.0, 0.45, 0.0])
        q_goal_seeds = [
            np.array([0.35, 0.55, 0.0, -0.90, 0.0, 0.55, 0.0]),
            np.array([-0.30, 0.45, 0.10, -0.65, 0.0, 0.65, 0.0]),
        ]
        for q in [q_home, *q_goal_seeds]:
            if np.any(q < lower) or np.any(q > upper):
                raise RuntimeError("A demonstration configuration violates joint limits")
        targets_xyz = [fk(q) for q in q_goal_seeds]
        set_configuration(q_home)
        q_previous = q_home.copy()
        records = []
        ik_results = []

        for segment, target_xyz in enumerate(targets_xyz, start=1):
            # For this PyBullet API, the result is indexed by movable joint order.
            raw = p.calculateInverseKinematics(
                robot, ee_link, targetPosition=target_xyz.tolist(),
                lowerLimits=lower.tolist(), upperLimits=upper.tolist(),
                jointRanges=(upper - lower).tolist(), restPoses=q_previous.tolist(),
                maxNumIterations=300, residualThreshold=1e-5,
                physicsClientId=cid,
            )
            q_ik = np.asarray(raw[:len(joints)], dtype=float)
            if q_ik.shape != q_previous.shape or not np.all(np.isfinite(q_ik)):
                raise RuntimeError(f"IK returned invalid joint angles for goal {segment}")
            q_ik = np.clip(q_ik, lower, upper)
            ik_fk_error = float(np.linalg.norm(fk(q_ik) - target_xyz))
            ik_results.append({"goal": segment, "target_xyz_m": target_xyz.tolist(),
                               "ik_fk_position_error_m": ik_fk_error,
                               "ik_joint_angles_rad": q_ik.tolist()})
            if ik_fk_error > POSITION_TOLERANCE_M:
                raise RuntimeError(f"IK goal {segment} inaccurate: {ik_fk_error:.4f} m")
            # Reset to previous physical pose after offline FK/IK validation.
            set_configuration(q_previous)
            for step in range(STEPS_PER_SEGMENT):
                u = (step + 1) / STEPS_PER_SEGMENT
                smooth = 3 * u * u - 2 * u * u * u
                q_command = (1 - smooth) * q_previous + smooth * q_ik
                p.setJointMotorControlArray(
                    robot, joints, p.POSITION_CONTROL,
                    targetPositions=q_command.tolist(),
                    forces=[200.0] * len(joints), physicsClientId=cid,
                )
                p.stepSimulation(physicsClientId=cid)
                q_actual = np.array([p.getJointState(robot, j, physicsClientId=cid)[0]
                                     for j in joints])
                xyz = measured_xyz()
                records.append({
                    "time_s": ((segment - 1) * STEPS_PER_SEGMENT + step + 1) * DT,
                    "segment": segment, "target_x_m": target_xyz[0],
                    "target_y_m": target_xyz[1], "target_z_m": target_xyz[2],
                    "ee_x_m": xyz[0], "ee_y_m": xyz[1], "ee_z_m": xyz[2],
                    "position_error_m": float(np.linalg.norm(xyz - target_xyz)),
                    "joint_tracking_error_rad": float(np.linalg.norm(q_actual - q_command)),
                    "within_joint_limits": bool(np.all(q_actual >= lower - 1e-4)
                                                and np.all(q_actual <= upper + 1e-4)),
                })
            q_previous = q_ik.copy()

        with (OUT / "motion_trace.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

        fig = plt.figure(figsize=(11, 4.5))
        ax = fig.add_subplot(121, projection="3d")
        xyz = np.array([[r["ee_x_m"], r["ee_y_m"], r["ee_z_m"]] for r in records])
        ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], label="Measured EE path")
        for i, target in enumerate(targets_xyz, 1):
            ax.scatter(*target, s=45, label=f"Goal {i}")
        ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title="End-effector trajectory")
        ax.legend(fontsize=8)
        ax2 = fig.add_subplot(122)
        ax2.plot([r["time_s"] for r in records],
                 [r["position_error_m"] for r in records], label="Position error")
        ax2.axvline(STEPS_PER_SEGMENT * DT, linestyle="--", color="gray", label="Goal switch")
        ax2.set(xlabel="Simulation time (s)", ylabel="Error (m)", title="Distance to current goal")
        ax2.grid(True)
        ax2.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "motion_plots.png", dpi=180)
        plt.close(fig)

        final_errors = [next(r["position_error_m"] for r in reversed(records)
                             if r["segment"] == i) for i in range(1, len(targets_xyz) + 1)]
        summary = {
            "robot": "KUKA iiwa 7-DOF", "simulation": "PyBullet DIRECT",
            "steps_per_segment": STEPS_PER_SEGMENT, "time_step_s": DT,
            "joint_limits_rad": [[float(a), float(b)] for a, b in zip(lower, upper)],
            "ik": ik_results, "final_position_errors_m": final_errors,
            "all_recorded_states_within_joint_limits": all(r["within_joint_limits"] for r in records),
            "final_goals_within_25mm": all(err <= POSITION_TOLERANCE_M for err in final_errors),
        }
        (OUT / "motion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print("Saved:", OUT)
    finally:
        p.disconnect(cid)


if __name__ == "__main__":
    main()
