"""Stage 03: reproducible PyBullet parameter-change experiment (CPU, DIRECT).

Two runs differ only in the target angle of KUKA iiwa joint 1.
Uses the same PyBullet/URDF stack as the stage 02 simulation.
"""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p
import pybullet_data

OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)
DT = 1 / 240
STEPS = 360
TARGETS = (0.35, 0.85)  # radians: only modified experiment parameter


def run(target):
    cid = p.connect(p.DIRECT)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(DT)
        p.loadURDF('plane.urdf')
        robot = p.loadURDF('kuka_iiwa/model.urdf', useFixedBase=True)
        joints = [j for j in range(p.getNumJoints(robot)) if p.getJointInfo(robot, j)[2] != p.JOINT_FIXED]
        if not joints:
            raise RuntimeError('No movable joints in the loaded robot')
        ee_link = joints[-1]
        initial = [0.0] * len(joints)
        desired = initial.copy()
        desired[0] = target
        for j, q in zip(joints, initial):
            p.resetJointState(robot, j, q)
        # Reference endpoint for the desired configuration (kinematic, not simulated).
        for j, q in zip(joints, desired):
            p.resetJointState(robot, j, q)
        goal_xyz = np.asarray(p.getLinkState(robot, ee_link, computeForwardKinematics=True)[4])
        for j, q in zip(joints, initial):
            p.resetJointState(robot, j, q)
        trace = []
        for k in range(STEPS):
            p.setJointMotorControlArray(robot, joints, p.POSITION_CONTROL,
                                        targetPositions=desired, forces=[200.0] * len(joints))
            p.stepSimulation()
            actual_angle = p.getJointState(robot, joints[0])[0]
            ee_xyz = np.asarray(p.getLinkState(robot, ee_link, computeForwardKinematics=True)[4])
            trace.append((k * DT, actual_angle, float(np.linalg.norm(goal_xyz - ee_xyz)), *ee_xyz))
        return trace
    finally:
        p.disconnect(cid)


def main():
    results = {}
    for target in TARGETS:
        results[target] = run(target)
    with (OUT / 'parameter_comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['target_angle_rad', 'time_s', 'actual_angle_rad', 'ee_position_error_m', 'ee_x_m', 'ee_y_m', 'ee_z_m'])
        for target, trace in results.items():
            writer.writerows([[target, *row] for row in trace])
    fig, ax = plt.subplots()
    for target, trace in results.items():
        ax.plot([r[0] for r in trace], [r[1] for r in trace], label=f'target={target} rad')
        ax.axhline(target, linestyle='--', alpha=0.5)
    ax.set(xlabel='Time (s)', ylabel='Joint 1 angle (rad)', title='Parameter change: target joint angle')
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(OUT / 'parameter_comparison.png', dpi=180)
    plt.close(fig)
    summary = {
        str(target): {
            'target_angle_rad': target,
            'final_joint_angle_rad': trace[-1][1],
            'final_joint_angle_error_rad': abs(target - trace[-1][1]),
            'final_ee_position_error_m': trace[-1][2],
            'steps': STEPS,
            'time_step_s': DT,
        }
        for target, trace in results.items()
    }
    (OUT / 'parameter_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('Saved:', OUT)


if __name__ == '__main__':
    main()
