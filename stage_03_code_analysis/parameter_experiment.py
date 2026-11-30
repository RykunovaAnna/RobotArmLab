"""Stage 03: reproducible PyBullet parameter-change experiment (CPU, DIRECT).

Two runs differ only in the target angle of KUKA iiwa joint 1.
Exports CSV, PNG, JSON and a side-by-side animated GIF of robot link positions.
"""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pybullet as p
import pybullet_data

OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)
DT = 1 / 240
STEPS = 360
TARGETS = (0.35, 0.85)
GIF_FRAMES = 61
GIF_FPS = 20
# Bent initial pose makes rotation about joint 1 visible.
# Only the target of joint 1 differs between the two runs.
BENT_POSE = (0.0, 0.45, 0.0, -1.05, 0.0, 0.65, 0.0)


def run(target):
    cid = p.connect(p.DIRECT)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(DT)
        p.loadURDF('plane.urdf')
        robot = p.loadURDF('kuka_iiwa/model.urdf', useFixedBase=True)
        joints = [j for j in range(p.getNumJoints(robot))
                  if p.getJointInfo(robot, j)[2] != p.JOINT_FIXED]
        if not joints:
            raise RuntimeError('No movable joints in the loaded robot')
        ee_link = joints[-1]
        if len(joints) != len(BENT_POSE):
            raise RuntimeError(f'Expected {len(BENT_POSE)} joints, got {len(joints)}')
        initial = list(BENT_POSE)
        desired = initial.copy()
        desired[0] = target
        for j, q in zip(joints, desired):
            p.resetJointState(robot, j, q)
        goal_xyz = np.asarray(p.getLinkState(robot, ee_link, computeForwardKinematics=True)[4])
        for j, q in zip(joints, initial):
            p.resetJointState(robot, j, q)

        trace = []
        poses = []
        base_xyz = np.asarray(p.getBasePositionAndOrientation(robot)[0])
        for k in range(STEPS):
            p.setJointMotorControlArray(robot, joints, p.POSITION_CONTROL,
                                        targetPositions=desired, forces=[200.0] * len(joints))
            p.stepSimulation()
            actual_angle = p.getJointState(robot, joints[0])[0]
            ee_xyz = np.asarray(p.getLinkState(robot, ee_link, computeForwardKinematics=True)[4])
            trace.append((k * DT, actual_angle, float(np.linalg.norm(goal_xyz - ee_xyz)), *ee_xyz))
            # World-space link-frame origins, including the fixed base as the first point.
            link_xyz = [base_xyz]
            for link_index in range(p.getNumJoints(robot)):
                link_xyz.append(np.asarray(p.getLinkState(
                    robot, link_index, computeForwardKinematics=True)[4]))
            poses.append(np.asarray(link_xyz))
        return trace, np.asarray(poses)
    finally:
        p.disconnect(cid)


def save_animation(poses_by_target):
    fig = plt.figure(figsize=(11, 5.5))
    axes = [fig.add_subplot(1, 2, i + 1, projection='3d') for i in range(2)]
    lines, tips, trails = [], [], []
    all_points = np.concatenate([poses.reshape(-1, 3) for poses in poses_by_target.values()])
    mins = all_points.min(axis=0)
    maxs = all_points.max(axis=0)
    center = (mins + maxs) / 2
    halfspan = max(float(np.max(maxs - mins)) / 2 * 1.15, 0.35)

    for ax, target in zip(axes, TARGETS):
        ax.set_title(f'Joint 1 target: {target:.2f} rad')
        ax.set(xlabel='X (m)', ylabel='Y (m)', zlabel='Z (m)')
        ax.set_xlim(center[0] - halfspan, center[0] + halfspan)
        ax.set_ylim(center[1] - halfspan, center[1] + halfspan)
        ax.set_zlim(max(0, center[2] - halfspan), center[2] + halfspan)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=25, azim=45)
        line, = ax.plot([], [], [], '-o', linewidth=3, markersize=4)
        tip, = ax.plot([], [], [], 'o', markersize=8, color='darkorange')
        trail, = ax.plot([], [], [], '--', linewidth=1.8, color='darkorange', alpha=0.8)
        lines.append(line)
        tips.append(tip)
        trails.append(trail)

    frame_indices = np.unique(np.linspace(0, STEPS - 1, GIF_FRAMES, dtype=int))
    time_label = fig.text(0.5, 0.04, '', ha='center')

    def update(frame_number):
        k = int(frame_indices[frame_number])
        for i, target in enumerate(TARGETS):
            xyz = poses_by_target[target][k]
            lines[i].set_data(xyz[:, 0], xyz[:, 1])
            lines[i].set_3d_properties(xyz[:, 2])
            tips[i].set_data([xyz[-1, 0]], [xyz[-1, 1]])
            tips[i].set_3d_properties([xyz[-1, 2]])
            tip_path = poses_by_target[target][:k + 1, -1, :]
            trails[i].set_data(tip_path[:, 0], tip_path[:, 1])
            trails[i].set_3d_properties(tip_path[:, 2])
        time_label.set_text(f'Simulation time: {(k + 1) * DT:.2f} s')
        return (*lines, *tips, *trails, time_label)

    animation = FuncAnimation(fig, update, frames=len(frame_indices),
                              interval=1000 / GIF_FPS, blit=False, repeat=True)
    gif_path = OUT / 'parameter_comparison.gif'
    animation.save(str(gif_path), writer=PillowWriter(fps=GIF_FPS), dpi=100)
    plt.close(fig)
    print('Saved GIF:', gif_path)


def main():
    results = {}
    poses = {}
    for target in TARGETS:
        results[target], poses[target] = run(target)

    with (OUT / 'parameter_comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['target_angle_rad', 'time_s', 'actual_angle_rad',
                         'ee_position_error_m', 'ee_x_m', 'ee_y_m', 'ee_z_m'])
        for target, trace in results.items():
            writer.writerows([[target, *row] for row in trace])

    fig, ax = plt.subplots()
    for target, trace in results.items():
        ax.plot([r[0] for r in trace], [r[1] for r in trace], label=f'target={target} rad')
        ax.axhline(target, linestyle='--', alpha=0.5)
    ax.set(xlabel='Time (s)', ylabel='Joint 1 angle (rad)',
           title='Parameter change: target joint angle')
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
            'initial_joint_angles_rad': list(BENT_POSE),
        }
        for target, trace in results.items()
    }
    (OUT / 'parameter_summary.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    save_animation(poses)
    print('Saved:', OUT)


if __name__ == '__main__':
    main()
