"""Stage 8, series 1: ten reproducible multi-target experiments in PyBullet."""
from __future__ import annotations

import csv
import shutil
import json
import math
import time
from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
OUT.mkdir(exist_ok=True)
SEED = 42
DT = 1.0 / 240.0
STEPS_PER_GOAL = 600
TOLERANCE_M = 0.025
N_CONFIGS = 10
GOALS_PER_CONFIG = 3
RETRY_STEPS = 600
MAX_RETRIES = 1

# Fixed, reproducible sampling in the joint space of KUKA iiwa.
rng = np.random.default_rng(SEED)


def xyz(robot, ee):
    return np.array(p.getLinkState(robot, ee, computeForwardKinematics=True)[4], dtype=float)


def joints(robot, ids):
    return np.array([p.getJointState(robot, j)[0] for j in ids], dtype=float)


def set_joints(robot, ids, q):
    for j, angle in zip(ids, q):
        p.resetJointState(robot, j, float(angle))


def get_limits(robot, ids):
    lows, highs = [], []
    for j in ids:
        info = p.getJointInfo(robot, j)
        low, high = float(info[8]), float(info[9])
        if low >= high:  # continuous joint: use conservative planning range
            low, high = -math.pi, math.pi
        lows.append(low)
        highs.append(high)
    return np.array(lows), np.array(highs)


def create_targets(robot, ids, ee, low, high):
    """Reachable target positions from FK, as in the validated stage 6 scene."""
    # Moderate configurations avoid extreme IK poses and keep runs comparable.
    span = np.minimum((high - low) * 0.23, 0.85)
    center = np.clip(np.zeros(len(ids)), low + span, high - span)
    targets = []
    for _ in range(N_CONFIGS):
        config = []
        for _ in range(GOALS_PER_CONFIG):
            q = np.clip(center + rng.uniform(-1, 1, len(ids)) * span, low + 0.05, high - 0.05)
            set_joints(robot, ids, q)
            config.append({'reference_joint_rad': q.tolist(), 'target_xyz_m': xyz(robot, ee).tolist()})
        targets.append(config)
    return targets


def main():
    client = p.connect(p.DIRECT)
    if client < 0:
        raise RuntimeError('Cannot connect to PyBullet DIRECT')
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(DT)
        p.loadURDF('plane.urdf')
        robot = p.loadURDF('kuka_iiwa/model.urdf', useFixedBase=True)
        ids = [i for i in range(p.getNumJoints(robot)) if p.getJointInfo(robot, i)[2] in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC)]
        ee = ids[-1]
        low, high = get_limits(robot, ids)
        home = np.clip(np.zeros(len(ids)), low, high)
        targets = create_targets(robot, ids, ee, low, high)

        # Preserve the original 9/10 baseline before overwriting any results.
        baseline = HERE / 'baseline_original'
        if (OUT / 'summary.json').exists() and not baseline.exists():
            baseline.mkdir()
            for item in OUT.iterdir():
                if item.is_file():
                    shutil.copy2(item, baseline / item.name)
            print(f'Original results archived: {baseline}', flush=True)

        results = []
        goal_rows = []
        trace_rows = []
        for config_id, config in enumerate(targets, 1):
            set_joints(robot, ids, home)
            p.stepSimulation()
            errors = []
            limits_ok = True
            start = time.perf_counter()
            for goal_id, item in enumerate(config, 1):
                target = np.asarray(item['target_xyz_m'], dtype=float)
                # Only position is constrained; orientation is not evaluated.
                ik = p.calculateInverseKinematics(robot, ee, target.tolist(),
                        lowerLimits=low.tolist(), upperLimits=high.tolist(),
                        jointRanges=(high-low).tolist(), restPoses=joints(robot, ids).tolist(),
                        maxNumIterations=250, residualThreshold=1e-6)
                command = np.clip(np.asarray(ik[:len(ids)], dtype=float), low, high)
                retries = 0
                for attempt in range(MAX_RETRIES + 1):
                    steps = STEPS_PER_GOAL if attempt == 0 else RETRY_STEPS
                    if attempt > 0:
                        retries += 1
                        ik = p.calculateInverseKinematics(
                            robot, ee, target.tolist(),
                            lowerLimits=low.tolist(), upperLimits=high.tolist(),
                            jointRanges=(high-low).tolist(),
                            restPoses=joints(robot, ids).tolist(),
                            maxNumIterations=500, residualThreshold=1e-7)
                        command = np.clip(np.asarray(ik[:len(ids)], dtype=float), low, high)
                    for step in range(steps):
                        p.setJointMotorControlArray(robot, ids, p.POSITION_CONTROL,
                                                   targetPositions=command.tolist(), forces=[500.0]*len(ids))
                        p.stepSimulation()
                        actual = xyz(robot, ee)
                        q = joints(robot, ids)
                        err = float(np.linalg.norm(actual-target))
                        limits_ok = limits_ok and bool(np.all(q >= low-1e-4) and np.all(q <= high+1e-4))
                        if step % 10 == 0 or step == steps-1:
                            trace_rows.append({'config':config_id,'goal':goal_id,'attempt':attempt+1,'step':step,
                                               'sim_time_s':None, 'error_m':err,
                                               'ee_x_m':actual[0], 'ee_y_m':actual[1], 'ee_z_m':actual[2]})
                    if float(np.linalg.norm(xyz(robot, ee)-target)) <= TOLERANCE_M:
                        break
                final_error = float(np.linalg.norm(xyz(robot, ee)-target))
                errors.append(final_error)
                goal_rows.append({'config':config_id, 'goal':goal_id,
                                  'target_x_m':target[0], 'target_y_m':target[1], 'target_z_m':target[2],
                                  'final_error_m':final_error, 'success':final_error<=TOLERANCE_M, 'retries':retries})
            wall = time.perf_counter()-start
            success = all(e<=TOLERANCE_M for e in errors) and limits_ok
            result = {'config':config_id, 'seed':SEED, 'goals':GOALS_PER_CONFIG,
                      'successful_goals':sum(e<=TOLERANCE_M for e in errors),
                      'success':bool(success), 'max_error_m':max(errors),
                      'mean_error_m':float(np.mean(errors)), 'wall_time_s':wall,
                      'simulated_time_s':(GOALS_PER_CONFIG*STEPS_PER_GOAL+sum(r['retries'] for r in goal_rows if r['config']==config_id)*RETRY_STEPS)*DT,
                      'retries':sum(r['retries'] for r in goal_rows if r['config']==config_id),
                      'joint_limits_ok':bool(limits_ok),
                      'obstacle_collisions':None,
                      'note':'No obstacles in scene 1; collision metric not applicable'}
            results.append(result)
            print(f"Config {config_id:02d}/{N_CONFIGS}: success={success}, "
                  f"max error={max(errors)*1000:.3f} mm, wall={wall:.2f} s", flush=True)

        def write_csv(name, rows):
            with (OUT/name).open('w', newline='', encoding='utf-8') as f:
                w=csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        write_csv('configurations.csv', results)
        write_csv('goals.csv', goal_rows)
        write_csv('trajectory.csv', trace_rows)
        success_count = sum(r['success'] for r in results)
        summary = {'stage':8, 'series':'scene_01_multi_target', 'seed':SEED,
                   'configurations':N_CONFIGS, 'goals_per_configuration':GOALS_PER_CONFIG,
                   'success_count':success_count, 'success_rate':success_count/N_CONFIGS,
                   'mean_max_error_m':float(np.mean([r['max_error_m'] for r in results])),
                   'mean_wall_time_s':float(np.mean([r['wall_time_s'] for r in results])),
                   'simulator':'PyBullet DIRECT', 'robot':'KUKA iiwa 7-DOF',
                   'tolerance_m':TOLERANCE_M, 'time_step_s':DT,
                   'steps_per_goal':STEPS_PER_GOAL, 'retry_steps':RETRY_STEPS, 'max_retries':MAX_RETRIES,
                   'collision_measurement':'not applicable: scene has no obstacles',
                   'target_generation':'FK of seeded, bounded random joint configurations',
                   'orientation_constraint':'none', 'algorithm_variant':'recalculate IK once after missed target', 'results':results}
        (OUT/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

        fig, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
        x = np.arange(1,N_CONFIGS+1)
        axes[0].bar(x, [r['max_error_m']*1000 for r in results], label='Max final error')
        axes[0].axhline(TOLERANCE_M*1000, ls='--', color='gray', label='25 mm tolerance')
        axes[0].set_ylabel('Error (mm)')
        axes[0].set_title('Stage 8 / Scene 1: ten configurations')
        axes[0].legend()
        axes[1].bar(x, [r['wall_time_s'] for r in results])
        axes[1].set_xlabel('Configuration number')
        axes[1].set_ylabel('Wall-clock runtime (s)')
        axes[1].set_xticks(x)
        fig.savefig(OUT/'experiment_results.png', dpi=170)
        plt.close(fig)
        print(json.dumps({k:v for k,v in summary.items() if k!='results'}, indent=2, ensure_ascii=False))
        print(f'Saved: {OUT}')
    finally:
        p.disconnect()


if __name__ == '__main__':
    main()
