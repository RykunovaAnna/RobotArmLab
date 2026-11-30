"""Stage 7: finite-state controller, deterministic fault injection, retries and recovery."""
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p
import pybullet_data

ROOT = Path(__file__).resolve().parent
DT = 1 / 240
TOLERANCE = 0.025
MAX_ATTEMPTS = 3
STEPS = 480

@dataclass
class Event:
    scenario: str
    time_s: float
    state: str
    attempt: int
    error_m: float | None
    detail: str


def run_scenario(name, mode):
    client = p.connect(p.DIRECT)
    events = []
    timeline = []
    state = 'INIT'
    clock = 0.0
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
        p.setGravity(0, 0, -9.81, physicsClientId=client)
        robot = p.loadURDF('kuka_iiwa/model.urdf', useFixedBase=True, physicsClientId=client)
        joints = [i for i in range(p.getNumJoints(robot, physicsClientId=client))
                  if p.getJointInfo(robot, i, physicsClientId=client)[2] == p.JOINT_REVOLUTE]
        ee = joints[-1]
        home = np.array([0.0, 0.35, 0.0, -0.8, 0.0, 0.7, 0.0])
        for j, q in zip(joints, home):
            p.resetJointState(robot, j, float(q), physicsClientId=client)
        goal_q = np.array([0.35, 0.55, -0.2, -0.95, 0.25, 0.65, 0.1])
        for j, q in zip(joints, goal_q):
            p.resetJointState(robot, j, float(q), physicsClientId=client)
        target = np.array(p.getLinkState(robot, ee, computeForwardKinematics=True, physicsClientId=client)[4])
        for j, q in zip(joints, home):
            p.resetJointState(robot, j, float(q), physicsClientId=client)
        if mode == 'unreachable':
            target = np.array([3.0, 0.0, 2.0])

        def log(new_state, attempt, error=None, detail=''):
            nonlocal state
            state = new_state
            events.append(Event(name, round(clock, 4), state, attempt,
                                None if error is None else float(error), detail))
            print(f'[{name}] {state}: attempt={attempt}, error={error}, {detail}', flush=True)

        def current_error():
            pos = np.array(p.getLinkState(robot, ee, computeForwardKinematics=True, physicsClientId=client)[4])
            return float(np.linalg.norm(pos - target))

        def step_motion(q_target, attempt, count):
            nonlocal clock
            for _ in range(count):
                p.setJointMotorControlArray(robot, joints, p.POSITION_CONTROL,
                                            targetPositions=list(map(float, q_target)),
                                            forces=[250.0] * len(joints), physicsClientId=client)
                p.stepSimulation(physicsClientId=client)
                clock += DT
                timeline.append((clock, current_error(), state, attempt))

        log('INIT', 0, current_error(), 'robot loaded')
        log('PLAN', 0, current_error(), 'checking goal reachability')
        reachable = np.linalg.norm(target) < 1.5
        if not reachable:
            log('FAULT_DETECTED', 0, current_error(), 'target outside conservative workspace bound')
            # Intentionally demonstrate a retry policy that does not override a hard safety rejection.
            log('SAFE_STOP', 0, current_error(), 'unreachable goal; no motion commanded')
            success = False
            attempts = 0
        else:
            solution = p.calculateInverseKinematics(robot, ee, target.tolist(),
                                                    maxNumIterations=200,
                                                    residualThreshold=1e-5,
                                                    physicsClientId=client)
            q_target = np.asarray(solution[:len(joints)], dtype=float)
            success = False
            attempts = 0
            for attempt in range(1, MAX_ATTEMPTS + 1):
                attempts = attempt
                log('EXECUTE', attempt, current_error(), 'position control')
                if mode == 'transient' and attempt == 1:
                    # Reproducible actuator-command dropout: robot receives no new motion command.
                    step_motion(home, attempt, 120)
                    log('FAULT_DETECTED', attempt, current_error(), 'injected command dropout')
                else:
                    step_motion(q_target, attempt, STEPS)
                    err = current_error()
                    log('VERIFY', attempt, err, 'check end-effector position')
                    if err <= TOLERANCE:
                        log('SUCCESS', attempt, err, 'target reached')
                        success = True
                        break
                    log('FAULT_DETECTED', attempt, err, 'position tolerance exceeded')
                if attempt < MAX_ATTEMPTS:
                    log('RETRY', attempt, current_error(), 'replan and resend command')
                else:
                    log('SAFE_STOP', attempt, current_error(), 'retry budget exhausted')

        return {'scenario': name, 'mode': mode, 'success': success, 'attempts': attempts,
                'final_error_m': current_error(), 'events': [vars(e) for e in events],
                'timeline': timeline, 'tolerance_m': TOLERANCE}
    finally:
        p.disconnect(physicsClientId=client)


def main():
    out = ROOT / 'results'
    out.mkdir(parents=True, exist_ok=True)
    scenarios = [('normal', 'normal'), ('transient_fault', 'transient'),
                 ('unreachable_goal', 'unreachable')]
    results = [run_scenario(*s) for s in scenarios]
    with (out / 'events.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['scenario', 'time_s', 'state', 'attempt', 'error_m', 'detail'])
        writer.writeheader()
        for r in results:
            writer.writerows(r['events'])
    with (out / 'trajectory.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['scenario', 'time_s', 'position_error_m', 'state', 'attempt'])
        for r in results:
            writer.writerows([[r['scenario'], *row] for row in r['timeline']])
    summary = {'stage': 7, 'simulator': 'PyBullet DIRECT', 'robot': 'KUKA iiwa',
               'fault_injection': 'command dropout on first attempt',
               'unreachable_goal_policy': 'immediate safe stop without retry',
               'results': [{k: v for k, v in r.items() if k not in ('events', 'timeline')} for r in results]}
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    fig, axs = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    for r in results:
        if r['timeline']:
            x = [a[0] for a in r['timeline']]
            y = [a[1] * 1000 for a in r['timeline']]
            axs[0].plot(x, y, label=r['scenario'])
    axs[0].axhline(TOLERANCE * 1000, linestyle='--', color='gray', label='25 mm tolerance')
    axs[0].set(xlabel='Simulation time (s)', ylabel='EE position error (mm)', title='FSM: target error')
    axs[0].legend()
    state_names = ['INIT', 'PLAN', 'EXECUTE', 'VERIFY', 'FAULT_DETECTED', 'RETRY', 'SUCCESS', 'SAFE_STOP']
    for i, r in enumerate(results):
        es = r['events']
        axs[1].plot([e['time_s'] for e in es], [state_names.index(e['state']) + i * 0.12 for e in es],
                    marker='o', label=r['scenario'])
    axs[1].set_yticks(range(len(state_names)), state_names)
    axs[1].set(xlabel='Simulation time (s)', title='State transitions (offset by scenario)')
    axs[1].legend(fontsize=8)
    fig.savefig(out / 'state_machine_results.png', dpi=170)
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('Saved:', out)

if __name__ == '__main__':
    main()
