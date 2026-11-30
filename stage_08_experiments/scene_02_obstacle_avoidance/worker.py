"""Scene 02: collision-aware joint-space RRT for KUKA iiwa (PyBullet)."""
import csv
import json
import math
import random
import os
from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / f"config_{int(os.environ.get('EXPERIMENT_INDEX', '1')):02d}"
OUT.mkdir(parents=True, exist_ok=True)
SEED = int(os.environ.get('EXPERIMENT_SEED', '42'))
DT = 1 / 240
CLEARANCE = 0.025
STEP_SIZE = 0.22
MAX_ITER = int(os.environ.get('EXPERIMENT_MAX_ITER', '1200'))
rng = random.Random(SEED)

p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(DT)
p.loadURDF('plane.urdf')
robot = p.loadURDF('kuka_iiwa/model.urdf', useFixedBase=True)
ids = [i for i in range(p.getNumJoints(robot)) if p.getJointInfo(robot, i)[2] == p.JOINT_REVOLUTE]
limits = [(float(p.getJointInfo(robot, i)[8]), float(p.getJointInfo(robot, i)[9])) for i in ids]
assert len(ids) == 7
end_link = ids[-1]

start = np.array([0.0, 0.42, 0.0, -1.10, 0.0, 0.82, 0.0])
goal = np.array([0.85, 0.65, -0.45, -1.45, 0.35, 1.10, 0.35])
# Small deterministic changes to goal configuration across trials.
trial = int(os.environ.get('EXPERIMENT_INDEX', '1'))
if trial > 1:
    perturb_rng = np.random.default_rng(SEED)
    goal = goal + perturb_rng.uniform(-0.075, 0.075, size=7)


def set_pose(q):
    for j, a in zip(ids, q):
        p.resetJointState(robot, j, float(a))
    p.performCollisionDetection()

def ee_xyz(q):
    set_pose(q)
    return np.array(p.getLinkState(robot, end_link, computeForwardKinematics=True)[4])

# Choose an obstacle that blocks the direct route but not the endpoints.
def collision(q, margin=CLEARANCE):
    if any(not (lo + 0.005 <= a <= hi - 0.005) for a, (lo, hi) in zip(q, limits)):
        return True
    set_pose(q)
    return len(p.getClosestPoints(robot, obstacle, distance=margin)) > 0

naive_path = [start + (goal - start) * t for t in np.linspace(0, 1, 101)]
obstacle = None
obstacle_center = None
obstacle_half_extent = None
naive_collisions = 0
for half_extent in (0.065, 0.05, 0.04, 0.03):
    shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half_extent] * 3)
    visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[half_extent] * 3,
                                 rgbaColor=[0.9, 0.2, 0.1, 0.8])
    for fraction in (0.50, 0.40, 0.60, 0.30, 0.70, 0.25, 0.75):
        center = ee_xyz(start + (goal - start) * fraction)
        candidate = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape,
                                      baseVisualShapeIndex=visual, basePosition=center.tolist())
        obstacle = candidate
        if not collision(start, CLEARANCE) and not collision(goal, CLEARANCE):
            blocked = sum(collision(q, CLEARANCE) for q in naive_path)
            if blocked > 0:
                obstacle_center = center
                obstacle_half_extent = half_extent
                naive_collisions = blocked
                break
        p.removeBody(candidate)
        obstacle = None
    if obstacle_center is not None:
        break
if obstacle_center is None:
    raise RuntimeError('No valid obstacle placement found; no unsafe fallback.')
mid_xyz = obstacle_center

def edge_free(a, b):
    n = max(1, math.ceil(float(np.linalg.norm(b - a)) / 0.065))
    return all(not collision(a + (b - a) * (k / n)) for k in range(n + 1))

def path_length(path):
    return sum(float(np.linalg.norm(b - a)) for a, b in zip(path, path[1:]))

# Bidirectional RRT-Connect: grow two trees and repeatedly connect them.
# A single-tree RRT was unable to solve this narrow passage in 9000 iterations.
TREES = [([start.copy()], [-1]), ([goal.copy()], [-1])]

def nearest_index(nodes, q):
    return min(range(len(nodes)), key=lambda i: float(np.linalg.norm(nodes[i] - q)))

def extend(tree, q):
    nodes, parents = tree
    i = nearest_index(nodes, q)
    delta = q - nodes[i]
    distance = float(np.linalg.norm(delta))
    if distance < 1e-10:
        return i, True
    candidate = nodes[i] + delta * min(1., STEP_SIZE / distance)
    if not edge_free(nodes[i], candidate):
        return None, False
    nodes.append(candidate)
    parents.append(i)
    return len(nodes) - 1, distance <= STEP_SIZE

def trace(tree, i):
    nodes, parents = tree
    result = []
    while i >= 0:
        result.append(nodes[i])
        i = parents[i]
    return result[::-1]

path = None
for iteration in range(MAX_ITER):
    first = iteration % 2
    second = 1 - first
    # Mostly sample near the straight-line route; occasionally explore globally.
    if rng.random() < 0.70:
        t = rng.random()
        sample = start + t * (goal - start) + np.array([rng.gauss(0, 0.5) for _ in ids])
        sample = np.clip(sample, [lo + 0.02 for lo, _ in limits], [hi - 0.02 for _, hi in limits])
    else:
        sample = np.array([rng.uniform(lo + 0.02, hi - 0.02) for lo, hi in limits])
    idx, _ = extend(TREES[first], sample)
    if idx is None:
        continue
    target = TREES[first][0][idx]
    other_idx = None
    for _ in range(100):
        other_idx, reached = extend(TREES[second], target)
        if other_idx is None:
            break
        if reached:
            # Trace both trees from start to goal, independent of growth order.
            if first == 0:
                path = trace(TREES[0], idx) + trace(TREES[1], other_idx)[::-1]
            else:
                path = trace(TREES[0], other_idx) + trace(TREES[1], idx)[::-1]
            break
    if path is not None:
        break
    if (iteration + 1) % 500 == 0:
        print(f'RRT-Connect: {iteration + 1}/{MAX_ITER}, tree sizes: '
              f'{len(TREES[0][0])}, {len(TREES[1][0])}', flush=True)

if path is None:
    raise RuntimeError(f'RRT-Connect failed after {MAX_ITER} iterations (seed {SEED}); no unsafe fallback used.')
if not all(edge_free(a, b) for a, b in zip(path, path[1:])):
    raise RuntimeError('Internal path validation failed; motion cancelled.')
nodes = TREES[0][0] + TREES[1][0]
print(f'RRT-Connect found a path in {iteration + 1} iterations; nodes: {len(nodes)}', flush=True)

# Shortcut smoothing, retaining exact collision validation.
for _ in range(250):
    if len(path) <= 2:
        break
    i, j = sorted(rng.sample(range(len(path)), 2))
    if j > i + 1 and edge_free(path[i], path[j]):
        path = path[:i + 1] + path[j:]

# Densify for executable trajectory. We use position control and validate measured states.
trajectory = []
for a, b in zip(path, path[1:]):
    count = max(1, math.ceil(float(np.linalg.norm(b - a)) / 0.025))
    for k in range(count):
        trajectory.append(a + (b - a) * (k / count))
trajectory.append(path[-1])

set_pose(start)
for j, a in zip(ids, start):
    p.setJointMotorControl2(robot, j, p.POSITION_CONTROL, targetPosition=float(a), force=400, maxVelocity=1.2)

rows = []
contacts = 0
min_clearance = float('inf')
# Deliberately slow position-controller tracking, with settling at each waypoint.
for waypoint, q in enumerate(trajectory):
    for j, a in zip(ids, q):
        p.setJointMotorControl2(robot, j, p.POSITION_CONTROL, targetPosition=float(a), force=400, maxVelocity=1.2)
    for _ in range(18):
        p.stepSimulation()
        actual = np.array([p.getJointState(robot, j)[0] for j in ids])
        points = p.getClosestPoints(robot, obstacle, distance=0.5)
        if points:
            min_clearance = min(min_clearance, min(float(pt[8]) for pt in points))
        hits = p.getContactPoints(robot, obstacle)
        contacts += int(bool(hits))
        ee = np.array(p.getLinkState(robot, end_link, computeForwardKinematics=True)[4])
        rows.append([len(rows) * DT, waypoint, *actual.tolist(), *ee.tolist(), int(bool(hits))])

# Let the final pose settle.
for _ in range(240):
    p.stepSimulation()
    actual = np.array([p.getJointState(robot, j)[0] for j in ids])
    hits = p.getContactPoints(robot, obstacle)
    contacts += int(bool(hits))
    points = p.getClosestPoints(robot, obstacle, distance=0.5)
    if points:
        min_clearance = min(min_clearance, min(float(pt[8]) for pt in points))
    ee = np.array(p.getLinkState(robot, end_link, computeForwardKinematics=True)[4])
    rows.append([len(rows) * DT, len(trajectory) - 1, *actual.tolist(), *ee.tolist(), int(bool(hits))])

final_q = np.array([p.getJointState(robot, j)[0] for j in ids])
final_joint_error = float(np.linalg.norm(final_q - goal))
final_ee_error = float(np.linalg.norm(ee - ee_xyz(goal)))
# ee_xyz resets joint states; no more simulation follows.

with (OUT / 'trajectory.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['time_s', 'waypoint', *[f'joint_{i + 1}_rad' for i in range(7)], 'ee_x_m', 'ee_y_m', 'ee_z_m', 'obstacle_contact'])
    writer.writerows(rows)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
fig = plt.figure(figsize=(12, 5))
ax = fig.add_subplot(121, projection='3d')
naive_ee = np.array([ee_xyz(q) for q in naive_path])
executed_ee = np.array([[r[9], r[10], r[11]] for r in rows])
ax.plot(*naive_ee.T, '--', color='gray', label='Straight joint interpolation (blocked)')
ax.plot(*executed_ee.T, color='tab:blue', label='Executed collision-aware path')
ax.scatter(*mid_xyz, color='red', s=140, marker='s', label='Obstacle centre')
ax.scatter(*executed_ee[0], color='green', s=50, label='Start')
ax.scatter(*executed_ee[-1], color='black', s=50, label='Finish')
ax.set(xlabel='X, m', ylabel='Y, m', zlabel='Z, m', title='End-effector paths (all-link checks)')
ax.legend(fontsize=7)
ax2 = fig.add_subplot(122)
ax2.plot([r[0] for r in rows], [r[-1] for r in rows], label='Obstacle contact (0/1)')
ax2.set(xlabel='Simulation time, s', ylabel='Contact', ylim=(-0.1, 1.1), title='Actual robot-obstacle contacts')
ax2.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / 'obstacle_avoidance.png', dpi=160)
plt.close(fig)

summary = {
    'scene': '02_obstacle_avoidance', 'robot': 'KUKA iiwa 7-DOF', 'simulator': 'PyBullet DIRECT',
    'seed': SEED, 'obstacle_center_xyz_m': mid_xyz.tolist(), 'obstacle_half_extents_m': [obstacle_half_extent] * 3,
    'collision_check': 'PyBullet getClosestPoints(robot, obstacle) checks all robot links, with 25 mm planning margin',
    'naive_path_colliding_samples': naive_collisions, 'naive_path_samples': len(naive_path),
    'rrt_iterations': iteration + 1, 'rrt_nodes': len(nodes), 'planner': 'Bidirectional RRT-Connect', 'smoothed_waypoints': len(path),
    'joint_path_length_rad': path_length(path), 'executed_samples': len(rows),
    'actual_obstacle_contact_steps': contacts,
    'min_observed_signed_distance_m': min_clearance if math.isfinite(min_clearance) else None,
    'final_joint_error_rad_norm': final_joint_error, 'final_ee_position_error_m': final_ee_error,
    'success': contacts == 0 and final_ee_error < 0.025 and final_joint_error < 0.10,
    'note': 'Static obstacle only. The planner checks robot-obstacle proximity, not self-collisions or ground contacts.'
}
(OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False, indent=2))
print(f'Saved: {OUT}')
p.disconnect()
