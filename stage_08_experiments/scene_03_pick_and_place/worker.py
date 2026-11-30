"""Stage 6, scene 3: deterministic KUKA iiwa pick-and-place with a virtual grasp.

The KUKA URDF has no gripper. Grasp is therefore modeled by a temporary
PyBullet fixed constraint, not by finger/contact-force simulation.
"""
from __future__ import annotations

import csv
import json
import math
import argparse
import random
from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
args = parser.parse_args()
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(args.seed)
DT = 1 / 240
EE_LINK = 6
OFFSET_LOCAL = [0, 0, -0.14]
CUBE_HALF = 0.025
STEPS = 480
SETTLE_STEPS = 720
JOINT_TOL = 0.04
OBJECT_TOL = 0.045

cid = p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(DT)
p.loadURDF("plane.urdf")
robot = p.loadURDF("kuka_iiwa/model.urdf", useFixedBase=True)
joints = [j for j in range(p.getNumJoints(robot)) if p.getJointInfo(robot, j)[2] == p.JOINT_REVOLUTE]
assert len(joints) == 7, f"Expected KUKA iiwa 7 revolute joints, got {len(joints)}"

q_pick = np.array([0.35, 0.60, 0.0, -1.10, 0.0, 0.90, 0.0])
q_place = np.array([-0.45, 0.60, 0.0, -1.10, 0.0, 0.90, 0.0])
# Rotate both reachable poses around the base, preserving the validated grasp geometry.
# Independent perturbations create ten distinct pick/place configurations.
q_pick[0] += rng.uniform(-0.12, 0.12)
q_place[0] += rng.uniform(-0.12, 0.12)


def set_pose(q):
    for j, v in zip(joints, q):
        p.resetJointState(robot, j, float(v))


def ee_pose():
    state = p.getLinkState(robot, EE_LINK, computeForwardKinematics=True)
    return state[4], state[5]


def object_pose_from_ee(q):
    set_pose(q)
    pos, orn = ee_pose()
    obj_pos, obj_orn = p.multiplyTransforms(pos, orn, OFFSET_LOCAL, [0, 0, 0, 1])
    return np.asarray(obj_pos, float), obj_orn


# Choose a reachable lift pose that genuinely raises the object in world Z.
candidates = []
for delta in (-0.30, 0.30):
    trial = q_pick.copy()
    trial[1] += delta
    obj_xyz, _ = object_pose_from_ee(trial)
    candidates.append((obj_xyz[2], trial))
q_lift = max(candidates, key=lambda item: item[0])[1]
q_place_lift = q_place.copy()
q_place_lift[1] = q_lift[1]
q_approach = q_lift.copy()
q_retreat = q_place_lift.copy()

pick_xyz, pick_orn = object_pose_from_ee(q_pick)
place_xyz, place_orn = object_pose_from_ee(q_place)
lift_xyz, _ = object_pose_from_ee(q_lift)
if lift_xyz[2] - pick_xyz[2] < 0.035:
    raise RuntimeError("Lift pose did not raise the object by at least 35 mm")
if min(pick_xyz[2], place_xyz[2]) < 0.15:
    raise RuntimeError("Pick/place pose too low for safe support construction")

# Narrow stands under each cube position; their top is level with cube bottom.
stand_half_xy = 0.085
stand_color = [0.55, 0.57, 0.61, 1]

def make_stand(xyz):
    top = float(xyz[2] - CUBE_HALF)
    half_height = top / 2
    shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[stand_half_xy, stand_half_xy, half_height])
    visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[stand_half_xy, stand_half_xy, half_height], rgbaColor=stand_color)
    return p.createMultiBody(0, shape, visual, [float(xyz[0]), float(xyz[1]), half_height])

pick_stand = make_stand(pick_xyz)
place_stand = make_stand(place_xyz)
box_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[CUBE_HALF] * 3)
box_visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[CUBE_HALF] * 3, rgbaColor=[0.95, 0.48, 0.13, 1])
box_id = p.createMultiBody(0.12, box_shape, box_visual, pick_xyz.tolist(), [0, 0, 0, 1])
p.changeDynamics(box_id, -1, lateralFriction=1.2, linearDamping=0.6, angularDamping=0.6, restitution=0)
for stand in (pick_stand, place_stand):
    p.changeDynamics(stand, -1, lateralFriction=1.2, restitution=0)
    # The supports are abstract fixtures; do not let the bare arm collide with
    # them during approach/placement (there is no modeled gripper).
    for link in [-1] + list(range(p.getNumJoints(robot))):
        p.setCollisionFilterPair(robot, stand, link, -1, enableCollision=0)

# There is no physical gripper. Ignore collisions between robot and the object;
# the fixed constraint models a virtual grasp. Do NOT interpret as real grasp safety.
for link in [-1] + list(range(p.getNumJoints(robot))):
    p.setCollisionFilterPair(robot, box_id, link, -1, enableCollision=0)

set_pose(q_approach)
rows = []
phases = []
frame = 0

def log(phase):
    global frame
    obj, _ = p.getBasePositionAndOrientation(box_id)
    ee, _ = ee_pose()
    rows.append({"step": frame, "time_s": round(frame * DT, 6), "phase": phase,
                 "ee_x": ee[0], "ee_y": ee[1], "ee_z": ee[2],
                 "object_x": obj[0], "object_y": obj[1], "object_z": obj[2]})
    frame += 1


def move(name, q_target, n=STEPS):
    for _ in range(n):
        p.setJointMotorControlArray(robot, joints, p.POSITION_CONTROL,
                                    targetPositions=q_target.tolist(),
                                    forces=[180.0] * 7, positionGains=[0.15] * 7)
        p.stepSimulation()
        log(name)
    actual = np.array([p.getJointState(robot, j)[0] for j in joints])
    err = float(np.linalg.norm(actual - q_target))
    phases.append({"phase": name, "joint_error_rad_norm": err, "within_tolerance": err < JOINT_TOL})
    print(f"{name}: joint error {err:.5f} rad")


try:
    # Let the initially supported cube settle while the robot is above it.
    move("approach", q_approach)
    move("descend_to_grasp", q_pick)
    obj_before, obj_orn = p.getBasePositionAndOrientation(box_id)
    ee_pos, ee_orn = ee_pose()
    inv_pos, inv_orn = p.invertTransform(ee_pos, ee_orn)
    rel_pos, rel_orn = p.multiplyTransforms(inv_pos, inv_orn, obj_before, obj_orn)
    # Fixed constraint frames must be expressed in the local coordinate
    # systems of the parent link and the child body, respectively.
    constraint = p.createConstraint(robot, EE_LINK, box_id, -1, p.JOINT_FIXED,
                                    [0, 0, 0], rel_pos, [0, 0, 0],
                                    parentFrameOrientation=rel_orn,
                                    childFrameOrientation=[0, 0, 0, 1])
    p.changeConstraint(constraint, maxForce=500)
    for _ in range(60):
        p.stepSimulation()
        log("grasp_attach")
    move("lift", q_lift)
    move("transfer", q_place_lift, n=720)
    move("lower_to_place", q_place)
    # Check whether the object was actually carried near the destination.
    pre_release_xyz, _ = p.getBasePositionAndOrientation(box_id)
    pre_release_error = float(np.linalg.norm(np.asarray(pre_release_xyz) - place_xyz))
    print(f"pre-release object error: {pre_release_error:.5f} m")
    p.removeConstraint(constraint)
    for _ in range(SETTLE_STEPS):
        p.setJointMotorControlArray(robot, joints, p.POSITION_CONTROL,
                                    targetPositions=q_place.tolist(), forces=[180.0] * 7)
        p.stepSimulation()
        log("release_and_settle")
    released_xyz, _ = p.getBasePositionAndOrientation(box_id)
    released_vel, _ = p.getBaseVelocity(box_id)
    move("retreat", q_retreat)
    final_xyz, _ = p.getBasePositionAndOrientation(box_id)
    final_vel, _ = p.getBaseVelocity(box_id)
    position_error = float(np.linalg.norm(np.array(final_xyz) - place_xyz))
    drift_after_retreat = float(np.linalg.norm(np.array(final_xyz) - np.array(released_xyz)))
    speed = float(np.linalg.norm(final_vel))
    success = bool(all(x["within_tolerance"] for x in phases)
                   and pre_release_error < OBJECT_TOL and position_error < OBJECT_TOL and drift_after_retreat < 0.02 and speed < 0.025)
    summary = {
        "scene": "03_pick_and_place", "seed": args.seed, "robot": "KUKA iiwa 7-DOF",
        "simulator": "PyBullet DIRECT", "grasp_model": "virtual fixed constraint; no physical gripper",
        "pick_xyz_m": pick_xyz.tolist(), "target_place_xyz_m": place_xyz.tolist(),
        "actual_final_object_xyz_m": list(final_xyz),
        "object_position_error_m": position_error,
        "pre_release_object_position_error_m": pre_release_error,
        "object_drift_during_retreat_m": drift_after_retreat,
        "final_object_speed_m_s": speed,
        "lift_height_m": float(lift_xyz[2] - pick_xyz[2]),
        "phases": phases, "success": success,
        "limitations": "Virtual grasp; robot-object collision disabled; no gripper force or obstacle/self-collision certification"
    }
    with (OUT / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with (OUT / "trajectory.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        t = [r["time_s"] for r in rows]
        axes[0].plot(t, [r["ee_z"] for r in rows], label="End effector Z")
        axes[0].plot(t, [r["object_z"] for r in rows], label="Object Z")
        axes[0].set_ylabel("Height (m)")
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        axes[1].plot(t, [r["object_x"] for r in rows], label="Object X")
        axes[1].plot(t, [r["object_y"] for r in rows], label="Object Y")
        axes[1].set_xlabel("Simulation time (s)")
        axes[1].set_ylabel("Object position (m)")
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / "pick_and_place.png", dpi=160)
        plt.close(fig)
    except ImportError:
        print("matplotlib not installed: plot skipped")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Saved:", OUT)
    if not success:
        print("WARNING: one or more success criteria failed; see summary.json")
finally:
    p.disconnect(cid)
