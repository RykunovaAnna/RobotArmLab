
import time

import pybullet as p
import pybullet_data

# Подключаем графический симулятор
physics_client = p.connect(p.GUI)

if physics_client < 0:
    raise RuntimeError("Не удалось открыть PyBullet")

try:
    # Настройка физической среды
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1 / 240)

    # Пол и робот KUKA iiwa
    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF(
        "kuka_iiwa/model.urdf",
        basePosition=[0, 0, 0],
        useFixedBase=True
    )

    # Настраиваем камеру
    p.resetDebugVisualizerCamera(
        cameraDistance=1.5,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=[0, 0, 0.4]
    )

    joints = []

    for i in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, i)
        if info[2] == p.JOINT_REVOLUTE:
            joints.append(i)

    print(f"Робот загружен. Подвижных суставов: {len(joints)}")

    # Двигаем суставы через команды управления
    for step in range(1200):
        target = 0.5 if step < 600 else -0.5

        for joint in joints:
            p.setJointMotorControl2(
                robot_id,
                joint,
                p.POSITION_CONTROL,
                targetPosition=target,
                force=150
            )

        p.stepSimulation()
        time.sleep(1 / 240)

    print("Демонстрация завершена успешно.")

finally:
    p.disconnect()
