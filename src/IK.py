def IK(rtde_c, rtde_r, target_pose):
    current_joints = rtde_r.getActualQ()

    try:
        joint_angles = rtde_c.getInverseKinematics(
            target_pose,
            current_joints
        )

        return joint_angles

    #troubleshooting:
    # 1. check if target is reachable by UR5e
    # 2. verify no errors on UR5e pendant (ie out of reach, collision)
    # 3. verify that the UR5e is in remote control
    except RuntimeError as e:
        print(f"IK calculation failed: {e}")
        return None