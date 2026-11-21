import rtde_control
import rtde_receive
import rtde_io
import gripper
import numpy as np
import time
import cv2
from scipy.spatial.transform import Rotation as R
import IK, waypoints, vision, centroid, transform



ROBOT_IP = "172.16.34.2"
GRIPPER_PORT = 63352

rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
rtde_io = rtde_io.RTDEIOInterface(ROBOT_IP)
hand = gripper.gripper_init(ROBOT_IP, GRIPPER_PORT)
gripper.gripper_open(hand)

waypoints.go_home(rtde_c)
#time.sleep(5)

pipeline, align, depth_scale = vision.start_cam()
background = vision.calibrate_bg(pipeline, align, depth_scale)
color = input("Choose Red / Green / Blue: ").strip().capitalize()
result = vision.get_info(pipeline, align, depth_scale, background, color)
(u, v), h, box, frames = result

display = frames["color"].copy()
height, width = display.shape[:2]

#display resized image
if result is None:
    print("Object detection failed")
else:
    (u, v), h, box, frames = result
    print(f"Centroid: ({u}, {v})")
    print(f"Height: {h * 1000:.1f} mm")
    x1, x2 = int(width * 0.33), int(width * 0.64)
    y1, y2 = 0, int(height * 0.55)
    cv2.rectangle(frames["color"], (x1, y1), (x2, y2), (0, 0, 255), 2)
    #display RGB and depth images
    cv2.imshow("Color", cv2.resize(frames["color"], (960, 540)))
    cv2.imshow("Depth", cv2.resize(frames["depth"], (960, 540)))

    cv2.waitKey(0)
pipeline.stop()
cv2.destroyAllWindows()
x,y = transform.pixel_to_world(u,v)
angle = transform.box_to_angle(box)
#choose equivalent rotation closest to zero
angle = (angle + np.pi / 4) % (np.pi / 2) - np.pi / 4
waypoints.go_to_obs(rtde_c)
target_pose = rtde_r.getActualTCPPose()
target_pose[0] = x 
target_pose[1]= y
target_pose[2] = 0.02
#rotate gripper to align with cube
base_orientation = R.from_rotvec(target_pose[3:6])
z_rotation = R.from_euler("z", angle)

target_pose[3:6] = (z_rotation * base_orientation).as_rotvec().tolist()

joint_vars = IK.IK(rtde_c, rtde_r, target_pose)
print(joint_vars)
rtde_c.moveJ(joint_vars, 0.7, 0.1)
target_pose = rtde_r.getActualTCPPose()
target_pose[2] = -h/2
joint_vars = IK.IK(rtde_c, rtde_r, target_pose)
rtde_c.moveJ(joint_vars, 0.3, 0.1)
gripper.gripper_close(hand)
time.sleep(2)
gripper.gripper_open(hand)
waypoints.go_home(rtde_c)