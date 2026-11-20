import rtde_control
import rtde_receive
import rtde_io
import numpy as np
import time
import cv2
import IK, waypoints, vision, centroid, transform



ROBOT_IP = "172.16.34.2"
GRIPPER_PORT = 63352

rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
rtde_io = rtde_io.RTDEIOInterface(ROBOT_IP)
waypoints.go_home(rtde_c)
#time.sleep(5)

pipeline, align, depth_scale = vision.start_cam()
background = vision.calibrate_bg(pipeline, align, depth_scale)
#color = input("Choose Red / Green / Blue: ").strip().capitalize()
color = "Green"
input("")
result = vision.get_info(pipeline, align, depth_scale, background, color)

if result is None:
    print("Object detection failed")
else:
    (u, v), h, frames = result

    print(f"Centroid: ({u}, {v})")
    print(f"Height: {h * 1000:.1f} mm")

    cv2.imshow("Color", frames["color"])
    cv2.waitKey(0)
pipeline.stop()
cv2.destroyAllWindows()
x,y = transform.pixel_to_world(u,v)
waypoints.go_to_obs(rtde_c)
target_pose = rtde_r.getActualTCPPose()
target_pose[0] = x
target_pose[1]= -1*y
target_pose[2] = -0.03 + h/2

joint_vars = IK.IK(rtde_c, rtde_r, target_pose)
print(joint_vars)
rtde_c.moveJ(joint_vars, 0.1, 0.1)