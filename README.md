# UR5e Vision-Guided Pick-and-Place

A vision-guided robotic pick-and-place system developed using a UR5e robotic arm, Robotiq Hand-E gripper, and a fixed overhead Intel RealSense D415 RGB-D camera.

The system uses HSV color segmentation to identify user-selected objects, estimates their position, orientation, and height using RGB and depth data, and transforms camera coordinates into robot coordinates using ChArUco-based homography. Python-based robot control and inverse kinematics are used to execute autonomous grasping operations.

## Demonstrations

**Demo 1 — Color Selection and Object Orientation**

The robot identifies and grasps a user-selected cube among multiple colored objects, accounting for object position and rotation.

[Watch Demo 1](media/Demo1_final.mp4)

**Demo 2 — Cluttered Workspace**

The robot identifies and grasps a selected object in a workspace containing additional objects and visual clutter.

[Watch Demo 2](media/Demo2.mp4)

## Technologies

Python · OpenCV · Intel RealSense SDK · Universal Robots RTDE · NumPy · SciPy

## Authors

Ethan Summers and Abhi Patil  
The Ohio State University — CSE 5524