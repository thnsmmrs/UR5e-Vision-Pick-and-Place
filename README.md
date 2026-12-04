# UR5e Vision-Guided Pick-and-Place

A vision-guided robotic pick-and-place system developed using a UR5e robotic arm, Robotiq Hand-E gripper, and a fixed overhead Intel RealSense D415 RGB-D camera.

The system uses HSV color segmentation to identify user-selected objects, estimates their position, orientation, and height using RGB and depth data, and transforms camera coordinates into robot coordinates using ChArUco-based homography. Python-based robot control and inverse kinematics are used to execute autonomous grasping operations.

## Demonstrations

### Demo 1 — Color Selection and Object Orientation

[![Demo 1 — Vision-Guided Grasping](https://img.youtube.com/vi/SobY0ntP4YU/hqdefault.jpg)](https://www.youtube.com/watch?v=SobY0ntP4YU)
### Demo 2 — Cluttered Workspace

[![Demo 2 — Cluttered Workspace](https://img.youtube.com/vi/r637XWDJ-HQ/hqdefault.jpg)](https://www.youtube.com/watch?v=r637XWDJ-HQ)

## Technologies

Python · OpenCV · Intel RealSense SDK · Universal Robots RTDE · NumPy · SciPy

## Authors

Ethan Summers and Abhi Patil  
The Ohio State University — CSE 5524