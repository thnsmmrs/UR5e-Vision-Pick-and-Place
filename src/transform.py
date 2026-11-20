#transforming pixel space (u,v) to world space (x,y) 
#z to be output from depth camera
#we could explore homography transformation, exploring fixed height linear transform

import numpy as np

def pixel_to_world(u, v):
    H = np.load("data/calibration/realsense_homography.npz")["H"]
    u_cal = u * 3       # 1920 / 640
    v_cal = v * 2.25    # 1080 / 480
    point = H @ np.array([u_cal, v_cal, 1])
    x, y = point[:2] / point[2]

    return x, y

