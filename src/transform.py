#transforming pixel space (u,v) to world space (x,y) 
#z to be output from depth camera
#we could explore homography transformation, exploring fixed height linear transform

import numpy as np

def pixel_to_world(u, v):
    H = np.load("data/calibration/realsense_homography.npz")["H"]

    point = H @ np.array([u, v, 1])
    x, y = point[:2] / point[2]

    return x+0.025, -y

def box_to_angle(box):
    #transform two adjacent corners into robot coordinates
    x1, y1 = pixel_to_world(*box[0])
    x2, y2 = pixel_to_world(*box[1])

    #calculate angle of box edge relative to robot X
    angle = np.arctan2(y2 - y1, x2 - x1)

    return angle