
#calibrate RealSense camera to UR5e base coordinates using ChArUco board
#two measured corners determine the board's position and rotation
#homography accounts for camera tilt and perspective on the calibration plane

import cv2
import numpy as np
import pyrealsense2 as rs
from pathlib import Path


# -------- CALIBRATION SETTINGS --------

#ChArUco board dimensions (meters)
SQUARES_X = 8
SQUARES_Y = 6
SQUARE_SIZE = 0.0265
MARKER_SIZE = 0.01943

ARUCO_DICTIONARY = cv2.aruco.DICT_5X5_50

#measured corner positions in UR5e base coordinates (meters)
MEASURED_POINTS = {
    34: (0.2875, 0.3470),
    2:  (0.3935, 0.4520)
}

#camera settings
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
CAMERA_FPS = 8

#save calibration in project data folder
OUTPUT_FILE = Path(__file__).resolve().parent.parent / "data/calibration/realsense_homography.npz"


def make_board():
    #create ChArUco board using printed dimensions
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARY)

    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y),
        SQUARE_SIZE,
        MARKER_SIZE,
        dictionary
    )

    return board


def detect_corners(image, board):
    #detect ChArUco corners and return pixel positions
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    detector = cv2.aruco.CharucoDetector(board)
    corners, ids, _, _ = detector.detectBoard(gray)

    if ids is None:
        return {}

    return {
        int(corner_id): tuple(map(float, xy))
        for corner_id, xy in zip(ids.flatten(), corners.reshape(-1, 2))
    }


def get_image(board):
    #start RealSense RGB camera
    pipeline = rs.pipeline()
    config = rs.config()

    config.enable_stream(
        rs.stream.color,
        CAMERA_WIDTH,
        CAMERA_HEIGHT,
        rs.format.bgr8,
        CAMERA_FPS
    )

    pipeline.start(config)

    try:
        while True:
            frames = pipeline.wait_for_frames()
            rgb = frames.get_color_frame()

            if not rgb:
                continue

            image = np.asanyarray(rgb.get_data()).copy()
            detected = detect_corners(image, board)

            display = image.copy()

            #draw detected corner IDs
            for corner_id, (u, v) in detected.items():
                point = (int(u), int(v))

                cv2.circle(display, point, 4, (0, 255, 0), -1)

                cv2.putText(
                    display,
                    str(corner_id),
                    (point[0] + 5, point[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2
                )

            cv2.putText(
                display,
                f"Corners detected: {len(detected)}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.imshow("ChArUco Corner IDs", display)

            #press S to capture or Q to quit
            key = cv2.waitKey(1) & 0xFF

            if key == ord('s'):
                return image, detected

            if key == ord('q'):
                return None, None

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


def calibrate(detected, board):
    #get known corner locations on the ChArUco board
    board_corners = board.getChessboardCorners()

    id1, id2 = list(MEASURED_POINTS.keys())

    #get board coordinates for the two measured corners
    p1 = board_corners[id1][:2]
    p2 = board_corners[id2][:2]

    #get measured robot coordinates
    r1 = np.array(MEASURED_POINTS[id1])
    r2 = np.array(MEASURED_POINTS[id2])

    #compare measured distance to actual board dimensions
    board_distance = np.linalg.norm(p2 - p1)
    measured_distance = np.linalg.norm(r2 - r1)

    print(f"\nExpected distance: {board_distance * 1000:.1f} mm")
    print(f"Measured distance: {measured_distance * 1000:.1f} mm")

    if abs(board_distance - measured_distance) > 0.005:
        print("Measured coordinates differ from board geometry by more than 5 mm.")
        return None

    #calculate board rotation relative to robot axes
    board_angle = np.arctan2(p2[1] - p1[1], p2[0] - p1[0])
    robot_angle = np.arctan2(r2[1] - r1[1], r2[0] - r1[0])

    angle = robot_angle - board_angle

    R = np.array([
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle),  np.cos(angle)]
    ])

    #calculate robot XY positions for all detected corners
    image_pts = []
    robot_pts = []

    for corner_id, (u, v) in detected.items():
        board_point = board_corners[corner_id][:2]

        #offset from first measured corner
        offset = board_point - p1

        #rotate into robot frame and add measured position
        robot_xy = R @ offset + r1

        image_pts.append([u, v])
        robot_pts.append(robot_xy)

    if len(image_pts) < 4:
        print("Not enough ChArUco corners detected.")
        return None

    image_pts = np.array(image_pts, dtype=np.float32)
    robot_pts = np.array(robot_pts, dtype=np.float32)

    #calculate pixel-to-robot homography
    H, _ = cv2.findHomography(image_pts, robot_pts)

    if H is None:
        print("Could not calculate homography.")
        return None

    return H, image_pts, robot_pts, np.degrees(angle)


def main():
    board = make_board()

    print("Press S to capture calibration image, Q to quit.")
    image, detected = get_image(board)

    if image is None:
        return

    print(f"\nDetected {len(detected)} ChArUco corners")
    print(f"Corner IDs: {sorted(detected)}")

    #make sure both measured corners were detected
    for corner_id in MEASURED_POINTS:
        if corner_id not in detected:
            print(f"Corner {corner_id} was not detected. Try another image.")
            return

    result = calibrate(detected, board)

    if result is None:
        return

    H, image_pts, robot_pts, board_angle_deg = result

    print(f"\nBoard rotation: {board_angle_deg:.2f} degrees")
    print("\nPixel-to-robot homography:")
    print(H)

    #check how closely the matrix fits the ChArUco corners
    predicted = cv2.perspectiveTransform(
        image_pts.reshape(-1, 1, 2), H
    ).reshape(-1, 2)

    errors = np.linalg.norm(predicted - robot_pts, axis=1) * 1000

    print(f"\nMean fitting error: {np.mean(errors):.2f} mm")
    print(f"Maximum fitting error: {np.max(errors):.2f} mm")

    #save matrix and calibration settings
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        OUTPUT_FILE,
        H=H,
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
        measured_ids=list(MEASURED_POINTS.keys()),
        measured_xy=list(MEASURED_POINTS.values()),
        board_angle_deg=board_angle_deg
    )

    print(f"\nCalibration saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
