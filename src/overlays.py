
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime


def show_live_cameras(pipeline, future, gopro_device="/dev/video0"):
    #create output folder and filenames
    output_dir = Path.home() / "Downloads"
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    realsense_file = output_dir / f"RealSense_{timestamp}.mp4"
    gopro_file = output_dir / f"GoPro_{timestamp}.mp4"

    #open GoPro
    gopro = cv2.VideoCapture(gopro_device, cv2.CAP_V4L2)
    gopro.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"NV12"))
    gopro.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    gopro.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    gopro.set(cv2.CAP_PROP_FPS, 30)

    if not gopro.isOpened():
        raise RuntimeError("GoPro failed to open")

    #record both streams at 30 fps
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    size = (960, 540)

    realsense_writer = cv2.VideoWriter(str(realsense_file), fourcc, 30, size)
    gopro_writer = cv2.VideoWriter(str(gopro_file), fourcc, 30, size)

    if not realsense_writer.isOpened() or not gopro_writer.isOpened():
        raise RuntimeError("Could not create MP4 recording")

    try:
        realsense_frame = None

        #record until robot finishes descending
        while not future.done():
            #read RealSense without blocking
            frames = pipeline.poll_for_frames()

            if frames:
                rgb = frames.get_color_frame()
                if rgb:
                    realsense_frame = np.asanyarray(rgb.get_data()).copy()

            #read GoPro
            ret, gopro_frame = gopro.read()
            if not ret:
                print("GoPro frame unavailable")
                break

            #resize for display and recording
            if realsense_frame is not None:
                rs_display = cv2.resize(realsense_frame, size)
                cv2.imshow("RealSense", rs_display)
                realsense_writer.write(rs_display)

            gp_display = cv2.resize(gopro_frame, size)
            cv2.imshow("GoPro", gp_display)
            gopro_writer.write(gp_display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        #save recordings and close cameras
        realsense_writer.release()
        gopro_writer.release()
        gopro.release()
        cv2.destroyAllWindows()

        print(f"RealSense recording: {realsense_file}")
        print(f"GoPro recording: {gopro_file}")
