import socket
import time

#from www.github.com/thnsmmrs/tactile-assisted-grasping

def _command(gripper, command):
    #send a command and check the gripper's response
    gripper.sendall((command + "\n").encode())
    response = gripper.recv(1024).decode().strip()
    if response != "ack":
        raise RuntimeError(f"Gripper command failed: {command} ({response})")


def gripper_init(robot_ip, port=63352):
    gripper = socket.create_connection((robot_ip, port), timeout=3)

    try:
        #check whether gripper is already activated
        gripper.sendall(b"GET STA\n")
        status = gripper.recv(1024).decode().strip()

        if status == "STA 3":
            return gripper

        #activate only if needed
        _command(gripper, "SET ACT 1")

        for _ in range(50):
            gripper.sendall(b"GET STA\n")
            status = gripper.recv(1024).decode().strip()

            if status == "STA 3":
                return gripper

            time.sleep(0.1)

        raise TimeoutError("Gripper did not finish activating")

    except Exception:
        gripper.close()
        raise


def gripper_open(gripper, speed=100, force=80):
    #0 is fully open
    _command(gripper, f"SET SPE {speed}")
    _command(gripper, f"SET FOR {force}")
    _command(gripper, "SET POS 0")
    _command(gripper, "SET GTO 1")


def gripper_close(gripper, speed=100, force=80):
    #255 is fully closed (or until an object is contacted)
    _command(gripper, f"SET SPE {speed}")
    _command(gripper, f"SET FOR {force}")
    _command(gripper, "SET POS 255")
    _command(gripper, "SET GTO 1")
