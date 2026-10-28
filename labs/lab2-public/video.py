import math
import shutil
import subprocess
from pathlib import Path

import mujoco


FPS = 30
DURATION_SECONDS = 5
WIDTH = 1280
HEIGHT = 1280

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "world.xml"
OUTPUT_PATH = PROJECT_DIR / "output.mp4"


def wrap_angle(angle: float) -> float:
    """Return an angle in the interval [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def car_pose(frame_number: int, number_of_frames: int) -> tuple[float, ...]:
    """Return car position, car yaw, and relative radar yaw for one frame."""
    progress = frame_number / (number_of_frames - 1)

    # Quarter of a unit circle centered at (-1, 0), starting at (-1, -1).
    circle_angle = -math.pi / 2 + progress * math.pi / 2
    x = -1 + math.cos(circle_angle)
    y = math.sin(circle_angle)

    # The car's local +x axis follows the circle tangent.
    car_yaw = circle_angle + math.pi / 2

    # The tilted radar points along its local -y axis. Rotate that axis toward
    # the center of the circle, then express the result relative to the car.
    direction_to_center = math.atan2(-y, -1 - x)
    radar_global_yaw = direction_to_center + math.pi / 2
    radar_relative_yaw = wrap_angle(radar_global_yaw - car_yaw)

    return x, y, car_yaw, radar_relative_yaw


def set_pose(
    data: mujoco.MjData,
    x: float,
    y: float,
    car_yaw: float,
    radar_yaw: float,
) -> None:
    """Teleport the car and radar by updating their joint coordinates."""
    car_qpos = data.joint("car_joint").qpos
    car_qpos[:3] = (x, y, 0.1)
    car_qpos[3:] = (
        math.cos(car_yaw / 2),
        0,
        0,
        math.sin(car_yaw / 2),
    )
    data.joint("radar_joint").qpos[0] = radar_yaw


def start_encoder() -> subprocess.Popen[bytes]:
    """Start FFmpeg and accept raw RGB frames through standard input."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required but was not found in PATH")

    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUTPUT_PATH),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    number_of_frames = FPS * DURATION_SECONDS
    encoder = start_encoder()

    try:
        if encoder.stdin is None:
            raise RuntimeError("failed to open FFmpeg input pipe")

        with mujoco.Renderer(
            model,
            height=HEIGHT,
            width=WIDTH,
        ) as renderer:
            for frame_number in range(number_of_frames):
                pose = car_pose(frame_number, number_of_frames)
                set_pose(data, *pose)

                # Recompute body and geometry transforms after changing qpos.
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera="main_camera")
                encoder.stdin.write(renderer.render().tobytes())
    finally:
        if encoder.stdin is not None:
            encoder.stdin.close()
        return_code = encoder.wait()

    if return_code != 0:
        raise RuntimeError(f"ffmpeg exited with status {return_code}")

    print(
        f"Rendered {number_of_frames} frames at {FPS} FPS "
        f"to {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
