import mujoco
import numpy as np
import cv2
from PIL import Image

def detect_red_center(image):
    red = image[:, :, 0].astype(np.int16)
    green = image[:, :, 1].astype(np.int16)
    blue = image[:, :, 2].astype(np.int16)

    mask = (
        (red > 60)
        & (red > green + 40)
        & (red > blue + 40)
    )

    y_pixels, x_pixels = np.nonzero(mask)

    if x_pixels.size == 0:
        raise RuntimeError("Red sphere not detected")

    return round(x_pixels.mean()), round(y_pixels.mean())


def capture_and_mark(renderer, data, camera, output_path):
    renderer.update_scene(data, camera=camera)
    image = renderer.render()
    center = detect_red_center(image)

    # The renderer returns RGB, so (255, 255, 0) draws a yellow marker.
    cv2.circle(image, center, radius=12, color=(255, 255, 0), thickness=3)
    cv2.drawMarker(
        image,
        center,
        color=(255, 255, 0),
        markerType=cv2.MARKER_CROSS,
        markerSize=36,
        thickness=3,
    )
    Image.fromarray(image).save(output_path)
    return center


xml_path = "a.xml"
model = mujoco.MjModel.from_xml_string(open(xml_path).read())
renderer = mujoco.Renderer(model, 1024, 1024)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

point_1 = capture_and_mark(renderer, data, "camera1", "red_ball_1.png")
point_2 = capture_and_mark(renderer, data, "camera2", "red_ball_2.png")
renderer.close()

print(f"Camera 1 red center: {point_1}")
print(f"Camera 2 red center: {point_2}")
