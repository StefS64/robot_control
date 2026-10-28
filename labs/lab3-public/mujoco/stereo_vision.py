import mujoco
from PIL import Image
import cv2
import numpy as np
import matplotlib.pyplot as plt

# distance between two cameras
baseline = 0.1

sphere_size = 0.01
box1_size = 0.05
box2_size = 0.02

resolution = (1280, 1280)

img1 = cv2.imread('assets/left.png')
img2 = cv2.imread('assets/right.png')

def cv2_imshow(img, width=None):
    """A helper which displays images in notebooks nicely"""

    if width is not None:
        dpi = 200
        h, w = img.shape[:2]
        height = width * h / w
        plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)

    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.show()

def detect_objects_face_center(image):
    """ 
    This function detects the red, green and blue objects respectively.
    It detects the middles of the faces of the objects.
    
    """
    # OpenCV loads images in BGR order. int16 avoids overflow when adding
    # the color margin below.
    blue, green, red = cv2.split(image.astype(np.int16))

    mask_red = (red > 60) & (red > green + 20) & (red > blue + 20)
    mask_green = (green > 60) & (green > red + 20) & (green > blue + 20)
    mask_blue = (blue > 60) & (blue > red + 20) & (blue > green + 20)

    def center(mask):
        y_pixels, x_pixels = np.nonzero(mask)
        if len(x_pixels) == 0:
            raise ValueError("Could not detect an object in the image")
        return np.array([x_pixels.mean(), y_pixels.mean()])

    # Return red, green, blue and retain sub-pixel precision.
    return [center(mask_red), center(mask_green), center(mask_blue)]

# Find the positions of the objects and reconstruct the images.

object_centers = detect_objects_face_center(img1)
object_centers_2 = detect_objects_face_center(img2)
img1_draw = img1.copy()
img2_draw = img2.copy()

for obj in object_centers:
    cv2.drawMarker(
        img1_draw,
        np.round(obj).astype(int),
        color=(255, 255, 0),
        markerType=cv2.MARKER_CROSS,
        markerSize=30,
        thickness=2,
    )

for obj in object_centers_2:
    cv2.drawMarker(
        img2_draw,
        np.round(obj).astype(int),
        color=(255, 255, 0),
        markerType=cv2.MARKER_CROSS,
        markerSize=30,
        thickness=2,
    )

# cv2_imshow(cv2.hconcat([img1_draw,img2_draw]))



# Camera parameters used for triangulation.

fovy = 90
camera_one_pos = np.array([0.0, 0.0, 1.0])
height, width = img1.shape[:2]
f = height / (2 * np.tan(np.deg2rad(fovy) / 2))

def reconstruct_position(left_center, right_center):
    """Triangulate a matched image point into MuJoCo world coordinates."""
    x_left, y_left = left_center
    x_right, _ = right_center

    disparity = x_left - x_right

    depth = f * baseline / disparity

    # image center, and MuJoCo's world y direction is opposite to image y.
    x_offset = (x_left - width / 2) * depth / f
    y_offset = -(y_left - height / 2) * depth / f

    # With its default orientation, this camera looks along world -z.
    return camera_one_pos + np.array([x_offset, y_offset, -depth])


# detect_objects_face_center returns red, green, blue in that order.
pos_sphere = reconstruct_position(object_centers[0], object_centers_2[0])
pos_box1 = reconstruct_position(object_centers[1], object_centers_2[1])
pos_box2 = reconstruct_position(object_centers[2], object_centers_2[2])

# We detected the boxes' top-face centers. MuJoCo expects each body's center.
pos_box1[2] -= box1_size
pos_box2[2] -= box2_size

print("sphere:", pos_sphere)
print("green box:", pos_box1)
print("blue box:", pos_box2)

xml_string =f"""\
<mujoco model="simple_scene">
      <visual>
     <global offwidth="{resolution[0]}" offheight="{resolution[1]}"/>
  </visual>
    <asset>
        <texture name="plane_texture" type="2d" builtin="checker" rgb1="0.2 0.2 0.2" rgb2="0.3 0.3 0.3" width="512" height="512"/>
        <material name="plane_material" texture="plane_texture" texrepeat="5 5" reflectance="0."/>
    </asset>

    <worldbody>
        <geom type="plane" size="1 1 0.1" material="plane_material"/>

        <body pos="{pos_sphere[0]} {pos_sphere[1]} {pos_sphere[2]}">
            <geom type="sphere" size="{sphere_size}" rgba="1 0 0 1"/>
        </body>

        <body pos="{pos_box1[0]} {pos_box1[1]} {pos_box1[2]}">
            <geom type="box" size="0.05 0.05 0.05" rgba="0 1 0 1"/>
        </body>

        <body pos="{pos_box2[0]} {pos_box2[1]} {pos_box2[2]} ">
            <geom type="box" size="0.02 0.02 0.02" rgba="0 0 1 1"/>
        </body>

        <!-- Cameras -->
        <camera name="camera1" pos="0 0 1" fovy="90"/>
        <camera name="camera2" pos="{baseline} 0 1" fovy="90"/>
    </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml_string)
renderer = mujoco.Renderer(model, resolution[0], resolution[1])

data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

renderer.update_scene(data, camera="camera1")
img1_r = Image.fromarray(renderer.render())
img1_r.save("reconstruct_left.png")

renderer.update_scene(data, camera="camera2")
img2_r = Image.fromarray(renderer.render())
img2_r.save("reconstruct_right.png")
