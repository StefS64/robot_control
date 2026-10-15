import cv2
import mujoco
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent


def main():
    model = mujoco.MjModel.from_xml_path(str(PROJECT_DIR / "world1.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=480, width=640)
    renderer.update_scene(data, camera="main_camera")
    image = renderer.render()
    renderer.close()

    dictionary = cv2.aruco.getPredefinedDictionary(
        cv2.aruco.DICT_4X4_1000
    )
    detector = cv2.aruco.ArucoDetector(
        dictionary, cv2.aruco.DetectorParameters()
    )
    corners, ids, _ = detector.detectMarkers(image)

    if ids is None:
        print("No ArUco markers detected")
    else:
        print("Detected ArUco IDs:", ids.flatten().tolist())
        cv2.aruco.drawDetectedMarkers(image, corners, ids)

    output_path = PROJECT_DIR / "main_camera.png"
    cv2.imwrite(str(output_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    print(f"Saved annotated frame to {output_path}")


if __name__ == "__main__":
    main()
