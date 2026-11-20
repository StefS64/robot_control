import cv2
import numpy as np


image = cv2.imread("data/img01.jpg")
if image is None:
    raise FileNotFoundError("Could not read data/img01.jpg")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

cv2.imshow("grayscale", gray)
found, corners = cv2.findChessboardCorners(gray, (8, 5))

cv2.drawChessboardCorners(image, (8, 5), corners, found)
cv2.imshow("Detected chessboard", image)

corners_refined = cv2.cornerSubPix(
    gray,
    corners,
    (11, 11),
    (-1, -1),
    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
     30,
     0.001)
)

cv2.drawChessboardCorners(image,(8,5), corners_refined, found)
cv2.imshow("more refined", image)


def get_chessboard_points(patternSize, sideLen, z):
    return np.array([(x*sideLen, y*sideLen, z)
                     for y in range(patternSize[1])
                     for x in range(patternSize[0])], np.float32)
objpoints, imgpoints = [], []
# inside the image loop, when found == True:
objpoints.append(get_chessboard_points((8,5), 30, 0))
imgpoints.append(corners_refined)

rms, camera_matrix, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)


print(f"root mean squared error of the fit: {rms}")
print(f"Camera matrix: { camera_matrix }")
print(f"rotation vector of the points fitted : { rvecs }")
print(f"Distortion coeffs k_1, k_2,  : { rvecs }")
print(f"position of the fitted points regarding the camera origin : { camera_matrix }")

size = gray.shape[::-1]

new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
    camera_matrix,
    dist,
    size,
    alpha=0.5
)

map1, map2 = cv2.initUndistortRectifyMap(
    camera_matrix,
    dist,
    np.eye(3),
    new_camera_matrix,
    size,
    cv2.CV_32FC1)



undistorted = cv2.remap(image, map1, map2, cv2.INTER_LINEAR, )


cv2.imshow("undistorted pinhole compare",  cv2.hconcat([image,undistorted]))






object_points = get_chessboard_points((8, 5), 30, 0)

success, rvec, tvec = cv2.solvePnP(
    object_points,       # 40 known 3D chessboard points
    corners_refined,     # corresponding 40 detected image points
    camera_matrix,
    dist,
    flags=cv2.SOLVEPNP_ITERATIVE,
)

# Three-square-long X, Y and Z axes.
# Negative Z makes the blue axis point out of the chessboard.
axis_3d = np.float32([
    [90, 0, 0],     
    [0, 90, 0],     
    [0, 0, -90]  
])

axis_2d, _ = cv2.projectPoints(
    axis_3d,
    rvec,
    tvec,
    camera_matrix,
    dist,
)

origin = tuple(corners_refined[0].ravel().astype(int))
x_end = tuple(axis_2d[0].ravel().astype(int))
y_end = tuple(axis_2d[1].ravel().astype(int))
z_end = tuple(axis_2d[2].ravel().astype(int))

pose_image = image.copy()

# OpenCV colors are BGR
cv2.line(pose_image, origin, x_end, (0, 0, 255), 5)  # X: red
cv2.line(pose_image, origin, y_end, (0, 255, 0), 5)  # Y: green
cv2.line(pose_image, origin, z_end, (255, 0, 0), 5)  # Z: blue

cv2.imshow("Estimated pose", pose_image)


# RANSAC + solvePnP (continued from the code above)
from ransac import ransac

rng = np.random.default_rng(7)
noisy_corners = corners_refined.reshape(-1, 2).copy()
changed = rng.choice(len(noisy_corners), 14, replace=False)
noisy_corners[changed[:6]] += rng.normal(0, 3, (6, 2))
noisy_corners[changed[6:]] = rng.uniform((0, 0), size, (8, 2))

def fit(indices):
    try:
        ok, r, t = cv2.solvePnP(object_points[indices], noisy_corners[indices], camera_matrix, dist)
        return (r, t) if ok else None
    except cv2.error:
        return None

def error(model):
    projected = cv2.projectPoints(object_points, *model, camera_matrix, dist)[0].reshape(-1, 2)
    return np.linalg.norm(projected.astype(float) - noisy_corners, axis=1)

indices = np.arange(len(object_points))
noisy_pose = fit(indices)
best_pose, inliers = ransac(indices, fit, error, 6, k=1000, t=5, seed=7)
axes = np.vstack(([0, 0, 0], axis_3d)).astype(np.float32)

def draw_pose(model, title):
    result = image.copy()
    points = cv2.projectPoints(axes, *model, camera_matrix, dist)[0].reshape(-1, 2).astype(int)
    origin, x, y, z = map(tuple, points)
    for end, color in zip((x, y, z), ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
        cv2.line(result, origin, end, color, 5)
    cv2.putText(result, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return result

noisy_image = draw_pose(noisy_pose, "noisy solvePnP")
ransac_image = draw_pose(best_pose, f"RANSAC: {len(inliers)}/40 inliers")
for point in noisy_corners[changed[6:]]:
    cv2.circle(noisy_image, tuple(point.astype(int)), 7, (255, 0, 255), -1)
cv2.imshow("Noisy pose vs RANSAC", cv2.hconcat([noisy_image, ransac_image]))

cv2.waitKey(0)
cv2.destroyAllWindows()
