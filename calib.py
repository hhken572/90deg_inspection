import cv2
import numpy as np
import glob
import os

# ================= CONFIG =================
CHECKERBOARD = (5, 8)     # số ô trong checkerboard
SQUARE_SIZE = 5          # mm (chỉ để scale, không ảnh hưởng distortion)
IMAGE_FOLDER = "calib_images"

# ================= PREPARE OBJECT POINTS =================
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

objpoints = []
imgpoints = []

# ================= LOAD IMAGES =================
images = glob.glob(os.path.join(IMAGE_FOLDER, "*.jpg"))

if len(images) == 0:
    print("❌ Không tìm thấy ảnh trong folder calib_images")
    exit()

print(f"📸 Tìm thấy {len(images)} ảnh calib")

# ================= FIND CORNERS =================
for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

    if ret:
        print(f"✅ Detect OK: {fname}")
        objpoints.append(objp)
        imgpoints.append(corners)

        # refine corners
        corners2 = cv2.cornerSubPix(
            gray, corners, (11,11), (-1,-1),
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )

        # draw corners
        vis = img.copy()
        cv2.drawChessboardCorners(vis, CHECKERBOARD, corners2, ret)

        cv2.imshow("Checkerboard Detection", vis)
        cv2.waitKey(300)
    else:
        print(f"❌ Detect FAIL: {fname}")

cv2.destroyAllWindows()

if len(objpoints) < 10:
    print("❌ Không đủ ảnh detect thành công (cần ít nhất 10 ảnh)")
    exit()

# ================= CALIBRATE =================
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None
)

print("\n================= RESULT =================")
print("Camera Matrix:\n", mtx)
print("\nDistortion Coeff:\n", dist)

# ================= SAVE FILE =================
np.save("camera_mtx.npy", mtx)
np.save("camera_dist.npy", dist)

print("\n💾 Đã lưu:")
print(" - camera_mtx.npy")
print(" - camera_dist.npy")

# ================= REPROJECTION ERROR =================
mean_error = 0

for i in range(len(objpoints)):
    imgpoints2, _ = cv2.projectPoints(
        objpoints[i], rvecs[i], tvecs[i], mtx, dist
    )
    error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
    mean_error += error

mean_error /= len(objpoints)

print("\n================= QUALITY =================")
print(f"Reprojection Error: {mean_error:.4f} pixels")

if mean_error < 0.5:
    print("✅ Calib rất tốt")
elif mean_error < 1.0:
    print("⚠ Calib tạm chấp nhận")
else:
    print("❌ Calib kém, nên chụp lại ảnh")

# ================= TEST UNDISTORT =================
test_img = cv2.imread(images[0])
h, w = test_img.shape[:2]

newcameramtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w,h), 1, (w,h))
undistorted = cv2.undistort(test_img, mtx, dist, None, newcameramtx)

compare = np.hstack([test_img, undistorted])
compare = cv2.resize(compare, (0,0), fx=0.5, fy=0.5)
cv2.imshow("Before | After Undistort", compare)
cv2.waitKey(0)
cv2.destroyAllWindows()

