import cv2
import numpy as np
from collections import deque

# ================= PARAMS (QC) =================
OK_MIN = 88.5
OK_MAX = 91.5
NG_MIN = 88.0
NG_MAX = 92.0

REQUIRE_OK_FRAMES = 3     # cần 5 frame OK liên tiếp
MIN_SIDE_POINTS = 60     # tối thiểu điểm mỗi cạnh
# ================= LOAD CALIB =================
mtx = np.load("camera_mtx.npy")
dist = np.load("camera_dist.npy")
print("✅ Camera calibration loaded")


# ================= CAMERA =================
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("❌ Không mở được camera")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
print("✅ Camera opened")

# ================= MULTI OBJECT MEMORY =================
# obj_id -> { angle_buffer, ok_streak, last_status, last_color }
objects = {}

# ================= UTILS =================
def angle_between(v1, v2):
    v1 = v1 / (np.linalg.norm(v1) + 1e-9)
    v2 = v2 / (np.linalg.norm(v2) + 1e-9)
    dot = np.clip(np.dot(v1, v2), -1.0, 1.0)
    return float(np.degrees(np.arccos(dot)))

def fit_line(points):
    vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)
    v = np.array([vx, vy], dtype=np.float32).flatten()
    p = np.array([x0, y0], dtype=np.float32).flatten()
    v = v / (np.linalg.norm(v) + 1e-9)
    return p, v

def draw_line(img, p, v, color, L=80):
    x1 = int(p[0] - v[0]*L)
    y1 = int(p[1] - v[1]*L)
    x2 = int(p[0] + v[0]*L)
    y2 = int(p[1] + v[1]*L)
    cv2.line(img, (x1,y1), (x2,y2), color, 2)

# ================= TRACKBARS (HSV + Morph + Area) =================
def nothing(x):
    pass

cv2.namedWindow("Control", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Control", 420, 420)

# HSV
cv2.createTrackbar("H min", "Control", 0,   180, nothing)
cv2.createTrackbar("H max", "Control", 180, 180, nothing)
cv2.createTrackbar("S min", "Control", 0,   255, nothing)
cv2.createTrackbar("S max", "Control", 255,  255, nothing)
cv2.createTrackbar("V min", "Control", 0, 255, nothing)
cv2.createTrackbar("V max", "Control", 75, 255, nothing)

# Morph & area
cv2.createTrackbar("Kernel",  "Control", 3, 15, nothing)   # kích thước kernel (lẻ)
cv2.createTrackbar("CloseIt","Control", 2, 5, nothing)    # số lần close
cv2.createTrackbar("OpenIt", "Control", 0, 5, nothing)    # số lần open
cv2.createTrackbar("MinArea","Control", 200, 8000, nothing)

print("▶ Kéo thanh để tune HSV. ESC để thoát.")

# ================= LOOP =================
while True:
    ret, frame = cap.read()
    frame = cv2.undistort(frame, mtx, dist)
    if not ret:
        break

    # (tuỳ setup) lật gương nếu cần
    # frame = cv2.flip(frame, 1)

    # ---------- READ TRACKBARS ----------
    hmin = cv2.getTrackbarPos("H min", "Control")
    hmax = cv2.getTrackbarPos("H max", "Control")
    smin = cv2.getTrackbarPos("S min", "Control")
    smax = cv2.getTrackbarPos("S max", "Control")
    vmin = cv2.getTrackbarPos("V min", "Control")
    vmax = cv2.getTrackbarPos("V max", "Control")

    ksize = cv2.getTrackbarPos("Kernel", "Control")
    close_it = cv2.getTrackbarPos("CloseIt", "Control")
    open_it  = cv2.getTrackbarPos("OpenIt",  "Control")
    MIN_AREA = cv2.getTrackbarPos("MinArea", "Control")

    if ksize < 1:
        ksize = 1
    if ksize % 2 == 0:
        ksize += 1

    # ---------- PREPROCESS (HSV -> MASK) ----------
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([hmin, smin, vmin], dtype=np.uint8)
    upper = np.array([hmax, smax, vmax], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    kernel = np.ones((ksize, ksize), np.uint8)
    if close_it > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=close_it)
    if open_it > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=open_it)

    # ---------- FIND CONTOURS (MULTI OBJECT) ----------
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        if cv2.contourArea(cnt) < MIN_AREA:
            continue

        x,y,w,h = cv2.boundingRect(cnt)
        pad = 10
        x0 = max(x-pad, 0)
        y0 = max(y-pad, 0)
        x1 = min(x+w+pad, frame.shape[1])
        y1 = min(y+h+pad, frame.shape[0])

        roi = mask[y0:y1, x0:x1]

        # ---------- FIND CONTOUR IN ROI ----------
        cnts_roi, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts_roi:
            continue

        cnt_roi = max(cnts_roi, key=cv2.contourArea)
        if cv2.contourArea(cnt_roi) < MIN_AREA:
            continue

        pts = cnt_roi.reshape(-1,2).astype(np.float32)

        # ---------- PCA SPLIT 2 SIDES ----------
        mean, eigenvectors = cv2.PCACompute(pts, mean=None)
        v_main = eigenvectors[0]   # trục dài nhất

        proj = (pts - mean) @ v_main.reshape(2,1)
        proj = proj.flatten()

        mid = np.median(proj)
        side1 = pts[proj > mid]
        side2 = pts[proj <= mid]

        if len(side1) < MIN_SIDE_POINTS or len(side2) < MIN_SIDE_POINTS:
            continue

        # ---------- FIT 2 CẠNH ----------
        p1, v1 = fit_line(side1)
        p2, v2 = fit_line(side2)

        # ---------- MEASURE ANGLE ----------
        angle = angle_between(v1, v2)

        # ---------- CREATE OBJECT ID (theo lưới không gian) ----------
        cx = int((x0 + x1) / 2)
        cy = int((y0 + y1) / 2)
        obj_id = f"{cx//80}_{cy//80}"

        if obj_id not in objects:
            objects[obj_id] = {
                "angle_buffer": deque(maxlen=2),
                "ok_streak": 0,
                "last_status": None,
                "last_color": (0,0,255)
            }

        obj = objects[obj_id]

        # ---------- BUFFER RIÊNG ----------
        obj["angle_buffer"].append(angle)
        angle_avg = float(np.mean(obj["angle_buffer"]))

        # ---------- INSTANT STATUS ----------
        if OK_MIN <= angle_avg <= OK_MAX:
            instant_status = "OK"
        elif angle_avg < NG_MIN or angle_avg > NG_MAX:
            instant_status = "NG"
        else:
            instant_status = "UNSURE"

        # ---------- CONFIRM LOGIC ----------
        if instant_status == "OK":
            obj["ok_streak"] += 1
        else:
            obj["ok_streak"] = 0

        if obj["ok_streak"] >= REQUIRE_OK_FRAMES:
            status = "OK"
            color = (0,255,0)
        elif instant_status == "NG":
            status = "NG"
            color = (0,0,255)
        else:
            if obj["last_status"] is not None:
                status = obj["last_status"]
                color = obj["last_color"]
            else:
                status = "NG"
                color = (0,0,255)

        obj["last_status"] = status
        obj["last_color"] = color

        # # ---------- DRAW ----------
        # cv2.rectangle(frame, (x0,y0), (x1,y1), color, 2)
        # cv2.putText(frame, f"{status} {angle_avg:.2f} deg",
        #             (x0, y0-10),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        draw_line(frame, (p1[0]+x0, p1[1]+y0), v1, color)
        draw_line(frame, (p2[0]+x0, p2[1]+y0), v2, color)

    # ---------- SHOW ----------
    cv2.imshow("90 Degree Inspection - Multi Object (HSV)", frame)
    cv2.imshow("Mask HSV", mask)

    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
