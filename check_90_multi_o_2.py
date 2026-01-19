import cv2
import numpy as np
from collections import deque

# ================= PARAMS =================
OK_MIN = 88.5
OK_MAX = 91.5
NG_MIN = 88
NG_MAX = 92

REQUIRE_OK_FRAMES = 5
MIN_SIDE_POINTS = 60

# ================= CAMERA =================
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("❌ Không mở được camera")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
print("✅ Camera opened")

# ================= MULTI OBJECT MEMORY =================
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

def draw_line(img, p, v, color, L=100):
    x1 = int(p[0] - v[0]*L)
    y1 = int(p[1] - v[1]*L)
    x2 = int(p[0] + v[0]*L)
    y2 = int(p[1] + v[1]*L)
    cv2.line(img, (x1,y1), (x2,y2), color, 2)

# ================= TRACKBAR =================
def nothing(x):
    pass

cv2.namedWindow("Control", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Control", 400, 300)

cv2.createTrackbar("Thresh", "Control", 100, 255, nothing)
cv2.createTrackbar("Kernel", "Control", 3, 15, nothing)
cv2.createTrackbar("MinArea", "Control", 400, 5000, nothing)

# ================= LOOP =================
while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    if not ret:
        break

    # ---------- READ TRACKBAR ----------
    thresh_val = cv2.getTrackbarPos("Thresh", "Control")
    kernel_size = cv2.getTrackbarPos("Kernel", "Control")
    MIN_AREA = cv2.getTrackbarPos("MinArea", "Control")

    if kernel_size < 1:
        kernel_size = 1
    if kernel_size % 2 == 0:
        kernel_size += 1

    # ---------- PREPROCESS (Binary) ----------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    _, binary = cv2.threshold(blur, thresh_val, 255, cv2.THRESH_BINARY_INV)

    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    # ---------- FIND CONTOURS (MULTI OBJECT) ----------
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        if cv2.contourArea(cnt) < MIN_AREA:
            continue

        x,y,w,h = cv2.boundingRect(cnt)
        pad = 10
        x0 = max(x-pad, 0)
        y0 = max(y-pad, 0)
        x1 = min(x+w+pad, frame.shape[1])
        y1 = min(y+h+pad, frame.shape[0])

        roi = binary[y0:y1, x0:x1]

        # ---------- FIND CONTOUR IN ROI ----------
        cnts_roi, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts_roi:
            continue

        cnt_roi = max(cnts_roi, key=cv2.contourArea)
        if cv2.contourArea(cnt_roi) < MIN_AREA:
            continue

        pts = cnt_roi.reshape(-1,2).astype(np.float32)

        # ---------- PCA SPLIT ----------
        mean, eigenvectors = cv2.PCACompute(pts, mean=None)
        v_main = eigenvectors[0]

        proj = (pts - mean) @ v_main.reshape(2,1)
        proj = proj.flatten()

        mid = np.median(proj)
        side1 = pts[proj > mid]
        side2 = pts[proj <= mid]

        if len(side1) < MIN_SIDE_POINTS or len(side2) < MIN_SIDE_POINTS:
            continue

        # ---------- FIT ----------
        p1, v1 = fit_line(side1)
        p2, v2 = fit_line(side2)

        # ---------- MEASURE ----------
        angle = angle_between(v1, v2)

        # ---------- OBJECT ID ----------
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

        # ---------- BUFFER ----------
        obj["angle_buffer"].append(angle)
        angle_avg = np.mean(obj["angle_buffer"])

        # ---------- INSTANT STATUS ----------
        if OK_MIN <= angle_avg <= OK_MAX:
            instant_status = "OK"
        elif angle_avg < NG_MIN or angle_avg > NG_MAX:
            instant_status = "NG"
        else:
            instant_status = "UNSURE"

        # ---------- CONFIRM ----------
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

        # ---------- DRAW ----------
        cv2.rectangle(frame, (x0,y0), (x1,y1), color, 2)
        cv2.putText(frame, f"{status} {angle_avg:.2f} deg",
                    (x0, y0-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        draw_line(frame, (p1[0]+x0, p1[1]+y0), v1, color)
        draw_line(frame, (p2[0]+x0, p2[1]+y0), v2, color)

    # ---------- SHOW ----------
    cv2.imshow("90 Degree Inspection - Multi Object", frame)
    cv2.imshow("Binary", binary)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
