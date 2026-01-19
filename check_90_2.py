import cv2
import numpy as np
from collections import deque

# # ================= LOAD CALIB =================
# mtx = np.load("camera_mtx.npy")
# dist = np.load("camera_dist.npy")

# ================= OPEN CAMERA =================
OK_MIN = 88
OK_MAX = 92

NG_MIN = 87
NG_MAX = 93

REQUIRE_OK_FRAMES = 5   # cần 5 frame OK liên tiếp

ok_streak = 0
last_status = None
last_color = (0,0,255)



cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("❌ Không mở được camera")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("✅ Camera opened")

# ================= BUFFER CHỐNG NHẢY =================
angle_buffer = deque(maxlen=2)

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

# ================= LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # frame = cv2.undistort(frame, mtx, dist, None)

    # # ---------- PREPROCESS ----------
    # gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # blur = cv2.GaussianBlur(gray, (5,5), 0)
    # edges = cv2.Canny(blur, 40, 120)

    # kernel = np.ones((3,3), np.uint8)
    # edges = cv2.dilate(edges, kernel, iterations=1)
    # edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    _, binary = cv2.threshold(
        blur, 100, 255,
        cv2.THRESH_BINARY_INV)

    kernel = np.ones((3,3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)


    # ---------- FIND ROI ----------
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        if cv2.contourArea(cnt) < 400:
            continue

        x,y,w,h = cv2.boundingRect(cnt)
        pad = 10
        x0 = max(x-pad, 0)
        y0 = max(y-pad, 0)
        x1 = min(x+w+pad, frame.shape[1])
        y1 = min(y+h+pad, frame.shape[0])

        roi_edges = binary[y0:y1, x0:x1]

        # ---------- FIND CONTOUR IN ROI ----------
        cnts_roi, _ = cv2.findContours(roi_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts_roi:
            continue

        cnt_roi = max(cnts_roi, key=cv2.contourArea)
        if cv2.contourArea(cnt_roi) < 300:
            continue

        pts = cnt_roi.reshape(-1,2).astype(np.float32)

        # ---------- PCA SPLIT ----------
        mean, eigenvectors = cv2.PCACompute(pts, mean=None)
        v_main = eigenvectors[0]  # trục dài nhất

        proj = (pts - mean) @ v_main.reshape(2,1)
        proj = proj.flatten()

        mid = np.median(proj)
        side1 = pts[proj > mid]
        side2 = pts[proj <= mid]

        if len(side1) < 60 or len(side2) < 60:
            continue

        # ---------- FIT 2 CẠNH ----------
        p1, v1 = fit_line(side1)
        p2, v2 = fit_line(side2)

        # ---------- ĐO GÓC ----------
        angle = angle_between(v1, v2)
        angle_buffer.append(angle)
        angle_avg = np.mean(angle_buffer)

        # # ---------- OK / NG ----------
        # error = abs(angle_avg - 90)
        # if error <= 2:
        #     status = "OK"
        #     color = (0,255,0)
        # else:
        #     status = "NG"
        #     color = (0,0,255)


        # xác định trạng thái tức thời
        if OK_MIN <= angle_avg <= OK_MAX:
            instant_status = "OK"
        elif angle_avg < NG_MIN or angle_avg > NG_MAX:
            instant_status = "NG"
        else:
            instant_status = "UNSURE"   # vùng lấp lửng

        if instant_status == "OK":
            ok_streak += 1
        else:
            ok_streak = 0   # chỉ cần 1 frame lệch là reset

        # Chỉ khi đủ 5 frame OK liên tiếp mới xác nhận OK
        if ok_streak >= REQUIRE_OK_FRAMES:
            status = "OK"
            color = (0,255,0)

        elif instant_status == "NG":
            status = "NG"
            color = (0,0,255)

        else:
            # vùng lấp lửng → giữ trạng thái cũ
            if last_status is not None:
                status = last_status
                color = last_color
            else:
                status = "NG"
                color = (0,0,255)

        last_status = status
        last_color = color



        # ---------- DRAW ----------
        cv2.rectangle(frame, (x0,y0), (x1,y1), color, 2)
        cv2.putText(frame, f"{status} {angle_avg:.2f} deg",
                    (x0, y0-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        draw_line(frame, (p1[0]+x0, p1[1]+y0), v1, (255,0,255)) #đường màu tím đậm
        draw_line(frame, (p2[0]+x0, p2[1]+y0), v2, (255,0,255)) #đường màu tím đậm

    # ---------- SHOW ----------
    #phóng to ảnh 2 lần
    frame = cv2.resize(frame, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    binary = cv2.resize(binary, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    cv2.imshow("90 Degree Inspection (Industrial)", frame)
    cv2.imshow("Edges", binary)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
