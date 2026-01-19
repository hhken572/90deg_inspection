import cv2
import numpy as np
from collections import deque

# ================= LOAD CALIB =================
mtx = np.load("camera_mtx.npy")
dist = np.load("camera_dist.npy")

# ================= OPEN CAMERA =================
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("❌ Không mở được camera")
    exit()

# set đúng resolution lúc calib
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1024)

print("✅ Camera opened")

# ================= BUFFER CHỐNG NHẢY =================
angle_buffer = deque(maxlen=10)   # trung bình 10 frame

# ================= UTILS =================
def angle_between(v1, v2):
    v1 = v1.astype(np.float32)
    v2 = v2.astype(np.float32)
    v1 = v1 / (np.linalg.norm(v1) + 1e-9)
    v2 = v2 / (np.linalg.norm(v2) + 1e-9)
    dot = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))

def fit_line(points_xy):
    vx, vy, x0, y0 = cv2.fitLine(points_xy, cv2.DIST_L2, 0, 0.01, 0.01)
    v = np.array([float(vx), float(vy)], dtype=np.float32)
    p0 = np.array([float(x0), float(y0)], dtype=np.float32)
    v = v / (np.linalg.norm(v) + 1e-9)
    return p0, v

def draw_line(img, p0, v, color, L=200, thickness=2):
    x1, y1 = int(p0[0] - v[0]*L), int(p0[1] - v[1]*L)
    x2, y2 = int(p0[0] + v[0]*L), int(p0[1] + v[1]*L)
    cv2.line(img, (x1,y1), (x2,y2), color, thickness)

# ================= LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Không lấy được frame")
        break

    # ============ UNDISTORT ============
    frame = cv2.undistort(frame, mtx, dist, None)

    # ============ PREPROCESS ============
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    edges = cv2.Canny(blur, 40, 120)

    kernel = np.ones((3,3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    # ============ FIND CONTOURS (để lấy ROI) ============
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 400:   # lọc nhiễu nhỏ
            continue

        x,y,w,h = cv2.boundingRect(cnt)

        # padding ROI
        pad = 10
        x0 = max(x-pad, 0)
        y0 = max(y-pad, 0)
        x1 = min(x+w+pad, edges.shape[1])
        y1 = min(y+h+pad, edges.shape[0])

        roi_edges = edges[y0:y1, x0:x1]

        # ============ FIND CONTOUR TRONG ROI ============
        cnts_roi, _ = cv2.findContours(roi_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts_roi:
            continue

        cnt_roi = max(cnts_roi, key=cv2.contourArea)
        if cv2.contourArea(cnt_roi) < 300:
            continue

        # Lấy toàn bộ điểm biên thật
        pts = cnt_roi.reshape(-1,2).astype(np.float32)

        # ============ TÌM GÓC L BẰNG APPROX POLY ============
        peri = cv2.arcLength(cnt_roi, True)
        eps = 0.02 * peri
        approx = cv2.approxPolyDP(cnt_roi, eps, True)

        if len(approx) < 3:
            continue

        ap = approx.reshape(-1,2)

        def internal_angle(p_prev, p, p_next):
            return angle_between((p_prev-p).astype(np.float32), (p_next-p).astype(np.float32))

        best_corner = None
        best_ang = 1e9
        for i in range(len(ap)):
            ang = internal_angle(ap[i-1], ap[i], ap[(i+1)%len(ap)])
            if ang < best_ang:
                best_ang = ang
                best_corner = ap[i]

        corner = best_corner.astype(np.float32)

        # ============ TÁCH CONTOUR THÀNH 2 NHÁNH (KMEANS THEO HƯỚNG) ============
        vec = pts - corner[None, :]
        r = np.linalg.norm(vec, axis=1)
        keep = r > 8.0
        pts_k = pts[keep]
        vec_k = vec[keep]
        r_k = r[keep]

        if len(pts_k) < 120:  # cần đủ điểm cho 2 nhánh
            continue

        u = vec_k / (r_k[:,None] + 1e-9)   # hướng đơn vị từ góc L
        Z = u.astype(np.float32)

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
        _, labels, _ = cv2.kmeans(Z, 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
        labels = labels.reshape(-1)

        side1 = pts_k[labels == 0]
        side2 = pts_k[labels == 1]

        if len(side1) < 60 or len(side2) < 60:
            continue

        # ============ FIT LINE CHO MỖI CẠNH (RANSAC) ============
        p01, v1 = fit_line(side1)
        p02, v2 = fit_line(side2)

        # ============ ĐO GÓC ============
        angle = angle_between(v1, v2)

        # chống nhảy số
        angle_buffer.append(angle)
        angle_avg = float(np.mean(angle_buffer))

        # ============ OK / NG ============
        error = abs(angle_avg - 90.0)
        if error <= 5.0:
            status = "OK"
            color = (0,255,0)
        else:
            status = "NG"
            color = (0,0,255)

        # ============ DRAW ============
        cv2.rectangle(frame, (x0,y0), (x1,y1), color, 2)
        cv2.putText(frame, f"{status} {angle_avg:.1f} deg",
                    (x0, y0-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2)

        # vẽ 2 cạnh đã fit (quy về tọa độ global)
        draw_line(frame, (p01[0]+x0, p01[1]+y0), v1, (255,0,0))
        draw_line(frame, (p02[0]+x0, p02[1]+y0), v2, (0,255,0))
        cv2.circle(frame, (int(corner[0]+x0), int(corner[1]+y0)), 5, (0,0,255), -1)

    # ============ SHOW ============
    cv2.imshow("90 Degree Inspection (fitLine)", frame)
    cv2.imshow("Edges", edges)

    key = cv2.waitKey(1)
    if key == 27:  # ESC
        break

# ================= CLEAN =================
cap.release()
cv2.destroyAllWindows()
