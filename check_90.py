# import cv2
# import numpy as np

# # ================= LOAD CALIB =================
# mtx = np.load("camera_mtx.npy")
# dist = np.load("camera_dist.npy")

# # ================= OPEN CAMERA =================
# cap = cv2.VideoCapture(1)   # camera USB

# if not cap.isOpened():
#     print("❌ Không mở được camera")
#     exit()

# # set độ phân giải nếu cần
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# print("✅ Camera opened")

# # ================= LOOP =================
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("❌ Không lấy được frame")
#         break

#     # ============ UNDISTORT ============
#     frame = cv2.undistort(frame, mtx, dist, None)

#     # ============ PREPROCESS ============
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     blur = cv2.GaussianBlur(gray, (5,5), 0)

#     # _, thresh = cv2.threshold(
#     #     blur, 127, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
#     # )
#     _, thresh = cv2.threshold(
#         blur, 100, 255, cv2.THRESH_BINARY)

#     # nếu nền sáng thì đảo ảnh
#     thresh = cv2.bitwise_not(thresh)

#     # morphology cho sạch nhiễu
#     # kernel = np.ones((5,5), np.uint8)
#     # thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

#     # ============ FIND CONTOURS ============
#     contours, _ = cv2.findContours(
#         thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
#     )

#     # ============ PROCESS EACH PRODUCT ============
#     for cnt in contours:
#         area = cv2.contourArea(cnt)

#         # lọc nhiễu theo diện tích
#         if area < 300 or area > 5000:
#             continue

#         # bounding box
#         x,y,w,h = cv2.boundingRect(cnt)

#         # ============ PCA đo góc ============
#         data = cnt.reshape(-1,2).astype(np.float32)
#         mean, eigenvectors = cv2.PCACompute(data, mean=None)

#         vx, vy = eigenvectors[0]
#         angle = np.degrees(np.arctan2(vy, vx))

#         angle = abs(angle)
#         if angle > 90:
#             angle = 180 - angle

#         # ============ OK / NG ============
#         error = abs(angle - 90)

#         if error <= 5:
#             status = "OK"
#             color = (0,255,0)
#         else:
#             status = "NG"
#             color = (0,0,255)

#         # ============ DRAW ============
#         cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
#         cv2.putText(frame, f"{status} {angle:.1f} deg",
#                     (x, y-10),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     0.6, color, 2)

#     # ============ SHOW ============
#     frame = cv2.resize(frame, (0,0), fx=0.5, fy=0.5)
#     thresh = cv2.resize(thresh, (0,0), fx=0.5, fy=0.5)
#     cv2.imshow("90 Degree Inspection", frame)
#     cv2.imshow("Threshold", thresh)

#     key = cv2.waitKey(1)
#     if key == 27:  # ESC
#         break

# # ================= CLEAN =================
# cap.release()
# cv2.destroyAllWindows()
















# import cv2
# import numpy as np

# # ================= LOAD CALIB =================
# mtx = np.load("camera_mtx.npy")
# dist = np.load("camera_dist.npy")

# # ================= OPEN CAMERA =================
# cap = cv2.VideoCapture(1)

# if not cap.isOpened():
#     print("❌ Không mở được camera")
#     exit()

# # set độ phân giải
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# print("✅ Camera opened")

# # ================= UTILS =================
# def line_length(l):
#     x1,y1,x2,y2 = l
#     return np.hypot(x2-x1, y2-y1)

# def angle_between_lines(l1, l2):
#     x1,y1,x2,y2 = l1
#     x3,y3,x4,y4 = l2

#     v1 = np.array([x2-x1, y2-y1], dtype=np.float32)
#     v2 = np.array([x4-x3, y4-y3], dtype=np.float32)

#     cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1)*np.linalg.norm(v2))
#     cos_theta = np.clip(cos_theta, -1.0, 1.0)

#     angle = np.degrees(np.arccos(cos_theta))
#     return angle

# # ================= LOOP =================
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("❌ Không lấy được frame")
#         break

#     # ============ UNDISTORT ============
#     frame = cv2.undistort(frame, mtx, dist, None)

#     # ============ PREPROCESS ============
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     blur = cv2.GaussianBlur(gray, (5,5), 0)

#     edges = cv2.Canny(blur, 50, 150)

#     kernel = np.ones((5,5), np.uint8)
#     edges = cv2.dilate(edges, kernel, iterations=2)
#     edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

#     # ============ FIND CONTOURS ============
#     contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#     # ============ PROCESS EACH OBJECT ============
#     for cnt in contours:
#         area = cv2.contourArea(cnt)
#         if area < 300:   # lọc nhiễu nhỏ
#             continue

#         x,y,w,h = cv2.boundingRect(cnt)

#         roi = edges[y:y+h, x:x+w]

#         # ===== HOUGH LINE =====
#         lines = cv2.HoughLinesP(
#             roi,
#             rho=1,
#             theta=np.pi/180,
#             threshold=50,
#             minLineLength=30,
#             maxLineGap=10
#         )

#         if lines is None or len(lines) < 2:
#             continue

#         # chuyển về tọa độ global
#         lines = [ [l[0][0]+x, l[0][1]+y, l[0][2]+x, l[0][3]+y] for l in lines ]

#         # lấy 2 line dài nhất
#         lines = sorted(lines, key=line_length, reverse=True)
#         line1 = lines[0]
#         line2 = lines[1]

#         # ===== TÍNH GÓC =====
#         angle = angle_between_lines(line1, line2)

#         # ===== OK / NG =====
#         error = abs(angle - 90)

#         if error <= 5:
#             status = "OK"
#             color = (0,255,0)
#         else:
#             status = "NG"
#             color = (0,0,255)

#         # ===== DRAW =====
#         cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)

#         cv2.line(frame, (line1[0],line1[1]), (line1[2],line1[3]), (255,0,0), 2)
#         cv2.line(frame, (line2[0],line2[1]), (line2[2],line2[3]), (0,255,0), 2)

#         cv2.putText(frame, f"{status} {angle:.1f} deg",
#                     (x, y-10),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     0.6, color, 2)

#     # ============ SHOW ============
#     cv2.imshow("90 Degree Inspection", frame)
#     cv2.imshow("Edges", edges)

#     key = cv2.waitKey(1)
#     if key == 27:  # ESC
#         break

# # ================= CLEAN =================
# cap.release()
# cv2.destroyAllWindows()













# import cv2
# import numpy as np

# # ================= LOAD CALIB =================
# mtx = np.load("camera_mtx.npy")
# dist = np.load("camera_dist.npy")

# # ================= OPEN CAMERA =================
# cap = cv2.VideoCapture(1)
# if not cap.isOpened():
#     print("❌ Không mở được camera")
#     exit()

# # set độ phân giải (nên đúng với lúc calib)
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1024)

# print("✅ Camera opened")

# # ================= UTILS =================
# def line_length(l):
#     x1,y1,x2,y2 = l
#     return np.hypot(x2-x1, y2-y1)

# def angle_between_lines(l1, l2):
#     x1,y1,x2,y2 = l1
#     x3,y3,x4,y4 = l2

#     v1 = np.array([x2-x1, y2-y1], dtype=np.float32)
#     v2 = np.array([x4-x3, y4-y3], dtype=np.float32)

#     cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1)*np.linalg.norm(v2))
#     cos_theta = np.clip(cos_theta, -1.0, 1.0)

#     return np.degrees(np.arccos(cos_theta))

# # ================= LOOP =================
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("❌ Không lấy được frame")
#         break

#     # ============ UNDISTORT ============
#     frame = cv2.undistort(frame, mtx, dist, None)

#     # ============ PREPROCESS ============
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     blur = cv2.GaussianBlur(gray, (5,5), 0)

#     edges = cv2.Canny(blur, 50, 150)

#     # làm dày biên cho Hough ổn định
#     kernel = np.ones((5,5), np.uint8)
#     edges = cv2.dilate(edges, kernel)
#     edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

#     # ============ FIND CONTOURS (để lấy ROI) ============
#     contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#     for cnt in contours:
#         area = cv2.contourArea(cnt)
#         if area < 1:  # lọc nhiễu nhỏ
#             continue

#         x,y,w,h = cv2.boundingRect(cnt)
#         roi = edges[y:y+h, x:x+w]

#         # ===== HOUGH LINE =====
#         # lines = cv2.HoughLinesP(
#         #     roi,
#         #     rho=1,
#         #     theta=np.pi/180,
#         #     threshold=40,
#         #     minLineLength=40,
#         #     maxLineGap=10
#         # )
#         lines = cv2.HoughLinesP(
#             roi,
#             rho=1,
#             theta=np.pi/180,
#             threshold=25,   
#             minLineLength=20,
#             maxLineGap=10
#         )

#         if lines is None:
#             continue

#         # chuyển về tọa độ global
#         lines = [ [l[0][0]+x, l[0][1]+y, l[0][2]+x, l[0][3]+y] for l in lines ]

#         # ===== phân nhóm theo hướng =====
#         horizontals = []
#         verticals = []

#         for l in lines:
#             x1,y1,x2,y2 = l
#             ang = abs(np.degrees(np.arctan2(y2-y1, x2-x1)))

#             # gần ngang
#             if ang < 30 or ang > 150:
#                 horizontals.append(l)
#             # gần dọc
#             elif 60 < ang < 120:
#                 verticals.append(l)

#         if len(horizontals) == 0 or len(verticals) == 0:
#             continue

#         # ===== chọn line dài nhất mỗi nhóm =====
#         line_h = max(horizontals, key=line_length)
#         line_v = max(verticals, key=line_length)

#         # ===== đo góc thật =====
#         angle = angle_between_lines(line_h, line_v)

#         # ===== OK / NG =====
#         error = abs(angle - 90)

#         if error <= 5:
#             status = "OK"
#             color = (0,255,0)
#         else:
#             status = "NG"
#             color = (0,0,255)

#         # ===== DRAW =====
#         cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)

#         # vẽ 2 cạnh
#         cv2.line(frame, (line_h[0],line_h[1]), (line_h[2],line_h[3]), (255,0,0), 2)
#         cv2.line(frame, (line_v[0],line_v[1]), (line_v[2],line_v[3]), (0,255,0), 2)

#         cv2.putText(frame, f"{status} {angle:.1f} deg",
#                     (x, y-10),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     0.6, color, 2)

#     # ============ SHOW ============
#     # frame = cv2.resize(frame, (0,0), fx=0.5, fy=0.5)
#     # edges = cv2.resize(edges, (0,0), fx=0.5, fy=0.5)
    
#     cv2.imshow("90 Degree Inspection", frame)
#     cv2.imshow("Edges", edges)

#     key = cv2.waitKey(1)
#     if key == 27:  # ESC
#         break

# # ================= CLEAN =================
# cap.release()
# cv2.destroyAllWindows()









# import cv2
# import numpy as np
# from collections import deque

# # ================= LOAD CALIB =================
# mtx = np.load("camera_mtx.npy")
# dist = np.load("camera_dist.npy")

# # ================= OPEN CAMERA =================
# cap = cv2.VideoCapture(1)
# if not cap.isOpened():
#     print("❌ Không mở được camera")
#     exit()

# # set đúng resolution lúc calib
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1024)

# print("✅ Camera opened")

# # ================= BUFFER CHỐNG NHẢY =================
# angle_buffer = deque(maxlen=10)

# # ================= UTILS =================
# def line_length(l):
#     x1,y1,x2,y2 = l
#     return np.hypot(x2-x1, y2-y1)

# def angle_between_lines(l1, l2):
#     x1,y1,x2,y2 = l1
#     x3,y3,x4,y4 = l2

#     v1 = np.array([x2-x1, y2-y1], dtype=np.float32)
#     v2 = np.array([x4-x3, y4-y3], dtype=np.float32)

#     cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1)*np.linalg.norm(v2))
#     cos_theta = np.clip(cos_theta, -1.0, 1.0)

#     return np.degrees(np.arccos(cos_theta))

# def is_horizontal(l):
#     x1,y1,x2,y2 = l
#     ang = abs(np.degrees(np.arctan2(y2-y1, x2-x1)))
#     return ang < 15 or ang > 165

# def is_vertical(l):
#     x1,y1,x2,y2 = l
#     ang = abs(np.degrees(np.arctan2(y2-y1, x2-x1)))
#     return 75 < ang < 105

# # ================= LOOP =================
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("❌ Không lấy được frame")
#         break

#     # ============ UNDISTORT ============
#     frame = cv2.undistort(frame, mtx, dist, None)

#     # ============ PREPROCESS ============
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     blur = cv2.GaussianBlur(gray, (5,5), 0)

#     edges = cv2.Canny(blur, 40, 120)

#     kernel = np.ones((3,3), np.uint8)
#     edges = cv2.dilate(edges, kernel, iterations=2)
#     edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

#     # ============ FIND CONTOURS ============
#     contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#     for cnt in contours:
#         area = cv2.contourArea(cnt)
#         if area < 200:
#             continue

#         x,y,w,h = cv2.boundingRect(cnt)

#         # padding ROI
#         pad = 10
#         x0 = max(x-pad, 0)
#         y0 = max(y-pad, 0)
#         x1 = min(x+w+pad, edges.shape[1])
#         y1 = min(y+h+pad, edges.shape[0])

#         roi = edges[y0:y1, x0:x1]

#         # ============ HOUGH ============
#         lines = cv2.HoughLinesP(
#             roi,
#             rho=1,
#             theta=np.pi/180,
#             threshold=25,
#             minLineLength=20,
#             maxLineGap=10
#         )

#         if lines is None:
#             continue

#         # về tọa độ global
#         lines = [[l[0][0]+x0, l[0][1]+y0, l[0][2]+x0, l[0][3]+y0] for l in lines]

#         horizontals = []
#         verticals = []

#         for l in lines:
#             if is_horizontal(l):
#                 horizontals.append(l)
#             elif is_vertical(l):
#                 verticals.append(l)

#         if len(horizontals) == 0 or len(verticals) == 0:
#             print("❌ Không đủ line ngang hoặc dọc")
#             continue

#         # lấy line dài nhất mỗi nhóm
#         line_h = max(horizontals, key=line_length)
#         line_v = max(verticals, key=line_length)

#         # kiểm tra độ dài
#         if line_length(line_h) < 30 or line_length(line_v) < 30:
#             print("❌ Không đủ độ dài line")
#             continue

#         # ============ TÍNH GÓC ============
#         angle = angle_between_lines(line_h, line_v)

#         # lưu buffer chống nhảy
#         angle_buffer.append(angle)
#         angle_avg = np.mean(angle_buffer)

#         # ============ OK / NG ============
#         error = abs(angle_avg - 90)

#         if error <= 5:
#             status = "OK"
#             color = (0,255,0)
#         else:
#             status = "NG"
#             color = (0,0,255)

#         # ============ DRAW ============
#         cv2.rectangle(frame, (x0,y0), (x1,y1), color, 2)

#         cv2.line(frame, (line_h[0],line_h[1]), (line_h[2],line_h[3]), (255,0,0), 2)
#         cv2.line(frame, (line_v[0],line_v[1]), (line_v[2],line_v[3]), (0,255,0), 2)

#         cv2.putText(frame, f"{status} {angle_avg:.1f} deg",
#                     (x0, y0-10),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     0.6, color, 2)

#     # ============ SHOW ============
#     cv2.imshow("90 Degree Inspection", frame)
#     cv2.imshow("Edges", edges)

#     key = cv2.waitKey(1)
#     if key == 27:  # ESC
#         break

# # ================= CLEAN =================
# cap.release()
# cv2.destroyAllWindows()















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
def line_length(l):
    x1,y1,x2,y2 = l
    return np.hypot(x2-x1, y2-y1)

def line_angle(l):
    x1,y1,x2,y2 = l
    ang = abs(np.degrees(np.arctan2(y2-y1, x2-x1)))
    return ang

def angle_between_lines(l1, l2):
    x1,y1,x2,y2 = l1
    x3,y3,x4,y4 = l2

    v1 = np.array([x2-x1, y2-y1], dtype=np.float32)
    v2 = np.array([x4-x3, y4-y3], dtype=np.float32)

    cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1)*np.linalg.norm(v2))
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    return np.degrees(np.arccos(cos_theta))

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

    edges = cv2.Canny(blur, 30, 100)

    kernel = np.ones((5,5), np.uint8)
    edges = cv2.dilate(edges, kernel)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    # ============ FIND CONTOURS (để lấy ROI) ============
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 200:   # lọc nhiễu nhỏ
            continue

        x,y,w,h = cv2.boundingRect(cnt)

        # padding ROI
        pad = 10
        x0 = max(x-pad, 0)
        y0 = max(y-pad, 0)
        x1 = min(x+w+pad, edges.shape[1])
        y1 = min(y+h+pad, edges.shape[0])

        roi = edges[y0:y1, x0:x1]

        # ============ HOUGH ============
        lines = cv2.HoughLinesP(
            roi,
            rho=1,
            theta=np.pi/180,
            threshold=20,
            minLineLength=15,
            maxLineGap=10
        )

        if lines is None:
            continue

        # đưa về tọa độ global
        lines = [[l[0][0]+x0, l[0][1]+y0, l[0][2]+x0, l[0][3]+y0] for l in lines]

        # ============ TẠO DANH SÁCH ỨNG VIÊN ============
        candidates = []
        for l in lines:
            ang = line_angle(l)
            length = line_length(l)
            if length > 20:   # bỏ line quá ngắn
                candidates.append((l, ang, length))

        if len(candidates) < 2:
            continue

        # ============ TÌM CẶP LINE GẦN VUÔNG NHẤT ============
        best_pair = None
        best_error = 999

        for i in range(len(candidates)):
            for j in range(i+1, len(candidates)):
                ang1 = candidates[i][1]
                ang2 = candidates[j][1]

                diff = abs(ang1 - ang2)
                diff = min(diff, 180 - diff)  # chuẩn hóa về 0–90

                err = abs(diff - 90)

                if err < best_error:
                    best_error = err
                    best_pair = (candidates[i][0], candidates[j][0])

        if best_pair is None:
            continue

        line1, line2 = best_pair

        # ============ ĐO GÓC THẬT ============
        angle = angle_between_lines(line1, line2)

        # lưu buffer chống nhảy
        angle_buffer.append(angle)
        angle_avg = np.mean(angle_buffer)

        # ============ OK / NG ============
        error = abs(angle_avg - 90)

        if error <= 5:
            status = "OK"
            color = (0,255,0)
        else:
            status = "NG"
            color = (0,0,255)

        # ============ DRAW ============
        cv2.rectangle(frame, (x0,y0), (x1,y1), color, 2)

        # vẽ 2 cạnh được chọn
        cv2.line(frame, (line1[0],line1[1]), (line1[2],line1[3]), (255,0,0), 2)
        cv2.line(frame, (line2[0],line2[1]), (line2[2],line2[3]), (0,255,0), 2)

        cv2.putText(frame, f"{status} {angle_avg:.1f} deg",
                    (x0, y0-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2)

    # ============ SHOW ============
    cv2.imshow("90 Degree Inspection", frame)
    cv2.imshow("Edges", edges)

    key = cv2.waitKey(1)
    if key == 27:  # ESC
        break

# ================= CLEAN =================
cap.release()
cv2.destroyAllWindows()



































