"""
Vision-Based Target Tracking with PID Control
Author: Mehmet Tavlı
Description:
- Red object detection using OpenCV
- Target tracking with PI/PID control
- Designed for UAV yaw control logic
"""
import cv2
import numpy as np
import time

cap = cv2.VideoCapture(0)

# ===== PID PARAMETERS =====
Kp = 0.005
Ki = 0.0001
Kd = 0.002

integral_error = 0
prev_error = 0
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    screen_center_x = w // 2

    # BGR → HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # ===== RED COLOR RANGE (2 PART) =====
    lower_red1 = (0, 80, 50)
    upper_red1 = (10, 255, 255)
    lower_red2 = (170, 80, 50)
    upper_red2 = (179, 255, 255)

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.bitwise_or(mask1, mask2)

    # MORPHOLOGY
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # FIND CONTOURS
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    largest_contour = None
    max_area = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > max_area:
            max_area = area
            largest_contour = cnt

    if largest_contour is not None and max_area > 300:
        x, y, w_box, h_box = cv2.boundingRect(largest_contour)
        cx = x + w_box // 2

        cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
        cv2.circle(frame, (cx, y + h_box // 2), 5, (0, 0, 255), -1)

        # ===== ERROR =====
        error = cx - screen_center_x

        # ===== TIME =====
        current_time = time.time()
        dt = current_time - prev_time
        prev_time = current_time

        if dt == 0:
            continue

        # ===== PID TERMS =====
        integral_error += error * dt
        derivative = (error - prev_error) / dt
        prev_error = error

        # ===== PID OUTPUT =====
        control_output = (
            Kp * error +
            Ki * integral_error +
            Kd * derivative
        )

        # ===== DISPLAY =====
        cv2.putText(frame, f"Error: {int(error)}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, f"Integral: {integral_error:.2f}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.putText(frame, f"Derivative: {derivative:.2f}", (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

        cv2.putText(frame, f"Control: {control_output:.3f}", (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # CENTER LINE
    cv2.line(frame, (screen_center_x, 0), (screen_center_x, h), (255, 255, 0), 2)

    cv2.imshow("Camera", frame)
    cv2.imshow("Mask", mask)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
