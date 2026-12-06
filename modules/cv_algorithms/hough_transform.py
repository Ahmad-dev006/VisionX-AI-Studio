import cv2
import numpy as np


def hough_lines(image_rgb, threshold=100, minimum_length=50, maximum_gap=10, probabilistic=True):
    rgb = np.asarray(image_rgb, dtype=np.uint8).copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    output = rgb.copy()
    count = 0

    if probabilistic:
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                                threshold=max(1, int(threshold)),
                                minLineLength=max(1, int(minimum_length)),
                                maxLineGap=max(1, int(maximum_gap)))
        if lines is not None:
            count = len(lines)
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(output, (x1, y1), (x2, y2), (255, 80, 80), 2)
    else:
        lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=max(1, int(threshold)))
        if lines is not None:
            count = len(lines)
            for rho_theta in lines:
                rho, theta = rho_theta[0]
                cos_t, sin_t = np.cos(theta), np.sin(theta)
                x0, y0 = cos_t * rho, sin_t * rho
                pt1 = (int(x0 + 1000 * (-sin_t)), int(y0 + 1000 * cos_t))
                pt2 = (int(x0 - 1000 * (-sin_t)), int(y0 - 1000 * cos_t))
                cv2.line(output, pt1, pt2, (255, 80, 80), 2)

    return output, count


def hough_circles(image_rgb, minimum_distance=20, edge_threshold=100,
                  accumulator_threshold=30, minimum_radius=5, maximum_radius=50):
    rgb = np.asarray(image_rgb, dtype=np.uint8).copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 5)
    minimum_distance = max(1, int(minimum_distance))
    edge_threshold = max(1, int(edge_threshold))
    accumulator_threshold = max(1, int(accumulator_threshold))
    minimum_radius = max(1, int(minimum_radius))
    maximum_radius = max(minimum_radius + 1, int(maximum_radius))
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2,
                               minDist=minimum_distance,
                               param1=edge_threshold,
                               param2=accumulator_threshold,
                               minRadius=minimum_radius,
                               maxRadius=maximum_radius)
    output = rgb.copy()
    count = 0
    if circles is not None:
        circles = np.uint16(np.around(circles))
        count = circles.shape[1]
        for x, y, radius in circles[0]:
            cv2.circle(output, (int(x), int(y)), int(radius), (80, 220, 255), 2)
            cv2.circle(output, (int(x), int(y)), 2, (255, 80, 80), 3)
    return output, count
