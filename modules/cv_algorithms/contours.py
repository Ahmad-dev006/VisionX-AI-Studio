import cv2
import numpy as np


def analyze_contours(image_rgb, threshold=127, maximum_area=None, minimum_area=100, show_hull=True):
    rgb = np.asarray(image_rgb, dtype=np.uint8).copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(gray, max(0, min(255, int(threshold))), 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    image_area = rgb.shape[0] * rgb.shape[1]
    maximum_area = image_area if maximum_area is None else max(minimum_area, int(maximum_area))
    filtered = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if minimum_area <= area <= maximum_area:
            filtered.append(contour)

    output = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
    visualization = rgb.copy()
    cv2.drawContours(visualization, filtered, -1, (50, 220, 120), 2)

    records = []
    for contour in filtered:
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        x, y, width, height = cv2.boundingRect(contour)
        cv2.rectangle(visualization, (x, y), (x + width, y + height), (70, 130, 255), 2)
        if show_hull:
            hull = cv2.convexHull(contour)
            cv2.drawContours(visualization, [hull], -1, (180, 100, 255), 1)
        records.append({"Area": area, "Perimeter": perimeter,
                        "Width": width, "Height": height,
                        "Bounding box": f"{width} × {height} px"})

    return visualization, output, records
