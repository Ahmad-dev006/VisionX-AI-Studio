import cv2
import numpy as np


def hsv_segmentation(image_rgb, lower_hsv=(35, 40, 40), upper_hsv=(85, 255, 255), watershed=False):
    rgb = np.asarray(image_rgb, dtype=np.uint8).copy()
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lower = np.array(lower_hsv, dtype=np.uint8)
    upper = np.array(upper_hsv, dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    segmented = cv2.bitwise_and(rgb, rgb, mask=mask)

    if watershed:
        segmented = watershed_segmentation(rgb, mask)

    mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    return mask_rgb, segmented


def watershed_segmentation(image_rgb, mask):
    try:
        mask = np.asarray(mask)
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)
        kernel = np.ones((3, 3), np.uint8)
        sure_bg = cv2.dilate(mask, kernel, iterations=2)
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        threshold = max(0.2 * distance.max(), 1.0)
        _, sure_fg = cv2.threshold(distance, threshold, 255, cv2.THRESH_BINARY)
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        cv2.watershed(bgr, markers)
        result = image_rgb.copy()
        result[markers == -1] = (255, 50, 50)
        return result
    except cv2.error:
        return cv2.bitwise_and(image_rgb, image_rgb, mask=mask)
