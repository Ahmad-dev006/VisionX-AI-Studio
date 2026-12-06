import cv2
import numpy as np


def harris_corners(image_rgb, block_size=2, k_size=3, k=0.04, threshold=0.01):
    rgb = np.asarray(image_rgb, dtype=np.uint8).copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    block_size = max(2, min(31, int(block_size)))
    k_size = max(1, min(31, int(k_size)))
    if k_size % 2 == 0:
        k_size += 1
    response = cv2.cornerHarris(gray, block_size, k_size, float(k))
    response = cv2.dilate(response, None)
    output = rgb.copy()
    count = int(np.count_nonzero(response > float(threshold) * response.max()))
    output[response > float(threshold) * response.max()] = (255, 80, 80)
    return output, count


def orb_features(image_rgb, maximum_features=500, scale_factor=1.2):
    rgb = np.asarray(image_rgb, dtype=np.uint8).copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    scale_factor = max(1.1, min(2.0, float(scale_factor)))
    orb = cv2.ORB_create(nfeatures=max(1, int(maximum_features)), scaleFactor=scale_factor)
    keypoints = orb.detect(gray, None)
    output = cv2.drawKeypoints(rgb, keypoints, None,
                               color=(80, 220, 255), flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)
    return output, len(keypoints)


def sift_features(image_rgb):
    if not hasattr(cv2, "SIFT_create"):
        return None, 0, "SIFT is unavailable in this OpenCV build."
    rgb = np.asarray(image_rgb, dtype=np.uint8).copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create()
    keypoints = sift.detect(gray, None)
    output = cv2.drawKeypoints(rgb, keypoints, None,
                               color=(80, 220, 255), flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)
    return output, len(keypoints), None
