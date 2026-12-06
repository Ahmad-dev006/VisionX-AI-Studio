import cv2
import numpy as np


def threshold_image(image_rgb, method, threshold=127, maximum=255, block_size=11, c_value=2):
    gray = cv2.cvtColor(np.asarray(image_rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    threshold = max(0, min(255, int(threshold)))
    maximum = max(1, min(255, int(maximum)))

    if method == "Binary Thresholding":
        _, result = cv2.threshold(gray, threshold, maximum, cv2.THRESH_BINARY)
    elif method == "Binary Inverse Thresholding":
        _, result = cv2.threshold(gray, threshold, maximum, cv2.THRESH_BINARY_INV)
    elif method == "Adaptive Mean Thresholding":
        block_size = odd_block(block_size)
        result = cv2.adaptiveThreshold(gray, maximum, cv2.ADAPTIVE_THRESH_MEAN_C,
                                       cv2.THRESH_BINARY, block_size, int(c_value))
    elif method == "Adaptive Gaussian Thresholding":
        block_size = odd_block(block_size)
        result = cv2.adaptiveThreshold(gray, maximum, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, block_size, int(c_value))
    else:
        _, result = cv2.threshold(gray, 0, maximum, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return cv2.cvtColor(result, cv2.COLOR_GRAY2RGB)


def odd_block(value):
    value = max(3, min(99, int(value)))
    if value % 2 == 0:
        value += 1
    return value
