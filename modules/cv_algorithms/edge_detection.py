import cv2
import numpy as np


def to_bgr(image_rgb):
    return cv2.cvtColor(np.asarray(image_rgb, dtype=np.uint8).copy(), cv2.COLOR_RGB2BGR)


def to_rgb(image_bgr):
    return cv2.cvtColor(np.asarray(image_bgr, dtype=np.uint8).copy(), cv2.COLOR_BGR2RGB)


def gray(image_rgb):
    return cv2.cvtColor(np.asarray(image_rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)


def canny(image_rgb, minimum=50, maximum=150):
    minimum = max(0, min(255, int(minimum)))
    maximum = max(minimum, min(255, int(maximum)))
    edges = cv2.Canny(gray(image_rgb), minimum, maximum)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)


def sobel(image_rgb, axis="X", kernel_size=3):
    kernel_size = odd_kernel(kernel_size)
    gray_image = gray(image_rgb)
    if axis == "X":
        result = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=kernel_size)
    elif axis == "Y":
        result = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=kernel_size)
    else:
        dx = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=kernel_size)
        dy = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=kernel_size)
        result = cv2.magnitude(dx, dy)
    result = cv2.convertScaleAbs(result)
    return cv2.cvtColor(result, cv2.COLOR_GRAY2RGB)


def laplacian(image_rgb, kernel_size=3):
    kernel_size = odd_kernel(kernel_size)
    result = cv2.Laplacian(gray(image_rgb), cv2.CV_64F, ksize=kernel_size)
    result = cv2.convertScaleAbs(result)
    return cv2.cvtColor(result, cv2.COLOR_GRAY2RGB)


def odd_kernel(value):
    value = max(1, min(31, int(value)))
    if value % 2 == 0:
        value += 1
    return value
