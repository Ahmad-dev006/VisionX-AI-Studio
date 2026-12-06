import cv2
import numpy as np


def grayscale_histogram(image: np.ndarray):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    values = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    return {"Gray": values.tolist()}


def rgb_histograms(image: np.ndarray):
    output = {}
    for name, channel in (("Red", 0), ("Green", 1), ("Blue", 2)):
        values = cv2.calcHist([image], [channel], None, [256], [0, 256]).flatten()
        output[name] = values.tolist()
    return output
