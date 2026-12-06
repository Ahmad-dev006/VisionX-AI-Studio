import cv2
import numpy as np


def create_workflow_diagram(topic):
    workflows = {
        "Canny Edge Detection": ["RGB to grayscale", "Gaussian noise reduction", "Calculate gradients", "Nonmaximum suppression", "Hysteresis thresholding"],
        "Sobel": ["RGB to grayscale", "Convolve with X/Y Sobel kernel", "Take absolute or combined magnitude", "Convert to 8-bit image"],
        "Hough Lines": ["Edge detection", "Map edge points to (rho, theta)", "Accumulate votes", "Select peaks as lines"],
        "ORB": ["Convert to grayscale", "Detect FAST keypoints", "Measure orientation", "Create binary descriptors"],
        "YOLO Detection": ["Resize image", "Run convolutional network", "Predict boxes and class probabilities", "Apply confidence and IoU filtering"],
    }
    return workflows.get(topic, ["Input image", "Convert or transform", "Apply selected operation", "Inspect measured result"])


def rgb_channel_demo(image_rgb):
    image = np.asarray(image_rgb, dtype=np.uint8).copy()
    zeros = np.zeros_like(image[:, :, 0])
    return cv2.merge([image[:, :, 0], zeros, zeros]), cv2.merge([zeros, image[:, :, 1], zeros]), cv2.merge([zeros, zeros, image[:, :, 2]])
