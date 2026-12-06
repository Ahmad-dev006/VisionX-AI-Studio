from typing import Tuple

import cv2
import numpy as np


def pil_to_rgb_array(image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def apply_brightness(image: np.ndarray, value: int) -> np.ndarray:
    return cv2.convertScaleAbs(image, alpha=1.0, beta=int(value))


def apply_contrast(image: np.ndarray, value: float) -> np.ndarray:
    return cv2.convertScaleAbs(image, alpha=float(value), beta=0)


def apply_inversion(image: np.ndarray) -> np.ndarray:
    return cv2.bitwise_not(image)


def apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    gamma = max(0.1, float(gamma))
    table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)])
    return cv2.LUT(image, table.astype(np.uint8))


def apply_gaussian_blur(image: np.ndarray, kernel: int) -> np.ndarray:
    kernel = _odd_kernel(kernel)
    return cv2.GaussianBlur(image, (kernel, kernel), 0)


def apply_median_blur(image: np.ndarray, kernel: int) -> np.ndarray:
    kernel = _odd_kernel(kernel)
    return cv2.medianBlur(image, kernel)


def apply_average_blur(image: np.ndarray, kernel: int) -> np.ndarray:
    kernel = _odd_kernel(kernel)
    return cv2.blur(image, (kernel, kernel))


def apply_bilateral_filter(image: np.ndarray, diameter: int, sigma_color: float, sigma_space: float) -> np.ndarray:
    diameter = max(1, min(15, int(diameter)))
    return cv2.bilateralFilter(image, diameter, float(sigma_color), float(sigma_space))


def apply_sharpen(image: np.ndarray) -> np.ndarray:
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(image, -1, kernel)


def rgb_to_grayscale(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def rgb_channel_separation(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    zeros = np.zeros_like(image[:, :, 0])
    red = cv2.merge([image[:, :, 0], zeros, zeros])
    green = cv2.merge([zeros, image[:, :, 1], zeros])
    blue = cv2.merge([zeros, zeros, image[:, :, 2]])
    return red, green, blue


def resize_image(image: np.ndarray, width: int, height: int, maintain_ratio: bool,
                 interpolation: str) -> np.ndarray:
    original_height, original_width = image.shape[:2]
    width = max(1, int(width))
    height = max(1, int(height))

    if maintain_ratio:
        scale = min(width / original_width, height / original_height)
        width = max(1, int(round(original_width * scale)))
        height = max(1, int(round(original_height * scale)))

    methods = {
        "Nearest Neighbor": cv2.INTER_NEAREST,
        "Bilinear": cv2.INTER_LINEAR,
        "Bicubic": cv2.INTER_CUBIC,
    }
    return cv2.resize(image, (width, height), interpolation=methods.get(interpolation, cv2.INTER_LINEAR))


def histogram_equalization(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    equalized = cv2.equalizeHist(gray)
    return cv2.cvtColor(equalized, cv2.COLOR_GRAY2RGB)


def clahe_enhancement(image: np.ndarray, clip_limit: float, tile_grid: int) -> np.ndarray:
    tile_grid = max(2, int(tile_grid))
    clahe = cv2.createCLAHE(clipLimit=max(0.1, float(clip_limit)), tileGridSize=(tile_grid, tile_grid))
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _odd_kernel(kernel: int) -> int:
    kernel = max(1, int(kernel))
    if kernel % 2 == 0:
        kernel += 1
    return kernel
