import time

import cv2
import numpy as np

from modules.ai_models.classification import classify_image


def benchmark_model(model_name, model, categories, pil_image, warmup=1, repeats=5):
    timings = []
    predictions = None
    for _ in range(max(0, int(warmup))):
        classify_image(model, categories, pil_image, 5)
    for _ in range(max(1, int(repeats))):
        predictions, elapsed = classify_image(model, categories, pil_image, 5)
        timings.append(float(elapsed))
    return {
        "Model": model_name,
        "Availability": "Ready",
        "Average ms": round(sum(timings) / len(timings), 3),
        "Minimum ms": round(min(timings), 3),
        "Maximum ms": round(max(timings), 3),
        "Top prediction": predictions[0]["class"] if predictions else "Unavailable",
        "Top confidence %": round(predictions[0]["confidence"] * 100, 3) if predictions else 0.0,
        "Warm-up runs": int(warmup),
        "Measured runs": len(timings),
    }


def benchmark_classical(algorithm, rgb_image, parameters=None):
    parameters = parameters or {}
    rgb = np.asarray(rgb_image, dtype=np.uint8).copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    start = time.perf_counter()

    if algorithm == "Canny":
        minimum = int(parameters.get("Minimum", 50))
        maximum = int(parameters.get("Maximum", 150))
        output = cv2.Canny(gray, minimum, maximum)
        metric_name = "Edge pixels"
        metric_value = int(np.count_nonzero(output))
    elif algorithm == "Sobel":
        kernel = int(parameters.get("Kernel", 3))
        if kernel % 2 == 0:
            kernel += 1
        result = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=kernel)
        output = cv2.convertScaleAbs(result)
        metric_name = "Mean Sobel response"
        metric_value = round(float(output.mean()), 3)
    elif algorithm == "Laplacian":
        kernel = int(parameters.get("Kernel", 3))
        if kernel % 2 == 0:
            kernel += 1
        result = cv2.Laplacian(gray, cv2.CV_64F, ksize=kernel)
        output = cv2.convertScaleAbs(result)
        metric_name = "Mean Laplacian response"
        metric_value = round(float(output.mean()), 3)
    elif algorithm == "Thresholding":
        threshold = int(parameters.get("Threshold", 127))
        maximum = int(parameters.get("Maximum", 255))
        _, output = cv2.threshold(gray, threshold, maximum, cv2.THRESH_BINARY)
        metric_name = "Foreground pixels"
        metric_value = int(np.count_nonzero(output))
    elif algorithm == "ORB":
        maximum_features = int(parameters.get("Maximum features", 500))
        orb = cv2.ORB_create(nfeatures=maximum_features)
        output = orb.detect(gray, None)
        metric_name = "Keypoints"
        metric_value = len(output)
    elif algorithm == "SIFT":
        if not hasattr(cv2, "SIFT_create"):
            elapsed = (time.perf_counter() - start) * 1000
            return {"Algorithm": algorithm, "Time ms": round(elapsed, 3),
                    "Output metric": "Unavailable", "Availability": "SIFT unavailable"}
        sift = cv2.SIFT_create()
        output = sift.detect(gray, None)
        metric_name = "Keypoints"
        metric_value = len(output)
    elif algorithm == "Hough Lines":
        edges = cv2.Canny(gray, 50, 150)
        threshold = int(parameters.get("Threshold", 100))
        lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=max(1, threshold))
        metric_name = "Lines"
        metric_value = 0 if lines is None else len(lines)
    elif algorithm == "Probabilistic Hough Lines":
        edges = cv2.Canny(gray, 50, 150)
        threshold = int(parameters.get("Threshold", 100))
        minimum_length = int(parameters.get("Minimum length", 50))
        maximum_gap = int(parameters.get("Maximum gap", 10))
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                                threshold=max(1, threshold),
                                minLineLength=max(1, minimum_length),
                                maxLineGap=max(1, maximum_gap))
        metric_name = "Line segments"
        metric_value = 0 if lines is None else len(lines)
    elif algorithm == "Hough Circles":
        blurred = cv2.medianBlur(gray, 5)
        circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1.2,
                                   minDist=int(parameters.get("Minimum distance", 20)),
                                   param1=int(parameters.get("Edge threshold", 100)),
                                   param2=int(parameters.get("Accumulator", 30)),
                                   minRadius=int(parameters.get("Minimum radius", 5)),
                                   maxRadius=int(parameters.get("Maximum radius", 50)))
        metric_name = "Circles"
        metric_value = 0 if circles is None else circles.shape[1]
    else:
        raise ValueError(f"Unsupported benchmark algorithm: {algorithm}")

    elapsed = (time.perf_counter() - start) * 1000
    return {"Algorithm": algorithm, "Time ms": round(elapsed, 3),
            metric_name: metric_value, "Availability": "Ready"}
