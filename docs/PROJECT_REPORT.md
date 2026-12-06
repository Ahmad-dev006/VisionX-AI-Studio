# VisionX AI Studio — Project Report

## 1. Introduction

VisionX AI Studio is a local, Streamlit-based Computer Vision laboratory designed for university-level learning and practical experimentation. It provides classical image processing, classical CV algorithms, pretrained image classification, benchmarking, YOLO object detection, and educational content in one CPU-friendly application.

## 2. Problem Statement

Computer Vision students often need separate tools for image inspection, classical algorithms, pretrained models, evaluation, and conceptual learning. VisionX combines these areas without requiring cloud services during normal operation. Heavy online model downloads are only used explicitly for initial weight setup.

## 3. Objectives

The project aims to provide a local dashboard, reproducible image tools, real CPU inference, honest result reporting, educational explanations, viva preparation, and simple benchmark exports. It avoids fabricated results and separates dataset-level metrics from single-image confidence.

## 4. Proposed System

The system is a Python 3.12 Streamlit application. Uploaded images remain local. Algorithm modules operate on NumPy/OpenCV arrays. AI classification uses torchvision pretrained weights. Detection uses a local YOLOv8n weight file. Benchmark exports are stored under `outputs/benchmarks/`.

## 5. System Architecture

- `app.py`: navigation and Streamlit pages
- `modules/image_processing`: Phase 2 operations
- `modules/cv_algorithms`: edge, threshold, segmentation, contour, Hough, and feature algorithms
- `modules/ai_models`: classification preprocessing, model loading, and metrics
- `modules/benchmark`: timing, exports, and evaluation helpers
- `modules/detection`: YOLO weight management and inference
- `modules/learning`: topic data, workflows, quiz, and viva content
- `models/pretrained`: local pretrained weights
- `outputs/benchmarks`: benchmark exports

## 6. Technologies Used

Python 3.12, Streamlit, Pillow, NumPy, OpenCV, PyTorch CPU build, torchvision, scikit-learn, and Ultralytics are used. All operations are designed for Windows and CPU inference. The application can remain offline after dependencies and required weights are available locally.

## 7. Module Descriptions

The dashboard presents module status and navigation. The Image Processing Lab supports upload, grayscale, channels, brightness, contrast, gamma, filters, sharpening, resizing, histograms, equalization, and CLAHE. The CV Algorithm Lab includes Canny, Sobel, Laplacian, thresholding, HSV/watershed segmentation, contours, Hough transforms, Harris, ORB, and SIFT where supported.

The AI Model Arena supports MobileNetV3 Small and ResNet18 with downloaded weights and can evaluate class-folder datasets only when labels correspond exactly to supported model classes. Benchmark & Evaluation measures repeated CPU latency and classical processing time, and exports data. Detection & Live Vision uses YOLOv8n for image detection and browser-camera snapshots. Learn & Explore provides searchable topics, demonstrations, viva preparation, and a quiz.

## 8. Classical Computer Vision Techniques

The implementation uses spatial convolution and filtering, gradient operators, thresholding, color-space conversion, morphology, contour extraction, geometric transforms, feature keypoints, and histogram operations. These algorithms operate locally and do not require pretrained neural-network weights.

## 9. AI Models and Transfer Learning

Transfer learning reuses pretrained visual features instead of training from scratch. MobileNetV3 Small is a lightweight ImageNet classifier. ResNet18 uses residual connections. EfficientNet-B0 is supported in the model manager but requires explicit downloaded weights. YOLOv8n provides pretrained object detection.

Confidence for a single prediction is not dataset-level accuracy. Accuracy and other classification metrics require genuine labeled samples and compatible labels.

## 10. Object Detection

YOLOv8n predicts class probabilities and bounding boxes. Detection UI displays confidence, IoU filtering, class filtering, coordinates, object counts, inference time, and annotated output. No detection accuracy claims are made without labeled ground-truth bounding boxes.

## 11. Benchmarking and Evaluation

The benchmark module performs warm-up runs and repeated measurements. It reports average, minimum, maximum, and output metrics. Classically processed images have no accuracy claim. Dataset evaluation uses `accuracy`, precision, recall, F1-score, per-class results, and a confusion matrix when labels are valid.

## 12. Testing and Verification

Compilation, unit tests, import tests, invalid upload tests, metric tests, benchmark timing tests, CSV/JSON exports, Streamlit startup, page rendering, classification inference, and YOLO inference were tested at relevant stages. Browser webcam hardware was not fully available for an end-to-end camera-permission test.

## 13. Limitations

- EfficientNet-B0 weights are not guaranteed to be available.
- Webcam support is browser snapshot-based rather than a persistent desktop video loop.
- Custom datasets require exact ImageNet-compatible class labels for valid pretrained classifier evaluation.
- Timing varies with CPU load and resolution.
- SIFT depends on OpenCV build support.
- No real detection ground-truth dataset was supplied.

## 14. Conclusion

VisionX provides a complete local learning and experimentation platform across seven implemented phases. It clearly separates real measurements and real model outputs from unavailable features and unsupported evaluation.

## 15. Future Work

Potential future work includes YOLO dataset evaluation, continuous webcam streams, finer label mapping, model fine-tuning, additional benchmarking devices, and deployment packaging. These items are outside the submitted implementation.
