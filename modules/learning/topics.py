TOPICS = {
    "Image Processing": {
        "RGB and grayscale images": "RGB stores red, green, and blue intensity channels. Grayscale stores luminance as one intensity value from dark to bright.",
        "Image channels": "Each channel contains a separate intensity array. OpenCV and NumPy images use RGB or BGR depending on conversion boundaries.",
        "Brightness and contrast": "Brightness adds or subtracts an offset: Iout = clip(Iin + beta). Contrast scales intensity: Iout = clip(alpha * Iin).",
        "Gamma correction": "Gamma correction applies Iout = Iin^(1/gamma). Gamma below 1 brightens midtones; gamma above 1 darkens them.",
        "Image resizing and interpolation": "Nearest neighbor repeats nearby pixels, bilinear averages two axes, and bicubic uses a wider polynomial neighborhood.",
        "Gaussian, Median, Bilateral and Average filters": "Gaussian and average blur smooth neighborhoods. Median replaces with the neighborhood median and is useful for impulse noise. Bilateral smooths while preserving strong edges.",
        "Sharpening": "Sharpening emphasizes differences between neighboring pixels using a convolution kernel such as [0,-1,0;-1,5,-1;0,-1,0].",
        "Histograms": "A histogram counts pixels in intensity bins. A grayscale histogram has bins 0–255; RGB histograms count each channel separately.",
        "Histogram equalization": "Equalization redistributes grayscale intensity values to improve global contrast.",
        "CLAHE": "CLAHE performs local adaptive equalization with contrast limiting to reduce noise amplification.",
    },
    "Classical Computer Vision": {
        "Edge detection": "Edge detection identifies rapid intensity changes that often correspond to boundaries.",
        "Canny algorithm": "Canny uses gradient calculation, nonmaximum suppression, and hysteresis thresholding to produce connected edges.",
        "Sobel operator": "Sobel calculates directional image gradients along X, Y, or both directions.",
        "Laplacian": "Laplacian uses a second derivative to highlight regions of rapid intensity change.",
        "Thresholding": "Thresholding converts grayscale pixels to binary foreground/background values using a boundary.",
        "Adaptive thresholding": "Adaptive thresholding calculates a local threshold from each neighborhood rather than using one global value.",
        "Otsu's method": "Otsu automatically chooses a threshold by minimizing within-class intensity variance.",
        "HSV color segmentation": "HSV separates hue, saturation, and value, making color ranges easier to isolate.",
        "Image masks": "A binary mask marks permitted pixels. It can select or remove regions from an original image.",
        "Watershed segmentation": "Watershed floods intensity regions from seeds and detects boundaries between touching objects.",
        "Contours and shape analysis": "Contours are boundary curves. Area, perimeter, bounding boxes, and convex hull describe detected shapes.",
        "Hough line and circle detection": "Hough transforms vote for geometric parameter combinations representing lines or circles.",
        "Harris corner detection": "Harris measures local gradient variation to find stable corner responses.",
        "ORB and SIFT feature detection": "ORB is a fast binary feature detector. SIFT finds scale-invariant keypoints where OpenCV support is available.",
    },
    "Deep Learning and AI": {
        "What is Computer Vision?": "Computer Vision lets software interpret or measure visual information from images and video.",
        "Machine Learning vs Deep Learning": "Machine learning uses learned patterns and may use handcrafted features. Deep learning learns hierarchical features through neural networks.",
        "Image classification": "Classification assigns a whole-image probability distribution over known classes.",
        "Object detection": "Object detection predicts both object classes and bounding-box locations.",
        "CNN fundamentals": "Convolutional neural networks use convolution, activation, pooling, and learned feature hierarchies.",
        "Transfer learning": "Transfer learning adapts knowledge from pretrained weights rather than training every feature detector from scratch.",
        "ImageNet pretrained models": "ImageNet weights learn general visual features from a large labeled image dataset.",
        "MobileNetV3 Small": "A compact mobile-oriented architecture optimized for reduced parameters and computation.",
        "ResNet18": "A residual network uses skip connections to help deep feature representations train reliably.",
        "EfficientNet-B0": "EfficientNet scales width, depth, and resolution with a compound scaling approach.",
        "YOLO object detection": "YOLO predicts detections in a single neural-network pass and draws bounding boxes and class probabilities.",
        "Confidence scores": "Confidence expresses model certainty for a single prediction or box; it is not dataset accuracy.",
        "Inference time": "Inference time measures processing latency for a run. It is usually reported separately from model accuracy.",
        "Dataset-level accuracy vs single-image confidence": "Accuracy is computed over labeled samples. A confidence score describes one result and cannot prove overall correctness.",
        "Precision, recall, F1-score, confusion matrix": "Precision, recall, F1, and confusion matrix summarize labeled classification performance and common error patterns.",
        "Benchmarking and model comparison": "Benchmarks compare repeated real measurements such as latency. They should not claim a model is more accurate without valid evaluation data.",
    },
}


def search_topics(query):
    query = query.strip().lower()
    matches = []
    for section, topics in TOPICS.items():
        for title, description in topics.items():
            if not query or query in title.lower() or query in description.lower() or query in section.lower():
                matches.append((section, title, description))
    return matches
