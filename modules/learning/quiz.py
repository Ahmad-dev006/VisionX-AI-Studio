QUIZ_QUESTIONS = [
    {
        "question": "What does a grayscale image normally store?",
        "options": ["Hue, saturation and value", "Only luminance/intensity", "Only X and Y edge gradients", "Three random channels"],
        "answer": 1,
        "explanation": "Grayscale represents intensity with one channel, typically ranging from 0 to 255.",
    },
    {
        "question": "Which Canny stage removes locally non-maximum gradient responses?",
        "options": ["Nonmaximum suppression", "Gaussian dilation", "Histogram equalization", "Convex hull construction"],
        "answer": 0,
        "explanation": "Canny performs gradient calculation, nonmaximum suppression, and hysteresis thresholding.",
    },
    {
        "question": "What is the main purpose of bilateral filtering?",
        "options": ["Always invert colors", "Smooth while preserving edges", "Detect circles", "Convert to HSV"],
        "answer": 1,
        "explanation": "Bilateral filtering considers spatial and intensity similarity, so it preserves strong boundaries.",
    },
    {
        "question": "Which model is used for YOLO detection in this project?",
        "options": ["YOLOv8 nano", "VGG16", "EfficientNet-B7", "ResNet152"],
        "answer": 0,
        "explanation": "The project uses explicitly downloaded YOLOv8 nano pretrained weights.",
    },
    {
        "question": "Why can single-image confidence not prove model accuracy?",
        "options": ["Confidence values are always random", "It does not compare predictions with ground truth across a dataset", "It only applies to YOLO", "Confidence replaces precision"],
        "answer": 1,
        "explanation": "Accuracy requires labeled dataset evaluation; confidence describes one prediction's probability estimate.",
    },
    {
        "question": "What does IoU evaluate in object detection?",
        "options": ["Image brightness", "Overlap between predicted and ground-truth boxes", "Number of CPU cores", "Class recall only"],
        "answer": 1,
        "explanation": "Intersection over Union measures overlap between two bounding boxes.",
    },
    {
        "question": "Which metric balances precision and recall?",
        "options": ["F1-score", "Inference time", "Image width", "Kernel size"],
        "answer": 0,
        "explanation": "F1-score is the harmonic mean of precision and recall.",
    },
    {
        "question": "What is the purpose of CLAHE?",
        "options": ["Generate random features", "Adaptively enhance local contrast", "Remove all color channels", "Replace edge detection"],
        "answer": 1,
        "explanation": "CLAHE performs local histogram equalization with contrast limiting.",
    },
]


def validate_quiz():
    required = {"question", "options", "answer", "explanation"}
    for index, item in enumerate(QUIZ_QUESTIONS):
        if not required.issubset(item):
            raise ValueError(f"Quiz item {index} is incomplete")
        if not 0 <= item["answer"] < len(item["options"]):
            raise ValueError(f"Quiz item {index} has an invalid answer")
    return len(QUIZ_QUESTIONS)
