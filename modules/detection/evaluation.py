def detection_evaluation_notice():
    return (
        "No dataset-level detection accuracy is reported. Image upload provides inference and "
        "confidence values only. mAP, precision, recall, and accuracy require compatible "
        "ground-truth bounding boxes and a valid detection-evaluation dataset."
    )
