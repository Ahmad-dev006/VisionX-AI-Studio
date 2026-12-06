from modules.ai_models.metrics import calculate_metrics
from modules.ai_models.label_mapping import (
    imagenet_name_matches_dataset,
    validate_imagenet_dataset,
)


def evaluate_mapped_predictions(true_labels, predicted_labels, class_names):
    if not true_labels:
        raise ValueError("No labeled samples could be mapped to supported class names.")
    return calculate_metrics(true_labels, predicted_labels, class_names)
