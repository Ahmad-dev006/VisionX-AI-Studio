"""ImageNet and dataset label mapping helpers."""


def imagenet_name_matches_dataset(predicted_name, folder_name):
    """Match only an exact folder name to an ImageNet category synonym.

    Broad substring matching can falsely equate unrelated folder names with
    ImageNet labels, so it is intentionally not used.
    """
    folder = folder_name.lower().replace("_", " ").strip()
    for category_name in predicted_name.lower().replace("_", " ").split(","):
        if folder == category_name.strip():
            return True
    return False


def validate_imagenet_dataset(class_names, categories):
    """Return dataset folders supported by, and missing from, ImageNet labels."""
    supported = []
    unsupported = []
    for class_name in class_names:
        if any(imagenet_name_matches_dataset(category, class_name) for category in categories):
            supported.append(class_name)
        else:
            unsupported.append(class_name)
    return supported, unsupported
