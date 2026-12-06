import shutil
import zipfile
from pathlib import Path

from PIL import Image

from .label_mapping import imagenet_name_matches_dataset, validate_imagenet_dataset
from .metrics import calculate_metrics


def extract_dataset_zip(uploaded_file, destination):
    destination = Path(destination)
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    with zipfile.ZipFile(uploaded_file) as archive:
        for member in archive.namelist():
            target = (destination / member).resolve()
            if destination.resolve() not in target.parents:
                continue
            if member.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("wb") as output:
                    output.write(source.read())
    return destination


def discover_class_images(dataset_directory, limit_per_class=20, include_total=False):
    root = Path(dataset_directory)
    if not root.exists():
        raise ValueError("Dataset directory does not exist.")

    direct_class_names = sorted([path.name for path in root.iterdir() if path.is_dir()])
    if not direct_class_names:
        raise ValueError("No class folders were found. Create folders such as tabby or golden retriever.")
    if len(direct_class_names) == 1:
        only_directory = root / direct_class_names[0]
        nested_names = sorted([path.name for path in only_directory.iterdir() if path.is_dir()])
        if nested_names:
            root = only_directory
    supported = {".jpg", ".jpeg", ".png"}
    class_names = sorted([path.name for path in root.iterdir() if path.is_dir()])
    if not class_names:
        raise ValueError("No class folders were found. Create folders such as cats, dogs, and flowers.")

    records = []
    total_discovered = 0
    for class_name in class_names:
        images = sorted([
            path for path in (root / class_name).iterdir()
            if path.is_file() and path.suffix.lower() in supported
        ])
        total_discovered += len(images)
        for image_path in images[:limit_per_class]:
            records.append((str(image_path), class_name))
    if include_total:
        return class_names, records, total_discovered
    return class_names, records


def evaluate_classification_records(records, class_names, categories, predict_image,
                                    progress_callback=None, total_discovered=None):
    """Evaluate every discovered sample, reporting label and image failures."""
    records = list(records)
    if total_discovered is None:
        total_discovered = len(records)
    if total_discovered < len(records):
        raise ValueError("Total discovered image count cannot be smaller than selected records.")

    limit_skipped = total_discovered - len(records)
    limit_reason = "Not selected because of the per-class sample limit."
    result = {
        "total_discovered": total_discovered,
        "selected_for_evaluation": len(records),
        "successfully_evaluated": 0,
        "failed_images": 0,
        "skipped_images": limit_skipped,
        "skipped_reasons": {},
        "skipped_details": [],
        "unsupported_classes": [],
        "metrics": None,
    }
    if limit_skipped:
        result["skipped_reasons"][limit_reason] = limit_skipped

    _, unsupported = validate_imagenet_dataset(class_names, categories)
    if unsupported:
        result["unsupported_classes"] = unsupported
        reason = "Evaluation blocked because one or more dataset classes are unsupported."
        if records:
            result["skipped_images"] += len(records)
            result["skipped_reasons"][reason] = len(records)
            result["skipped_details"] = [
                {"Sample": Path(image_path).name, "Reason": reason}
                for image_path, _ in records
            ]
        return result

    true_labels = []
    predicted_labels = []
    for index, (image_path, true_class) in enumerate(records):
        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            predicted_name = predict_image(image)
            if not isinstance(predicted_name, str) or not predicted_name.strip():
                raise ValueError("The classifier returned no class label.")

            predicted_class = next(
                (name for name in class_names
                 if imagenet_name_matches_dataset(predicted_name, name)),
                None,
            )
            true_labels.append(true_class)
            predicted_labels.append(predicted_class or "Outside dataset classes")
            result["successfully_evaluated"] += 1
        except Exception as exc:
            result["failed_images"] += 1
            reason = f"{type(exc).__name__}: {exc}"
            result["skipped_reasons"][reason] = result["skipped_reasons"].get(reason, 0) + 1
            result["skipped_details"].append(
                {"Sample": Path(image_path).name, "Reason": reason}
            )

        if progress_callback is not None:
            progress_callback(index + 1, len(records))

    result["skipped_images"] = result["total_discovered"] - result["successfully_evaluated"]
    if true_labels:
        result["metrics"] = calculate_metrics(true_labels, predicted_labels, class_names)
    return result
