from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


def calculate_metrics(true_labels, predicted_labels, class_names):
    accuracy = float(accuracy_score(true_labels, predicted_labels))
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels, predicted_labels, labels=class_names, zero_division=0
    )
    per_class = {}
    for index, name in enumerate(class_names):
        per_class[name] = {
            "Precision": float(precision[index]),
            "Recall": float(recall[index]),
            "F1-score": float(f1[index]),
            "Support": int(support[index]),
        }
    matrix_labels = list(class_names)
    if any(label not in matrix_labels for label in predicted_labels):
        matrix_labels.append("Outside dataset classes")
    matrix = confusion_matrix(true_labels, predicted_labels, labels=matrix_labels)
    return {
        "accuracy": accuracy,
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "per_class": per_class,
        "confusion_matrix": matrix,
        "class_names": class_names,
        "confusion_matrix_labels": matrix_labels,
    }
