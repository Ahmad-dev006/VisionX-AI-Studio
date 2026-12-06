import time

import torch

from .preprocessing import image_to_tensor


def classify_image(model, categories, pil_image, top_k=5):
    tensor = image_to_tensor(pil_image)
    start = time.perf_counter()
    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    values, indices = torch.topk(probabilities, k=min(top_k, probabilities.numel()))
    predictions = []
    for value, index in zip(values.tolist(), indices.tolist()):
        predictions.append({"class": categories[index], "confidence": float(value)})
    return predictions, elapsed_ms
