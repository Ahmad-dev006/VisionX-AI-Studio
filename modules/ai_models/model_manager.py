from pathlib import Path

import torch
import torchvision


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = PROJECT_ROOT / "models" / "pretrained"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "MobileNetV3 Small": "mobilenet_v3_small",
    "ResNet18": "resnet18",
    "EfficientNet-B0": "efficientnet_b0",
}
WEIGHT_FILES = {
    "MobileNetV3 Small": "mobilenet_v3_small.pth",
    "ResNet18": "resnet18.pth",
    "EfficientNet-B0": "efficientnet_b0.pth",
}


def weight_path(model_name):
    return WEIGHTS_DIR / WEIGHT_FILES[model_name]


def weight_status(model_name):
    path = weight_path(model_name)
    return path.exists() and path.stat().st_size > 1024 * 1024


def weights_and_builder(model_name):
    if model_name == "MobileNetV3 Small":
        weights = torchvision.models.MobileNet_V3_Small_Weights.DEFAULT
        return weights, torchvision.models.mobilenet_v3_small
    if model_name == "ResNet18":
        weights = torchvision.models.ResNet18_Weights.DEFAULT
        return weights, torchvision.models.resnet18
    weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT
    return weights, torchvision.models.efficientnet_b0


def load_local_model(model_name):
    if not weight_status(model_name):
        raise FileNotFoundError("Pretrained weights are missing. Use the explicit download setup button.")

    weights, builder = weights_and_builder(model_name)
    model = builder(weights=None)
    state = torch.load(weight_path(model_name), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, list(weights.meta["categories"])


def download_weights(model_name, progress_callback=None):
    weights, _ = weights_and_builder(model_name)
    state = weights.get_state_dict(progress=progress_callback is not None)
    path = weight_path(model_name)
    temporary = path.with_suffix(".download")
    torch.save(state, temporary)
    if temporary.stat().st_size <= 1024 * 1024:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("Downloaded weight file is unexpectedly small.")
    temporary.replace(path)
    return path
