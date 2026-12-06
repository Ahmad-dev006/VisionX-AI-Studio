# VisionX AI Studio

VisionX AI Studio is a local Streamlit Computer Vision learning and experimentation platform for Windows and Python 3.12. It combines image processing, classical Computer Vision algorithms, pretrained classification, CPU benchmarking, YOLO object detection, and interactive learning in an offline-oriented application.

## Presentation Theme

The application uses a professional light theme with off-white backgrounds, white cards, navy text, blue accents, subtle borders, and soft shadows.

## Project Objectives

- Provide a consistent dashboard for classical and AI-assisted vision experiments.
- Use CPU-friendly algorithms and pretrained models on an 8 GB RAM laptop.
- Separate single-image predictions from valid dataset-level evaluation.
- Preserve real, local processing and avoid fabricated model results.
- Support academic explanation, viva preparation, and project demonstration.

## Major Features

- Modern light VisionX dashboard and sidebar navigation
- JPG, JPEG, and PNG upload and metadata inspection
- RGB, grayscale, filtering, enhancement, resizing, histograms, equalization, and CLAHE
- Canny, Sobel, Laplacian, thresholding, HSV segmentation, watershed, contours, Hough, Harris, ORB, and SIFT tools
- CPU pretrained MobileNetV3 Small and ResNet18 classification
- Top-5 confidence display and model comparison
- Repeated model timing and classical CV timing
- Valid ImageNet-compatible dataset evaluation workflow
- YOLOv8n image detection and browser-camera snapshots
- Searchable learning content, viva questions, demos, and quiz

## Module List

1. **Dashboard** — Overview and navigation.
2. **Image Processing Lab** — Upload and basic image processing.
3. **CV Algorithm Lab** — Classical CV techniques.
4. **AI Model Arena** — Pretrained ImageNet classifiers.
5. **Benchmark & Evaluation** — CPU timing and dataset metrics.
6. **Detection & Live Vision** — YOLOv8n detection and camera snapshots.
7. **Learn & Explore** — Educational content and viva preparation.

## Technology Stack

- Python 3.12
- Streamlit
- Pillow
- NumPy
- OpenCV
- PyTorch CPU build
- torchvision
- scikit-learn
- Ultralytics

## Project Architecture

- `app.py` — Streamlit page routing and UI
- `modules/image_processing/` — Image operations and histograms
- `modules/cv_algorithms/` — Classical algorithms
- `modules/ai_models/` — Classification and dataset evaluation
- `modules/benchmark/` — Benchmark execution, metrics, storage, and reports
- `modules/detection/` — YOLO weight management and inference
- `modules/learning/` — Educational topics, workflows, viva, and quiz
- `models/pretrained/` — Local pretrained weights
- `datasets/` — Optional local dataset storage
- `outputs/benchmarks/` — Exported benchmark results
- `tests/` — Automated unit and smoke tests
- `docs/` — Academic report and presentation guide

## Python 3.12 Setup

```powershell
cd D:\VisionX-AI-Studio
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Launch

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

The app normally opens on `http://localhost:8501`.

## GitHub and Streamlit Community Cloud Deployment

The application entry point is `app.py`. To prepare a simple course demonstration:

1. Create a GitHub repository and add the project files from this folder.
2. Include these existing model files at their current paths:
   - `models/pretrained/mobilenet_v3_small.pth`
   - `models/pretrained/resnet18.pth`
   - `models/pretrained/yolov8n.pt`
3. Keep `.venv`, secrets, datasets, outputs, and temporary files out of the repository; `.gitignore` excludes these.
4. In Streamlit Community Cloud, create an app from the repository, select the branch, and set **Main file path** to `app.py`.
5. Select Python 3.12 in the app's advanced settings, then deploy.

Each included model file is below GitHub's 100 MB per-file limit. Model weights are loaded locally when their feature is used; startup does not download weights. The AI Model Arena and Detection page still provide explicit weight-download actions if a weight file is absent, which require internet access. Cloud CPU inference may be slower than local inference, and generated files in the Cloud environment should be treated as temporary.

## Offline Use

Application startup does not automatically download pretrained weights. Install dependencies while connected to the internet if necessary, then explicitly prepare weights through AI Model Arena or Detection & Live Vision.

Verified local weights:

- `models/pretrained/mobilenet_v3_small.pth` — 10,304,085 bytes
- `models/pretrained/resnet18.pth` — 46,828,831 bytes
- `models/pretrained/yolov8n.pt` — 6,549,796 bytes

EfficientNet-B0 weights are supported only if downloaded explicitly and verified.

Once weights are present, classification and detection inference can operate without another network download.

## Module Usage

- **Image Processing Lab:** Upload an image, select an operation, adjust relevant controls, compare output, reset, and export PNG/JPEG.
- **CV Algorithm Lab:** Upload or reuse an image, select a category and algorithm, adjust parameters, and inspect metrics or visual output.
- **AI Model Arena:** Prepare weights explicitly, upload an image, and run one model or supported model comparison. Dataset evaluation requires every class folder to match a supported ImageNet label and reports discovered, selected, evaluated, failed, and skipped sample counts.
- **Benchmark & Evaluation:** Select models or classical algorithms, run repeated CPU measurements, or evaluate a compatible labeled dataset. Unsupported class folders block evaluation; failed image samples are reported and excluded from metrics. The per-class sample limit is reflected in the discovered/selected/skipped counts.
- **Detection & Live Vision:** Download YOLOv8n explicitly, upload an image, adjust thresholds, and download annotated output.
- **Learn & Explore:** Search topics, inspect explanations and workflows, view demonstrations, review viva answers, and run quiz checks.

## Testing

```powershell
.\.venv\Scripts\python.exe -m compileall -q app.py modules tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

Additional browser verification can be performed by starting Streamlit and opening all seven sidebar routes.

## Verified Weight-Based Results

The exact test image used previously was `C:\Windows\Web\Wallpaper\Windows\img0.jpg`.

- MobileNetV3 Small predicted `coil` with 45.60% confidence in a real CPU test.
- ResNet18 predicted `coil` with 77.31% confidence in a real CPU test.
- YOLOv8n detected `carrot` with 33.53% confidence in a real CPU test.

These are image-specific observations, not claims of overall model accuracy.

## Known Limitations

- EfficientNet-B0 weight files were not downloaded or verified in the final tested environment.
- Browser camera hardware and permission behavior were not fully tested.
- Webcam support uses Streamlit camera snapshots, not a persistent server-side video loop.
- Custom dataset accuracy requires genuine labels exactly compatible with model classes.
- No labeled object-detection ground-truth dataset was supplied, so no mAP or detection accuracy is reported.
- CPU timings vary with workload and image resolution.
- SIFT availability depends on the installed OpenCV build.

## Documentation

- `docs/PROJECT_REPORT.md` — Academic project report
- `docs/DEMO_AND_VIVA_GUIDE.md` — Demo sequence and viva preparation
