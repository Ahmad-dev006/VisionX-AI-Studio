from io import BytesIO

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from modules.image_utils import get_image_details, load_uploaded_image
from modules.image_processing.histogram import grayscale_histogram, rgb_histograms
from modules.cv_algorithms.edge_detection import canny, sobel, laplacian
from modules.cv_algorithms.thresholding import threshold_image
from modules.cv_algorithms.segmentation import hsv_segmentation
from modules.cv_algorithms.contours import analyze_contours
from modules.cv_algorithms.hough_transform import hough_lines, hough_circles
from modules.cv_algorithms.feature_detection import harris_corners, orb_features, sift_features
from modules.ai_models.model_manager import MODELS, WEIGHTS_DIR, download_weights, load_local_model, weight_status
from modules.ai_models.classification import classify_image
from modules.ai_models.evaluation import (
    discover_class_images,
    evaluate_classification_records,
    extract_dataset_zip,
)
from modules.benchmark.benchmark_runner import benchmark_model, benchmark_classical
from modules.benchmark.storage import save_csv, save_json
from modules.detection.model_manager import WEIGHT_PATH, weight_status as detection_weight_status, download_weights as download_detection_weights
from modules.detection.inference import load_detector, detect_image
from modules.detection.evaluation import detection_evaluation_notice
from modules.learning.topics import search_topics
from modules.learning.quiz import QUIZ_QUESTIONS, validate_quiz
from modules.learning.interactive import create_workflow_diagram, rgb_channel_demo
from modules.image_processing.operations import (
    apply_average_blur,
    apply_bilateral_filter,
    apply_brightness,
    apply_contrast,
    apply_gaussian_blur,
    apply_gamma,
    apply_inversion,
    apply_median_blur,
    apply_sharpen,
    clahe_enhancement,
    histogram_equalization,
    pil_to_rgb_array,
    resize_image,
    rgb_channel_separation,
    rgb_to_grayscale,
)
from modules.ui import inject_global_styles, page_header, render_empty_state


st.set_page_config(
    page_title="VisionX AI Studio",
    page_icon="VX",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_styles()


with st.sidebar:
    st.markdown("<div class='brand-mark'>VX</div>", unsafe_allow_html=True)
    st.markdown("<div class='brand-name'>VisionX</div>", unsafe_allow_html=True)
    st.markdown("<div class='brand-subtitle'>AI Studio</div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Image Processing Lab",
            "CV Algorithm Lab",
            "AI Model Arena",
            "Benchmark & Evaluation",
            "Detection & Live Vision",
            "Learn & Explore",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<div class='sidebar-footer'>LOCAL WORKSPACE<br><span>Phase 7</span></div>", unsafe_allow_html=True)


def render_dashboard():
    page_header("VisionX AI Studio", "A unified workspace for computer vision research, experimentation, and analysis")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Workspace", "Phase 7")
    col2.metric("Core Modules", "7")
    col3.metric("Implemented", "7")
    col4.metric("Runtime", "Local")

    st.markdown("<div class='section-heading'>Project overview</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='overview-panel'><strong>VisionX AI Studio</strong> is a structured Computer Vision lab for exploring classical algorithms, image analysis, machine learning models, benchmarking, and live visual intelligence. This foundation establishes the research workspace and image-upload workflow for later development phases.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='section-heading'>Available modules</div>", unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.markdown("""
        <div class='module-card active-card'><div class='module-top'><span class='status active'>Available</span><span class='module-index'>01</span></div>
        <h3>Image Processing Lab</h3><p>Upload and inspect images with format, dimension, and channel metadata.</p></div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div class='module-card active-card'><div class='module-top'><span class='status active'>Available</span><span class='module-index'>03</span></div>
        <h3>AI Model Arena</h3><p>Run CPU-friendly pretrained ImageNet classification models locally.</p></div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div class='module-card active-card'><div class='module-top'><span class='status active'>Available</span><span class='module-index'>05</span></div>
        <h3>Detection & Live Vision</h3><p>Run YOLOv8 nano image detection and browser-camera snapshots.</p></div>
        """, unsafe_allow_html=True)
    with right:
        st.markdown("""
        <div class='module-card active-card'><div class='module-top'><span class='status active'>Available</span><span class='module-index'>02</span></div>
        <h3>Classical CV</h3><p>Edges, thresholding, segmentation, contours, transforms, and feature tools.</p></div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div class='module-card active-card'><div class='module-top'><span class='status active'>Available</span><span class='module-index'>04</span></div>
        <h3>Model Benchmarking</h3><p>Compare real CPU inference and classical CV processing measurements.</p></div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div class='module-card active-card'><div class='module-top'><span class='status active'>Available</span><span class='module-index'>06</span></div>
        <h3>Learn & Explore</h3><p>Interactive explanations, viva questions, and verified algorithm demos.</p></div>
        """, unsafe_allow_html=True)


def render_image_lab():
    page_header("Image Processing Lab", "Upload, process, compare, and download image content")

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, and PNG",
    )

    if uploaded is None:
        render_empty_state("Waiting for an image", "Upload a JPG or PNG file to begin processing.")
        return

    image, error = load_uploaded_image(uploaded)
    if error:
        st.error(error)
        return

    rgb_array = pil_to_rgb_array(image)
    st.session_state["phase3_source_image"] = image.copy()
    st.session_state["phase4_source_image"] = image.copy()
    original_height, original_width = rgb_array.shape[:2]

    st.markdown("<div class='section-heading'>Image properties</div>", unsafe_allow_html=True)
    details = get_image_details(uploaded, image)
    detail_cols = st.columns(4)
    for index, (label, value) in enumerate(details[:4]):
        detail_cols[index].metric(label, value)

    operation = st.selectbox(
        "Select operation",
        [
            "RGB to Grayscale",
            "RGB Channel Separation",
            "Brightness",
            "Contrast",
            "Image Inversion",
            "Gamma Correction",
            "Gaussian Blur",
            "Median Blur",
            "Average Blur",
            "Bilateral Filter",
            "Sharpening",
            "Resize",
            "Grayscale Histogram",
            "RGB Histograms",
            "Histogram Equalization",
            "CLAHE Enhancement",
        ],
        key="phase2_operation",
    )

    parameter_text = "Default parameters"
    processed = rgb_array.copy()
    chart_data = None

    st.markdown("<div class='section-heading'>Parameters</div>", unsafe_allow_html=True)

    if operation == "Brightness":
        brightness = st.slider("Brightness offset", -100, 100, 20, 1, key="brightness")
        processed = apply_brightness(rgb_array, brightness)
        parameter_text = f"Brightness offset: {brightness}"

    elif operation == "Contrast":
        contrast = st.slider("Contrast factor", 0.5, 3.0, 1.2, 0.1, key="contrast")
        processed = apply_contrast(rgb_array, contrast)
        parameter_text = f"Contrast factor: {contrast:.1f}"

    elif operation == "Image Inversion":
        st.caption("Inverts every RGB color value using the transformation 255 − pixel value.")
        processed = apply_inversion(rgb_array)

    elif operation == "Gamma Correction":
        gamma = st.slider("Gamma", 0.1, 3.0, 1.0, 0.1, key="gamma")
        processed = apply_gamma(rgb_array, gamma)
        parameter_text = f"Gamma: {gamma:.1f}"

    elif operation == "Gaussian Blur":
        kernel = st.slider("Kernel size", 1, 31, 5, 2, key="gaussian_kernel")
        processed = apply_gaussian_blur(rgb_array, kernel)
        parameter_text = f"Kernel: {kernel} × {kernel}"

    elif operation == "Median Blur":
        kernel = st.slider("Kernel size", 1, 31, 5, 2, key="median_kernel")
        processed = apply_median_blur(rgb_array, kernel)
        parameter_text = f"Kernel: {kernel} × {kernel}"

    elif operation == "Average Blur":
        kernel = st.slider("Kernel size", 1, 31, 5, 2, key="average_kernel")
        processed = apply_average_blur(rgb_array, kernel)
        parameter_text = f"Kernel: {kernel} × {kernel}"

    elif operation == "Bilateral Filter":
        diameter = st.slider("Diameter", 1, 15, 9, 1, key="bilateral_diameter")
        sigma_color = st.slider("Sigma color", 1.0, 200.0, 75.0, 1.0, key="bilateral_color")
        sigma_space = st.slider("Sigma space", 1.0, 200.0, 75.0, 1.0, key="bilateral_space")
        processed = apply_bilateral_filter(rgb_array, diameter, sigma_color, sigma_space)
        parameter_text = f"Diameter: {diameter}, Sigma color: {sigma_color:.0f}, Sigma space: {sigma_space:.0f}"

    elif operation == "Sharpening":
        st.caption("Uses a 3 × 3 Laplacian-style sharpening kernel.")
        processed = apply_sharpen(rgb_array)

    elif operation == "RGB to Grayscale":
        st.caption("Converts the RGB image to a three-channel grayscale preview.")
        processed = rgb_to_grayscale(rgb_array)

    elif operation == "RGB Channel Separation":
        channel = st.selectbox("Channel", ["Red", "Green", "Blue"], key="rgb_channel")
        red, green, blue = rgb_channel_separation(rgb_array)
        processed = {"Red": red, "Green": green, "Blue": blue}[channel]
        parameter_text = f"Channel: {channel}"

    elif operation == "Resize":
        maintain_ratio = st.checkbox("Maintain aspect ratio", value=True, key="resize_ratio")
        resize_width = st.number_input("Width (px)", min_value=1, max_value=8000, value=original_width, step=1, key="resize_width")
        resize_height = st.number_input("Height (px)", min_value=1, max_value=8000, value=original_height, step=1, key="resize_height")
        interpolation = st.selectbox("Interpolation", ["Nearest Neighbor", "Bilinear", "Bicubic"], key="resize_interpolation")
        processed = resize_image(rgb_array, resize_width, resize_height, maintain_ratio, interpolation)
        parameter_text = f"Size: {processed.shape[1]} × {processed.shape[0]}, Ratio: {'On' if maintain_ratio else 'Off'}, {interpolation}"

    elif operation == "Grayscale Histogram":
        st.caption("Displays pixel intensity distribution from 0 (black) to 255 (white).")
        chart_data = grayscale_histogram(rgb_array)

    elif operation == "RGB Histograms":
        st.caption("Displays independent pixel intensity distributions for Red, Green, and Blue.")
        chart_data = rgb_histograms(rgb_array)

    elif operation == "Histogram Equalization":
        st.caption("Redistributes grayscale intensity values to improve global contrast.")
        processed = histogram_equalization(rgb_array)

    elif operation == "CLAHE Enhancement":
        clip_limit = st.slider("Clip limit", 0.1, 40.0, 2.0, 0.1, key="clahe_clip")
        tile_grid = st.slider("Tile grid size", 2, 32, 8, 1, key="clahe_grid")
        processed = clahe_enhancement(rgb_array, clip_limit, tile_grid)
        parameter_text = f"Clip limit: {clip_limit:.1f}, Tile grid: {tile_grid} × {tile_grid}"

    processed_height, processed_width = processed.shape[:2]

    if st.button("Reset operation", use_container_width=True):
        for key in list(st.session_state.keys()):
            if key.startswith(("brightness", "contrast", "gamma", "gaussian", "median", "average", "bilateral", "rgb_channel", "resize", "clahe")):
                del st.session_state[key]
        st.session_state.phase2_operation = "RGB to Grayscale"
        st.rerun()

    st.markdown("<div class='section-heading'>Image comparison</div>", unsafe_allow_html=True)
    original_col, processed_col = st.columns(2, gap="large")

    with original_col:
        st.markdown("<div class='panel-title'>Original</div>", unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        st.metric("Original dimensions", f"{original_width} × {original_height} px")

    with processed_col:
        st.markdown("<div class='panel-title'>Processed</div>", unsafe_allow_html=True)
        st.image(processed, use_container_width=True)
        st.metric("Processed dimensions", f"{processed_width} × {processed_height} px")

    st.markdown(
        f"<div class='property-row'><span>Selected operation</span><strong>{operation}</strong></div>"
        f"<div class='property-row'><span>Parameters</span><strong>{parameter_text}</strong></div>",
        unsafe_allow_html=True,
    )

    if chart_data:
        st.markdown("<div class='panel-title'>Histogram</div>", unsafe_allow_html=True)
        st.bar_chart(chart_data, height=280)

    explanation = get_operation_explanation(operation)
    with st.expander("Educational explanation"):
        st.markdown(explanation)

    output_format = st.selectbox("Download format", ["PNG", "JPEG"])
    processed_pil = Image.fromarray(processed.astype(np.uint8), mode="RGB")
    buffer = BytesIO()
    processed_pil.save(buffer, format="JPEG" if output_format == "JPEG" else "PNG")

    st.download_button(
        label=f"Download processed {output_format}",
        data=buffer.getvalue(),
        file_name=f"visionx_processed.{output_format.lower()}",
        mime="image/jpeg" if output_format == "JPEG" else "image/png",
        use_container_width=True,
    )


def get_operation_explanation(operation):
    explanations = {
        "RGB to Grayscale": "**What is it?** Conversion of a color image into one intensity channel.\n\n**Why use it?** Grayscale simplifies analysis and is commonly used before thresholds, histograms, and classical algorithms.\n\n**How it works:** OpenCV applies weighted RGB luminance conversion.\n\n**Formula:** Y = 0.299R + 0.587G + 0.114B",
        "RGB Channel Separation": "**What is it?** Isolation of one of the red, green, or blue color channels.\n\n**Why use it?** It reveals how strongly each channel contributes to the image.\n\n**How it works:** Two channels are set to zero while the selected channel remains unchanged.",
        "Brightness": "**What is it?** A per-pixel addition or subtraction applied to all RGB channels.\n\n**Formula:** output = clip(input + β)",
        "Contrast": "**What is it?** Scaling of pixel intensity around a neutral center.\n\n**Formula:** output = clip(α × input)",
        "Image Inversion": "**What is it?** A photographic negative effect.\n\n**Formula:** output = 255 − input",
        "Gamma Correction": "**What is it?** A nonlinear intensity transformation.\n\n**Why use it?** It compensates for bright or dark image regions and display response.\n\n**Formula:** output = input^(1/γ)",
        "Gaussian Blur": "**What is it?** Weighted smoothing using a Gaussian kernel.\n\n**Parameters:** Larger odd kernels remove more fine detail and motion noise.",
        "Median Blur": "**What is it?** Replaces each pixel with the median in its neighborhood.\n\n**Why use it?** It is effective for salt-and-pepper noise while preserving edges.",
        "Average Blur": "**What is it?** Replaces each pixel with the arithmetic mean of its neighborhood.\n\n**Parameters:** Larger kernels produce stronger, more uniform smoothing.",
        "Bilateral Filter": "**What is it?** Smoothing that preserves edges using spatial and intensity distance.\n\n**Parameters:** Diameter controls neighborhood size; sigma values control spatial and color sensitivity.",
        "Sharpening": "**What is it?** Enhancement of local intensity changes using a convolution kernel.",
        "Resize": "**What is it?** Changing pixel dimensions with a selected interpolation method.\n\n**Methods:** Nearest is fastest, bilinear blends neighbors, and bicubic uses a wider polynomial neighborhood.",
        "Grayscale Histogram": "**What is it?** A frequency distribution of grayscale intensities from 0 to 255.",
        "RGB Histograms": "**What is it?** Three frequency distributions showing the independent intensities of red, green, and blue channels.",
        "Histogram Equalization": "**What is it?** Global contrast enhancement by redistributing grayscale intensity values.",
        "CLAHE Enhancement": "**What is it?** Contrast Limited Adaptive Histogram Equalization.\n\n**Parameters:** Clip limit controls contrast amplification; tile grid size controls the size of local regions.",
    }
    return explanations.get(operation, "This operation modifies the image using OpenCV.")


@st.cache_resource(show_spinner=False)
def load_cached_model(model_name):
    return load_local_model(model_name)


def render_dataset_evaluation_summary(result):
    summary_columns = st.columns(5)
    summary_columns[0].metric("Images discovered", result["total_discovered"])
    summary_columns[1].metric("Selected for evaluation", result["selected_for_evaluation"])
    summary_columns[2].metric("Successfully evaluated", result["successfully_evaluated"])
    summary_columns[3].metric("Failed images", result["failed_images"])
    summary_columns[4].metric("Skipped images", result["skipped_images"])
    st.caption(
        "Failed images are included in the skipped total. Images beyond the per-class "
        "sample limit are also skipped and counted separately in the reason summary."
    )

    if result["unsupported_classes"]:
        unsupported = ", ".join(result["unsupported_classes"])
        st.error(
            "Evaluation was not run because these dataset folders do not match "
            f"supported ImageNet classes: {unsupported}. No partial-dataset metrics were calculated."
        )

    if result["skipped_reasons"]:
        with st.expander("Skipped sample reasons and details"):
            st.markdown("**Reason counts**")
            st.dataframe(
                [{"Reason": reason, "Samples": count}
                 for reason, count in result["skipped_reasons"].items()],
                use_container_width=True,
                hide_index=True,
            )
            st.markdown("**Affected samples**")
            if result["skipped_details"]:
                st.dataframe(result["skipped_details"], use_container_width=True, hide_index=True)
            else:
                st.caption("Images excluded by the per-class sample limit are reported by count above.")

    if result["metrics"] is None:
        if not result["unsupported_classes"]:
            st.error(
                "No images were successfully evaluated. Dataset metrics are unavailable; "
                "check the dataset contents and the skipped-sample details."
            )
        return None

    return result["metrics"]


def confusion_matrix_table(evaluation):
    labels = evaluation["confusion_matrix_labels"]
    matrix = evaluation["confusion_matrix"]
    return [
        {
            "Actual": labels[row_index],
            **{
                f"Predicted: {label}": int(value)
                for label, value in zip(labels, matrix[row_index])
            },
        }
        for row_index in range(len(labels))
    ]


def render_ai_model_arena():
    page_header("AI Model Arena", "Run and compare lightweight pretrained ImageNet classifiers on CPU")

    source_image = st.session_state.get("phase4_source_image")
    uploaded = st.file_uploader("Image for AI classification", type=["jpg", "jpeg", "png"], key="phase4_uploader")

    if uploaded is not None:
        image, error = load_uploaded_image(uploaded)
        if error:
            st.error(error)
            return
        source_image = image.copy()
        st.session_state["phase4_source_image"] = source_image

    st.markdown("<div class='section-heading'>Model setup</div>", unsafe_allow_html=True)
    model_columns = st.columns(len(MODELS))
    for index, model_name in enumerate(MODELS):
        with model_columns[index]:
            available = weight_status(model_name)
            st.metric(model_name, "Available" if available else "Weights missing")

    st.caption(f"Local pretrained weights directory: {WEIGHTS_DIR}")

    download_name = st.selectbox("Select model weights to prepare", list(MODELS), key="phase4_download_model")
    if st.button("Download or verify selected weights", use_container_width=True):
        if weight_status(download_name):
            st.success(f"Verified local weights for {download_name}.")
        else:
            try:
                with st.status(f"Preparing {download_name} weights...", expanded=True) as status:
                    path = download_weights(download_name)
                    status.update(label=f"Downloaded {download_name}", state="complete")
                st.success(f"Weights saved locally: {path}")
            except Exception as exc:
                st.error(f"Weight setup failed: {exc}")

    if source_image is None:
        render_empty_state("No image selected", "Upload an image or return to Image Processing Lab with an uploaded image.")
        return

    st.markdown("<div class='section-heading'>Classification</div>", unsafe_allow_html=True)
    mode = st.radio("Run mode", ["Single model", "Compare available models"], horizontal=True)
    if mode == "Single model":
        selected_models = [st.selectbox("Model", list(MODELS), key="phase4_model")]
    else:
        selected_models = [name for name in MODELS if st.checkbox(name, value=weight_status(name), key=f"phase4_compare_{name}")]

    top_k = st.slider("Top predictions", 1, 5, 5, 1, key="phase4_top_k")

    st.markdown("<div class='section-heading'>Image preview</div>", unsafe_allow_html=True)
    st.image(source_image, use_container_width=True)

    comparison = []
    if st.button("Run classification", use_container_width=True):
        for model_name in selected_models:
            if not weight_status(model_name):
                st.warning(f"{model_name}: weights are missing. Use the setup button above.")
                comparison.append({"Model": model_name, "Top prediction": "Unavailable", "Confidence": 0.0,
                                   "Inference (ms)": 0.0, "Availability": "Missing weights"})
                continue
            try:
                with st.spinner(f"Loading {model_name} locally..."):
                    model, categories = load_cached_model(model_name)
                    predictions, elapsed_ms = classify_image(model, categories, source_image, top_k)
                comparison.append({"Model": model_name, "Top prediction": predictions[0]["class"],
                                   "Confidence": predictions[0]["confidence"] * 100,
                                   "Inference (ms)": elapsed_ms,
                                   "Availability": "Ready"})

                st.markdown(f"<div class='section-heading'>{model_name} result</div>", unsafe_allow_html=True)
                result_image, result_details = st.columns([1, 1], gap="large")
                with result_image:
                    st.image(source_image, use_container_width=True)
                with result_details:
                    st.metric("Predicted class", predictions[0]["class"])
                    st.metric("Confidence", f"{predictions[0]['confidence'] * 100:.2f}%")
                    st.metric("Inference time", f"{elapsed_ms:.1f} ms")

                chart_values = {item["class"]: item["confidence"] * 100 for item in predictions}
                st.bar_chart(chart_values, height=260)
                st.dataframe(
                    [{"Rank": rank, "Predicted class": item["class"],
                      "Confidence": f"{item['confidence'] * 100:.2f}%"}
                     for rank, item in enumerate(predictions, 1)],
                    use_container_width=True,
                    hide_index=True,
                )
            except Exception as exc:
                st.error(f"{model_name} could not be loaded or evaluated: {exc}")
                comparison.append({"Model": model_name, "Top prediction": "Error", "Confidence": 0.0,
                                   "Inference (ms)": 0.0, "Availability": "Load failed"})

    if comparison:
        st.markdown("<div class='section-heading'>Model comparison</div>", unsafe_allow_html=True)
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        ready_rows = [row for row in comparison if row["Availability"] == "Ready"]
        if ready_rows:
            st.bar_chart({row["Model"]: row["Inference (ms)"] for row in ready_rows}, height=220)
            st.bar_chart({row["Model"]: row["Confidence"] for row in ready_rows}, height=220)

    st.markdown("<div class='section-heading'>Dataset evaluation</div>", unsafe_allow_html=True)
    dataset_zip = st.file_uploader("Optional labeled dataset ZIP", type=["zip"], key="phase4_dataset_zip")
    sample_limit = st.number_input("Maximum samples per class", 1, 100, 20, 1, key="phase4_sample_limit")

    if dataset_zip is None:
        st.info("No labeled dataset supplied. Dataset-level accuracy, precision, recall, F1-score, and confusion matrix cannot be calculated.")

    evaluation_model = st.selectbox("Model for dataset evaluation", list(MODELS), key="phase4_eval_model")
    if st.button("Evaluate dataset", use_container_width=True):
        if dataset_zip is None:
            st.warning("Upload a class-folder ZIP dataset before evaluation.")
        elif not weight_status(evaluation_model):
            st.warning(f"{evaluation_model} weights are missing.")
        else:
            try:
                dataset_root = extract_dataset_zip(dataset_zip, WEIGHTS_DIR.parent.parent / "datasets" / "phase4_uploaded")
                class_names, records, total_discovered = discover_class_images(
                    dataset_root, int(sample_limit), include_total=True
                )
                model, categories = load_cached_model(evaluation_model)
                progress = st.progress(0) if records else None
                evaluation_result = evaluate_classification_records(
                    records,
                    class_names,
                    categories,
                    lambda sample: classify_image(model, categories, sample, 1)[0][0]["class"],
                    progress_callback=(
                        lambda current, total: progress.progress(current / total)
                        if progress is not None else None
                    ),
                    total_discovered=total_discovered,
                )
                evaluation = render_dataset_evaluation_summary(evaluation_result)
                if evaluation is not None:
                    metrics_row = st.columns(4)
                    metrics_row[0].metric("Accuracy", f"{evaluation['accuracy']:.3f}")
                    metrics_row[1].metric("Precision", f"{evaluation['precision']:.3f}")
                    metrics_row[2].metric("Recall", f"{evaluation['recall']:.3f}")
                    metrics_row[3].metric("F1-score", f"{evaluation['f1']:.3f}")
                    st.markdown("<div class='panel-title'>Per-class performance</div>", unsafe_allow_html=True)
                    st.dataframe(evaluation["per_class"], use_container_width=True)
                    st.markdown("<div class='panel-title'>Confusion matrix</div>", unsafe_allow_html=True)
                    st.dataframe(confusion_matrix_table(evaluation), use_container_width=True)
            except Exception as exc:
                st.error(f"Dataset evaluation failed: {exc}")

    with st.expander("About pretrained transfer learning and classification"):
        st.markdown("**Transfer learning** starts from weights learned on a large image dataset rather than training from scratch.\n\n**Pretrained models** use learned visual features such as edges, textures, shapes, and object parts.\n\n**Classification** turns the image into probabilities over ImageNet classes.\n\n**Confidence** describes the model's probability estimate for one prediction; it is not dataset accuracy.\n\n**Inference** processes one or several images. **Evaluation** compares predictions against labeled samples.\n\n**Accuracy** is overall correct proportion. **Precision** is correct positive predictions among predicted positives. **Recall** is detected true positives among actual positives. **F1-score** balances precision and recall.")


def render_benchmark_evaluation():
    page_header("Benchmark & Evaluation", "Measure real CPU performance and valid dataset metrics")

    category = st.selectbox("Benchmark category", [
        "Pretrained Model Benchmark",
        "Classical CV Benchmark",
        "Dataset Evaluation",
    ], key="phase5_category")

    source_image = st.session_state.get("phase4_source_image")
    uploaded = st.file_uploader("Benchmark image", type=["jpg", "jpeg", "png"], key="phase5_uploader")
    if uploaded is not None:
        image, error = load_uploaded_image(uploaded)
        if error:
            st.error(error)
            return
        source_image = image.copy()
        st.session_state["phase4_source_image"] = source_image

    if category == "Pretrained Model Benchmark":
        warmup = st.slider("Warm-up runs", 0, 5, 1, 1, key="phase5_warmup")
        repeats = st.slider("Measured runs", 1, 20, 5, 1, key="phase5_repeats")

        selected = []
        st.markdown("<div class='section-heading'>Available models</div>", unsafe_allow_html=True)
        for model_name in MODELS:
            available = weight_status(model_name)
            checked = st.checkbox(model_name, value=available, disabled=not available,
                                  key=f"phase5_model_{model_name}")
            if available and checked:
                selected.append(model_name)

        if source_image is None:
            st.info("Upload an image to run model benchmarks.")
        elif st.button("Run model benchmark", use_container_width=True):
            rows = []
            unavailable = [name for name in MODELS if name not in selected]
            for name in unavailable:
                rows.append({"Model": name, "Availability": "Weights unavailable",
                             "Average ms": None, "Minimum ms": None, "Maximum ms": None,
                             "Top prediction": "Unavailable", "Top confidence %": None,
                             "Warm-up runs": warmup, "Measured runs": 0})

            for name in selected:
                try:
                    model, categories = load_cached_model(name)
                    result = benchmark_model(name, model, categories, source_image,
                                             warmup=warmup, repeats=repeats)
                    rows.append(result)
                except Exception as exc:
                    rows.append({"Model": name, "Availability": f"Load failed: {exc}",
                                 "Average ms": None, "Minimum ms": None, "Maximum ms": None,
                                 "Top prediction": "Unavailable", "Top confidence %": None,
                                 "Warm-up runs": warmup, "Measured runs": 0})

            st.session_state["phase5_model_results"] = rows

        rows = st.session_state.get("phase5_model_results", [])
        if rows:
            st.markdown("<div class='section-heading'>Benchmark comparison</div>", unsafe_allow_html=True)
            st.dataframe(rows, use_container_width=True, hide_index=True)
            ready = [row for row in rows if row["Availability"] == "Ready"]
            if ready:
                fastest = min(ready, key=lambda row: row["Average ms"])
                st.metric("Fastest average", fastest["Model"])
                st.metric("Average inference", f"{fastest['Average ms']:.3f} ms")
                st.bar_chart({row["Model"]: row["Average ms"] for row in ready}, height=260)
            csv_path = save_csv("model_benchmark.csv", rows)
            json_path = save_json("model_benchmark.json", {"category": "Pretrained Model Benchmark", "results": rows})
            st.caption(f"Exported to {csv_path.name} and {json_path.name}")
            st.download_button("Download benchmark CSV", csv_path.read_bytes(), "model_benchmark.csv", "text/csv")
            st.download_button("Download benchmark JSON", json_path.read_bytes(), "model_benchmark.json", "application/json")

    elif category == "Classical CV Benchmark":
        if source_image is None:
            st.info("Upload an image to run classical algorithm benchmarks.")
        else:
            algorithms = st.multiselect("Algorithms", [
                "Canny", "Sobel", "Laplacian", "Thresholding", "ORB", "SIFT",
                "Hough Lines", "Probabilistic Hough Lines", "Hough Circles",
            ], default=["Canny", "Sobel", "ORB"], key="phase5_classical_algorithms")
            repeats = st.slider("Measured runs", 1, 20, 5, 1, key="phase5_classical_repeats")

            if st.button("Run classical benchmark", use_container_width=True):
                rgb = pil_to_rgb_array(source_image)
                rows = []
                for algorithm in algorithms:
                    timings = []
                    result = None
                    for _ in range(repeats):
                        result = benchmark_classical(algorithm, rgb)
                        timings.append(float(result["Time ms"]))
                    result["Average ms"] = round(sum(timings) / len(timings), 3)
                    result["Minimum ms"] = round(min(timings), 3)
                    result["Maximum ms"] = round(max(timings), 3)
                    result.pop("Time ms", None)
                    rows.append(result)

                st.session_state["phase5_classical_results"] = rows

            rows = st.session_state.get("phase5_classical_results", [])
            if rows:
                st.markdown("<div class='section-heading'>Classical benchmark comparison</div>", unsafe_allow_html=True)
                st.dataframe(rows, use_container_width=True, hide_index=True)
                ready = [row for row in rows if row["Availability"] == "Ready"]
                if ready:
                    st.bar_chart({row["Algorithm"]: row["Average ms"] for row in ready}, height=260)
                csv_path = save_csv("classical_benchmark.csv", rows)
                json_path = save_json("classical_benchmark.json", {"category": "Classical CV Benchmark", "results": rows})
                st.caption(f"Exported to {csv_path.name} and {json_path.name}")
                st.download_button("Download benchmark CSV", csv_path.read_bytes(), "classical_benchmark.csv", "text/csv")
                st.download_button("Download benchmark JSON", json_path.read_bytes(), "classical_benchmark.json", "application/json")

    else:
        dataset_zip = st.file_uploader("Labeled dataset ZIP", type=["zip"], key="phase5_dataset_zip")
        evaluation_model = st.selectbox("Evaluation model", list(MODELS), key="phase5_eval_model")
        sample_limit = st.number_input("Maximum samples per class", 1, 100, 20, 1, key="phase5_sample_limit")

        if dataset_zip is None:
            st.info("Upload a ZIP containing class-named folders to calculate dataset metrics.")
        elif not weight_status(evaluation_model):
            st.warning(f"{evaluation_model} weights are unavailable. Download them explicitly in AI Model Arena.")
        elif st.button("Run dataset evaluation", use_container_width=True):
            try:
                dataset_root = extract_dataset_zip(dataset_zip, WEIGHTS_DIR.parent.parent / "datasets" / "phase5_uploaded")
                class_names, records, total_discovered = discover_class_images(
                    dataset_root, int(sample_limit), include_total=True
                )
                model, categories = load_cached_model(evaluation_model)
                progress = st.progress(0) if records else None
                evaluation_result = evaluate_classification_records(
                    records,
                    class_names,
                    categories,
                    lambda sample: classify_image(model, categories, sample, 1)[0][0]["class"],
                    progress_callback=(
                        lambda current, total: progress.progress(current / total)
                        if progress is not None else None
                    ),
                    total_discovered=total_discovered,
                )
                evaluation = render_dataset_evaluation_summary(evaluation_result)
                if evaluation is not None:
                    metrics_row = st.columns(4)
                    metrics_row[0].metric("Accuracy", f"{evaluation['accuracy']:.3f}")
                    metrics_row[1].metric("Precision", f"{evaluation['precision']:.3f}")
                    metrics_row[2].metric("Recall", f"{evaluation['recall']:.3f}")
                    metrics_row[3].metric("F1-score", f"{evaluation['f1']:.3f}")
                    st.markdown("<div class='panel-title'>Per-class results</div>", unsafe_allow_html=True)
                    st.dataframe(evaluation["per_class"], use_container_width=True)
                    st.markdown("<div class='panel-title'>Confusion matrix</div>", unsafe_allow_html=True)
                    st.dataframe(confusion_matrix_table(evaluation), use_container_width=True)

                    report = {"model": evaluation_model,
                              "images_discovered": evaluation_result["total_discovered"],
                              "samples_requested": evaluation_result["selected_for_evaluation"],
                              "samples_evaluated": evaluation_result["successfully_evaluated"],
                              "samples_failed": evaluation_result["failed_images"],
                              "samples_skipped": evaluation_result["skipped_images"],
                              "skip_reasons": evaluation_result["skipped_reasons"],
                              "metrics": evaluation,
                              "source": "User supplied labeled dataset"}
                    csv_path = save_csv("dataset_evaluation.csv", [{"Model": evaluation_model,
                        "Samples": evaluation_result["successfully_evaluated"],
                        "Failed samples": evaluation_result["failed_images"],
                        "Skipped samples": evaluation_result["skipped_images"],
                        "Accuracy": evaluation["accuracy"],
                        "Precision": evaluation["precision"], "Recall": evaluation["recall"],
                        "F1-score": evaluation["f1"]}])
                    json_path = save_json("dataset_evaluation.json", report)
                    st.caption(f"Exported to {csv_path.name} and {json_path.name}")
                    st.download_button("Download evaluation CSV", csv_path.read_bytes(), "dataset_evaluation.csv", "text/csv")
                    st.download_button("Download evaluation JSON", json_path.read_bytes(), "dataset_evaluation.json", "application/json")
            except Exception as exc:
                st.error(f"Dataset evaluation failed: {exc}")


def render_learn_explore():
    page_header("Learn & Explore", "Interactive concepts, verified examples, and viva preparation")

    tab_learning, tab_demo, tab_viva, tab_quiz = st.tabs([
        "Learning Center", "Algorithm Demo", "Viva Preparation", "Interactive Quiz"
    ])

    with tab_learning:
        query = st.text_input("Search topics", placeholder="Example: Canny, CLAHE, confidence", key="phase7_search")
        matches = search_topics(query)
        if not matches:
            st.info("No topics match the search.")
        else:
            section_names = list(dict.fromkeys(section for section, _, _ in matches))
            section = st.selectbox("Topic section", section_names, key="phase7_section")
            section_topics = [(title, description) for name, title, description in matches if name == section]
            topic_titles = [title for title, _ in section_topics]
            topic = st.selectbox("Topic", topic_titles, key="phase7_topic")
            description = dict(section_topics)[topic]

            st.markdown("<div class='section-heading'>Topic overview</div>", unsafe_allow_html=True)
            st.markdown(description)

            with st.expander("How it works"):
                workflow = create_workflow_diagram(topic)
                for index, step in enumerate(workflow, 1):
                    st.markdown(f"**{index}.** {step}")

            with st.expander("Advantages and limitations"):
                if section == "Deep Learning and AI":
                    st.markdown("**Advantages:** Learned features can generalize across complex visual patterns.\n\n**Limitations:** Pretrained weights, memory, CPU latency, domain shift, and dataset mismatch may affect results.")
                elif section == "Classical Computer Vision":
                    st.markdown("**Advantages:** Interpretable, lightweight, and useful for structured images.\n\n**Limitations:** Sensitive to lighting, noise, scale, perspective, and fixed parameter choices.")
                else:
                    st.markdown("**Advantages:** Predictable behavior and fast CPU operation.\n\n**Limitations:** Parameter tuning and assumptions about image quality can limit performance.")

            with st.expander("Real-world applications"):
                st.markdown("Applications include medical imaging, inspection, document processing, surveillance, feature matching, robotics, photography, and educational analysis.")

            st.caption("Related project pages: Image Processing Lab, CV Algorithm Lab, AI Model Arena, Benchmark & Evaluation, or Detection & Live Vision")

    with tab_demo:
        uploaded = st.file_uploader("Optional learning image", type=["jpg", "jpeg", "png"], key="phase7_demo_upload")
        if uploaded is not None:
            demo_source, error = load_uploaded_image(uploaded)
            if error:
                st.error(error)
                demo_source = None
        else:
            demo_source = st.session_state.get("phase3_source_image") or st.session_state.get("phase4_source_image")

        if demo_source is None:
            st.info("Upload an image or first upload an image in another project page.")
        else:
            demo_rgb = pil_to_rgb_array(demo_source)
            demo_operation = st.selectbox("Before/after demonstration", [
                "RGB to Grayscale", "Red Channel", "Gaussian Blur", "Sharpening",
                "Canny Edge Detection", "Histogram Equalization"
            ], key="phase7_demo")

            if demo_operation == "RGB to Grayscale":
                result = rgb_to_grayscale(demo_rgb)
            elif demo_operation == "Red Channel":
                red, _, _ = rgb_channel_demo(demo_rgb)
                result = red
            elif demo_operation == "Gaussian Blur":
                result = apply_gaussian_blur(demo_rgb, 9)
            elif demo_operation == "Sharpening":
                result = apply_sharpen(demo_rgb)
            elif demo_operation == "Canny Edge Detection":
                result = canny(demo_rgb, 50, 150)
            else:
                result = histogram_equalization(demo_rgb)

            col_original, col_processed = st.columns(2)
            with col_original:
                st.markdown("<div class='panel-title'>Before</div>", unsafe_allow_html=True)
                st.image(demo_source, use_container_width=True)
            with col_processed:
                st.markdown("<div class='panel-title'>After</div>", unsafe_allow_html=True)
                st.image(result, use_container_width=True)

    with tab_viva:
        viva = {
            "What is the difference between RGB and HSV?": "RGB describes red, green, and blue components. HSV describes hue, saturation, and value, making color-range segmentation often more intuitive.",
            "How does Canny edge detection work?": "Canny reduces noise, calculates gradients, suppresses nonmaximum edge responses, and uses hysteresis thresholds to connect boundaries.",
            "Why might bilateral filtering preserve edges?": "It combines spatial closeness and pixel-intensity similarity, so it limits smoothing across strong intensity boundaries.",
            "What is transfer learning?": "It starts from weights pretrained on another dataset and reuses learned visual features, reducing training effort for a new task.",
            "What is the difference between confidence and accuracy?": "Confidence is a model's estimate for one prediction or box. Accuracy summarizes correct results across labeled samples.",
            "Why may ImageNet class names not fit a custom folder dataset?": "ImageNet folders and custom folder labels are not guaranteed to represent the same classes. Arbitrary folder-name mapping would be misleading.",
            "What does YOLO predict?": "YOLO predicts object bounding boxes and class probabilities in a single detection pass.",
            "What is precision?": "Precision is true positives divided by all predicted positives.",
            "What is recall?": "Recall is true positives divided by all actual positives.",
            "What is F1-score?": "F1-score is the harmonic mean of precision and recall.",
        }
        for question, answer in viva.items():
            with st.expander(question):
                st.markdown(answer)

    with tab_quiz:
        validate_quiz()
        for index, item in enumerate(QUIZ_QUESTIONS):
            selected = st.radio(
                f"{index + 1}. {item['question']}",
                item["options"],
                key=f"phase7_quiz_{index}",
            )
            if st.button(f"Check answer {index + 1}", key=f"phase7_check_{index}"):
                selected_index = item["options"].index(selected)
                if selected_index == item["answer"]:
                    st.success("Correct. " + item["explanation"])
                else:
                    st.error("Not quite. " + item["explanation"])


def render_detection_live_vision():
    page_header("Detection & Live Vision", "Real YOLOv8 nano object detection on CPU")

    st.markdown("<div class='section-heading'>Model setup</div>", unsafe_allow_html=True)
    available = detection_weight_status()
    st.metric("YOLOv8n weights", "Available" if available else "Missing")
    st.caption(f"Local weight path: {WEIGHT_PATH}")

    if st.button("Download or verify YOLOv8n weights", use_container_width=True):
        if available:
            st.success("Verified local YOLOv8n weights.")
        else:
            try:
                with st.status("Downloading official YOLOv8n weights...", expanded=True) as status:
                    path = download_detection_weights()
                    status.update(label="YOLOv8n weights ready", state="complete")
                st.success(f"Weights saved locally: {path}")
                st.rerun()
            except Exception as exc:
                st.error(f"Weight download failed: {exc}")

    mode = st.radio("Detection mode", ["Image Detection", "Webcam Snapshot"], horizontal=True)

    if not detection_weight_status():
        st.warning("YOLOv8n weights are missing. Download them explicitly above. Internet is required only for the initial download.")

    confidence = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05, key="phase6_confidence")
    iou = st.slider("IoU threshold", 0.05, 0.95, 0.45, 0.05, key="phase6_iou")
    image_size = st.select_slider("Inference resolution", options=[320, 416, 640], value=640, key="phase6_size")

    if detection_weight_status():
        try:
            filter_model = load_detector(WEIGHT_PATH)
            available_classes = list(filter_model.names.values())
            st.multiselect("Class filter (optional)", available_classes, key="phase6_selected_classes")
        except Exception:
            st.caption("Class names will appear after the local weights load successfully.")

    if mode == "Image Detection":
        uploaded = st.file_uploader("Detection image", type=["jpg", "jpeg", "png"], key="phase6_image")
        if uploaded is None:
            render_empty_state("No image selected", "Upload a JPG or PNG image to run object detection.")
        else:
            source, error = load_uploaded_image(uploaded)
            if error:
                st.error(error)
            elif detection_weight_status():
                original_col, result_col = st.columns(2, gap="large")
                with original_col:
                    st.markdown("<div class='panel-title'>Original image</div>", unsafe_allow_html=True)
                    st.image(source, use_container_width=True)

                if st.button("Run detection", use_container_width=True):
                    try:
                        model = load_detector(WEIGHT_PATH)
                        names = list(model.names.values())
                        selected_classes = st.session_state.get("phase6_selected_classes")
                        class_filter = None
                        if selected_classes:
                            class_filter = [index for index, name in model.names.items() if name in selected_classes]
                        annotated, detections, elapsed = detect_image(
                            model, source, confidence, iou, image_size, class_filter
                        )
                        with result_col:
                            st.markdown("<div class='panel-title'>Annotated result</div>", unsafe_allow_html=True)
                            st.image(annotated, use_container_width=True)

                        metric_cols = st.columns(3)
                        metric_cols[0].metric("Objects detected", len(detections))
                        metric_cols[1].metric("Inference time", f"{elapsed:.1f} ms")
                        metric_cols[2].metric("Device", "CPU")

                        if detections:
                            counts = {}
                            for detection in detections:
                                counts[detection["Class"]] = counts.get(detection["Class"], 0) + 1
                            st.markdown("<div class='section-heading'>Detection summary</div>", unsafe_allow_html=True)
                            st.dataframe(detections, use_container_width=True, hide_index=True)
                            st.bar_chart(counts, height=220)
                            st.caption("Object count by class: " + ", ".join(f"{name} ({count})" for name, count in counts.items()))
                        else:
                            st.info("No objects passed the selected confidence and IoU thresholds.")

                        result_pil = Image.fromarray(annotated.astype(np.uint8), mode="RGB")
                        buffer = BytesIO()
                        result_pil.save(buffer, format="PNG")
                        st.download_button("Download annotated PNG", buffer.getvalue(),
                                           "visionx_yolo_detection.png", "image/png",
                                           use_container_width=True)
                    except Exception as exc:
                        st.error(f"Detection failed: {exc}")

    else:
        st.caption("This uses the Streamlit browser-camera snapshot control. The browser may request camera permission and you choose or stop the camera using the control.")
        start_stop = st.columns(2)
        if start_stop[0].button("Start camera snapshot", use_container_width=True):
            st.session_state["phase6_camera_enabled"] = True
            st.rerun()
        if start_stop[1].button("Stop camera", use_container_width=True):
            st.session_state["phase6_camera_enabled"] = False
            st.rerun()

        if st.session_state.get("phase6_camera_enabled", False):
            frame = st.camera_input("Live camera snapshot")
            if frame is not None and detection_weight_status():
                camera_image = Image.open(frame).convert("RGB")
                try:
                    model = load_detector(WEIGHT_PATH)
                    annotated, detections, elapsed = detect_image(
                        model, camera_image, confidence, iou, image_size
                    )
                    st.image(annotated, caption="Detected camera snapshot", use_container_width=True)
                    fps = 1000 / elapsed if elapsed > 0 else 0
                    st.metric("FPS estimate", f"{fps:.1f}")
                    st.metric("Inference time", f"{elapsed:.1f} ms")
                    st.metric("Objects detected", len(detections))
                    if detections:
                        st.dataframe(detections, use_container_width=True, hide_index=True)
                except Exception as exc:
                    st.error(f"Camera inference failed: {exc}")

    st.info(detection_evaluation_notice())
    with st.expander("About YOLO and detection confidence"):
        st.markdown("**YOLOv8n** is a lightweight, pretrained object detector. It predicts bounding boxes and COCO class probabilities in a single pass. **Confidence** describes how strongly the model supports a single detected box; it is not dataset accuracy. **IoU** controls how much overlap is tolerated before duplicate detections are removed. Inference runs on CPU and downloaded weights enable offline use.")


def render_cv_algorithm_lab():
    page_header("CV Algorithm Lab", "Explore classical computer vision algorithms on local images")

    source_image = st.session_state.get("phase3_source_image")
    uploaded = st.file_uploader("Image for CV algorithms", type=["jpg", "jpeg", "png"], key="phase3_uploader")

    if uploaded is not None:
        source_image, error = load_uploaded_image(uploaded)
        if error:
            st.error(error)
            return
        st.session_state["phase3_source_image"] = source_image.copy()

    if source_image is None:
        render_empty_state("No image selected", "Upload an image or return to Image Processing Lab with an uploaded image.")
        return

    rgb_image = pil_to_rgb_array(source_image)

    category = st.selectbox("Algorithm category", [
        "Edge Detection", "Image Thresholding", "Image Segmentation",
        "Contour & Shape Analysis", "Hough Transform", "Feature Detection"
    ], key="phase3_category")

    algorithms = {
        "Edge Detection": ["Canny Edge Detection", "Sobel Edge Detection", "Laplacian Edge Detection"],
        "Image Thresholding": ["Binary Thresholding", "Binary Inverse Thresholding", "Adaptive Mean Thresholding", "Adaptive Gaussian Thresholding", "Otsu Thresholding"],
        "Image Segmentation": ["HSV Color Segmentation", "Watershed Segmentation"],
        "Contour & Shape Analysis": ["Contour Detection"],
        "Hough Transform": ["Hough Line Transform", "Probabilistic Hough Line Transform", "Hough Circle Transform"],
        "Feature Detection": ["Harris Corner Detection", "ORB Feature Detection", "SIFT Feature Detection"],
    }
    algorithm = st.selectbox("Algorithm", algorithms[category], key="phase3_algorithm")

    processed = rgb_image.copy()
    mask = None
    metrics = []
    parameter_text = "Default parameters"

    st.markdown("<div class='section-heading'>Parameters</div>", unsafe_allow_html=True)

    if algorithm == "Canny Edge Detection":
        minimum = st.slider("Minimum threshold", 0, 255, 50, key="phase3_canny_min")
        maximum = st.slider("Maximum threshold", 0, 255, 150, key="phase3_canny_max")
        processed = canny(rgb_image, minimum, maximum)
        parameter_text = f"Minimum: {minimum}, Maximum: {maximum}"

    elif algorithm == "Sobel Edge Detection":
        axis = st.selectbox("Sobel direction", ["X", "Y", "Combined"], key="phase3_sobel_axis")
        kernel = st.slider("Kernel size", 1, 31, 3, 2, key="phase3_sobel_kernel")
        processed = sobel(rgb_image, axis, kernel)
        parameter_text = f"Direction: {axis}, Kernel: {kernel}"

    elif algorithm == "Laplacian Edge Detection":
        kernel = st.slider("Kernel size", 1, 31, 3, 2, key="phase3_laplacian_kernel")
        processed = laplacian(rgb_image, kernel)
        parameter_text = f"Kernel: {kernel}"

    elif category == "Image Thresholding":
        if "Adaptive" in algorithm:
            block_size = st.slider("Adaptive block size", 3, 99, 11, 2, key="phase3_adaptive_block")
            c_value = st.slider("C value", -20, 20, 2, key="phase3_threshold_c")
            processed = threshold_image(rgb_image, algorithm, block_size=block_size, c_value=c_value)
            parameter_text = f"Block size: {block_size}, C: {c_value}"
        elif algorithm == "Otsu Thresholding":
            maximum = st.slider("Maximum threshold value", 1, 255, 255, key="phase3_otsu_max")
            processed = threshold_image(rgb_image, algorithm, maximum=maximum)
            parameter_text = f"Maximum: {maximum}, Threshold: automatic"
        else:
            threshold_value = st.slider("Threshold value", 0, 255, 127, key="phase3_threshold_value")
            maximum = st.slider("Maximum threshold value", 1, 255, 255, key="phase3_threshold_max")
            processed = threshold_image(rgb_image, algorithm, threshold_value, maximum)
            parameter_text = f"Threshold: {threshold_value}, Maximum: {maximum}"

    elif category == "Image Segmentation":
        lower_h = st.slider("Lower Hue", 0, 179, 35, key="phase3_h_lower")
        lower_s = st.slider("Lower Saturation", 0, 255, 40, key="phase3_s_lower")
        lower_v = st.slider("Lower Value", 0, 255, 40, key="phase3_v_lower")
        upper_h = st.slider("Upper Hue", 0, 179, 85, key="phase3_h_upper")
        upper_s = st.slider("Upper Saturation", 0, 255, 255, key="phase3_s_upper")
        upper_v = st.slider("Upper Value", 0, 255, 255, key="phase3_v_upper")
        mask, processed = hsv_segmentation(rgb_image,
                                           (lower_h, lower_s, lower_v),
                                           (upper_h, upper_s, upper_v),
                                           watershed=algorithm == "Watershed Segmentation")
        parameter_text = f"Lower: ({lower_h},{lower_s},{lower_v}), Upper: ({upper_h},{upper_s},{upper_v})"
        metrics.append(("Masked pixels", int(np.count_nonzero(cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY) > 0))))

    elif algorithm == "Contour Detection":
        threshold_value = st.slider("Binary threshold", 0, 255, 127, key="phase3_contour_threshold")
        minimum_area = st.slider("Minimum contour area", 0, 50000, 100, 10, key="phase3_contour_area")
        show_hull = st.checkbox("Show convex hull", value=True, key="phase3_contour_hull")
        processed, _, records = analyze_contours(rgb_image, threshold_value, None, minimum_area, show_hull)
        parameter_text = f"Threshold: {threshold_value}, Minimum area: {minimum_area} px²"
        metrics.append(("Objects detected", len(records)))
        if records:
            largest = max(records, key=lambda item: item["Area"])
            metrics.append(("Largest area", f"{largest['Area']:.1f} px²"))
            metrics.append(("Largest perimeter", f"{largest['Perimeter']:.1f} px"))
            metrics.append(("Largest bounding box", largest["Bounding box"]))

    elif algorithm in ("Hough Line Transform", "Probabilistic Hough Line Transform"):
        threshold_value = st.slider("Hough threshold", 1, 300, 100, key="phase3_line_threshold")
        if algorithm == "Probabilistic Hough Line Transform":
            minimum_length = st.slider("Minimum line length", 1, 300, 50, key="phase3_line_length")
            maximum_gap = st.slider("Maximum line gap", 1, 200, 10, key="phase3_line_gap")
            processed, count = hough_lines(rgb_image, threshold_value, minimum_length, maximum_gap, True)
            parameter_text = f"Threshold: {threshold_value}, Min length: {minimum_length}, Max gap: {maximum_gap}"
        else:
            processed, count = hough_lines(rgb_image, threshold_value, probabilistic=False)
            parameter_text = f"Threshold: {threshold_value}"
        metrics.append(("Lines detected", count))

    elif algorithm == "Hough Circle Transform":
        minimum_distance = st.slider("Minimum circle distance", 1, 200, 20, key="phase3_circle_distance")
        edge_threshold = st.slider("Circle edge threshold", 1, 300, 100, key="phase3_circle_edge")
        accumulator = st.slider("Circle accumulator threshold", 1, 200, 30, key="phase3_circle_accumulator")
        minimum_radius = st.slider("Minimum radius", 1, 100, 5, key="phase3_circle_min")
        maximum_radius = st.slider("Maximum radius", 2, 300, 50, key="phase3_circle_max")
        processed, count = hough_circles(rgb_image, minimum_distance, edge_threshold,
                                         accumulator, minimum_radius, maximum_radius)
        parameter_text = f"Min dist: {minimum_distance}, Edge: {edge_threshold}, Accumulator: {accumulator}, Radius: {minimum_radius}-{maximum_radius}"
        metrics.append(("Circles detected", count))

    elif category == "Feature Detection":
        if algorithm == "Harris Corner Detection":
            block_size = st.slider("Block size", 2, 15, 2, key="phase3_harris_block")
            k_size = st.slider("Sobel kernel size", 1, 31, 3, 2, key="phase3_harris_kernel")
            k_value = st.slider("Harris k value", 0.01, 0.06, 0.04, 0.01, key="phase3_harris_k")
            sensitivity = st.slider("Response threshold", 0.001, 0.100, 0.010, 0.001, key="phase3_harris_threshold")
            processed, count = harris_corners(rgb_image, block_size, k_size, k_value, sensitivity)
            parameter_text = f"Block: {block_size}, Kernel: {k_size}, k: {k_value:.2f}, Threshold: {sensitivity:.3f}"
            metrics.append(("Corner responses", count))
        elif algorithm == "ORB Feature Detection":
            maximum_features = st.slider("Maximum features", 50, 3000, 500, 50, key="phase3_orb_features")
            scale_factor = st.slider("Scale factor", 1.1, 2.0, 1.2, 0.1, key="phase3_orb_scale")
            processed, count = orb_features(rgb_image, maximum_features, scale_factor)
            parameter_text = f"Maximum features: {maximum_features}, Scale factor: {scale_factor:.1f}"
            metrics.append(("Keypoints detected", count))
        else:
            processed, count, sift_error = sift_features(rgb_image)
            if sift_error:
                st.warning(sift_error)
                processed = rgb_image.copy()
                parameter_text = "SIFT unavailable"
            else:
                parameter_text = "SIFT automatic parameters"
                metrics.append(("Keypoints detected", count))

    reset_prefix = "phase3_"
    if st.button("Reset algorithm parameters", use_container_width=True):
        for key in list(st.session_state.keys()):
            if key.startswith(reset_prefix) and key not in ("phase3_source_image", "phase3_uploader"):
                del st.session_state[key]
        st.rerun()

    st.markdown("<div class='section-heading'>Image comparison</div>", unsafe_allow_html=True)
    original_col, processed_col = st.columns(2, gap="large")
    with original_col:
        st.markdown("<div class='panel-title'>Original</div>", unsafe_allow_html=True)
        st.image(rgb_image, use_container_width=True)
    with processed_col:
        st.markdown("<div class='panel-title'>Processed result</div>", unsafe_allow_html=True)
        if mask is not None:
            st.image(mask, caption="Generated mask", use_container_width=True)
            st.image(processed, caption="Segmented result", use_container_width=True)
        else:
            st.image(processed, use_container_width=True)

    st.markdown(
        f"<div class='property-row'><span>Selected algorithm</span><strong>{algorithm}</strong></div>"
        f"<div class='property-row'><span>Parameters</span><strong>{parameter_text}</strong></div>",
        unsafe_allow_html=True,
    )

    if metrics:
        metric_cols = st.columns(len(metrics))
        for index, (label, value) in enumerate(metrics):
            metric_cols[index].metric(label, value)

    with st.expander("Educational explanation"):
        st.markdown(cv_explanation(algorithm))

    processed_pil = Image.fromarray(processed.astype(np.uint8), mode="RGB")
    buffer = BytesIO()
    processed_pil.save(buffer, format="PNG")
    st.download_button("Download processed PNG", buffer.getvalue(),
                       file_name="visionx_cv_algorithm.png", mime="image/png",
                       use_container_width=True)


def cv_explanation(algorithm):
    explanations = {
        "Canny Edge Detection": "**What:** Detects strong boundaries using gradient magnitude and hysteresis.\n\n**Why:** Useful before contour detection or object analysis.\n\n**How:** It applies gradients, suppresses weak edges, and follows connected strong edges.\n\n**Parameters:** Minimum and maximum thresholds control which gradient responses are accepted.\n\n**Example:** Finding the borders of coins or a page in a photograph.",
        "Sobel Edge Detection": "**What:** Measures intensity change horizontally, vertically, or in both directions.\n\n**Why:** It exposes edges and is suitable for directional gradients.\n\n**How:** It convolves the grayscale image with Sobel kernels.\n\n**Parameters:** Direction selects X, Y, or combined gradients; kernel size controls smoothing and detail.\n\n**Example:** Locating vertical building edges.",
        "Laplacian Edge Detection": "**What:** Uses a second derivative to highlight rapid intensity transitions.\n\n**Why:** It identifies edge regions independent of direction.\n\n**How:** A Laplacian convolution response is converted to an absolute 8-bit image.\n\n**Parameters:** Kernel size controls the neighborhood used for the response.\n\n**Example:** Detecting fine outlines in a texture.",
        "Binary Thresholding": "**What:** Converts pixels below a threshold to one value and the rest to another.\n\n**Why:** It creates simple binary representations for masks and shape analysis.\n\n**How:** `dst = max if src > threshold else 0`.\n\n**Parameters:** Threshold and maximum value control the binary boundary and foreground intensity.",
        "Binary Inverse Thresholding": "**What:** Creates an inverted binary image.\n\n**Why:** It makes dark regions foreground when the processing stage expects that representation.\n\n**How:** Pixels above the threshold become 0 and pixels below become the maximum value.",
        "Adaptive Mean Thresholding": "**What:** Calculates a local mean threshold for each neighborhood.\n\n**Why:** It handles uneven illumination better than one global threshold.\n\n**Parameters:** Block size defines the neighborhood and C is subtracted from the local mean.",
        "Adaptive Gaussian Thresholding": "**What:** Calculates a weighted Gaussian local threshold.\n\n**Why:** It is useful for uneven lighting while retaining neighborhood weighting.\n\n**Parameters:** Block size controls locality and C controls bias.",
        "Otsu Thresholding": "**What:** Automatically chooses a threshold that separates background and foreground.\n\n**Why:** It avoids manual threshold selection for bimodal grayscale images.\n\n**How:** It minimizes within-class intensity variance.",
        "HSV Color Segmentation": "**What:** Selects pixels based on hue, saturation, and value ranges.\n\n**Why:** Color is often easier to isolate in HSV than RGB.\n\n**How:** The image is converted to HSV, and pixels outside the lower/upper range become zero.",
        "Watershed Segmentation": "**What:** Labels regions using a flooding algorithm over image intensity.\n\n**Why:** It can separate touching objects.\n\n**How:** Reliable foreground and background seeds are generated, then watershed boundaries are marked.",
        "Contour Detection": "**What:** Finds boundary curves and analyzes enclosed shapes.\n\n**Why:** Useful for object counting and geometry extraction.\n\n**How:** It thresholds the image and follows external connected boundaries.\n\n**Parameters:** Threshold and minimum area reduce noise and tiny detections.",
        "Hough Line Transform": "**What:** Detects infinite lines in an edge image using parameter voting.\n\n**Why:** It is robust to broken lines and small edge gaps.\n\n**Parameters:** Threshold controls how many votes a line needs.",
        "Probabilistic Hough Line Transform": "**What:** Detects individual finite line segments.\n\n**Why:** It is faster and directly provides segment endpoints.\n\n**Parameters:** Threshold controls votes, minimum length ignores short segments, and maximum gap joins nearby endpoints.",
        "Hough Circle Transform": "**What:** Detects circular shapes by voting for center and radius combinations.\n\n**Why:** Useful for coins, cells, pupils, and round objects.\n\n**Parameters:** Minimum distance separates centers; edge and accumulator thresholds control sensitivity; radius limits expected sizes.",
        "Harris Corner Detection": "**What:** Measures local intensity change to find corner-like points.\n\n**Why:** Corners are stable landmarks for alignment and tracking.\n\n**How:** The Harris response evaluates gradients in two directions.\n\n**Parameters:** Block and kernel sizes control local neighborhoods; k and threshold control sensitivity.",
        "ORB Feature Detection": "**What:** Finds binary local features and keypoints.\n\n**Why:** ORB is fast and suitable for lightweight matching and tracking.\n\n**Parameters:** Maximum features limits output and scale factor controls the pyramid scale step.",
        "SIFT Feature Detection": "**What:** Finds scale- and rotation-invariant keypoints where available.\n\n**Why:** It is useful for robust image matching.\n\n**How:** SIFT identifies stable extrema across scales and describes local gradients.\n\n**Availability:** This build may require a compatible OpenCV package.",
    }
    return explanations.get(algorithm, "This algorithm processes the uploaded RGB image locally with OpenCV.")


def render_future_page(title, description):
    page_header(title, description)
    render_empty_state("Module in development", "This module is coming soon. It has not been implemented in Phase 1.")


if page == "Dashboard":
    render_dashboard()
elif page == "Image Processing Lab":
    render_image_lab()
elif page == "CV Algorithm Lab":
    render_cv_algorithm_lab()
elif page == "AI Model Arena":
    render_ai_model_arena()
elif page == "Benchmark & Evaluation":
    render_benchmark_evaluation()
elif page == "Detection & Live Vision":
    render_detection_live_vision()
elif page == "Learn & Explore":
    render_learn_explore()
