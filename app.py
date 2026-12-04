from io import BytesIO
from pathlib import Path
import tempfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from detector import ObjectDetector
from utils import (
    format_class_summary,
    get_average_confidence,
    get_detected_class_names,
)
from video_processor import process_video


st.set_page_config(
    page_title="AI Vision Object Detection",
    page_icon="🎯",
    layout="wide",
)

st.markdown(
    """
    <style>
        .st-key-camera_snapshot video,
        .st-key-camera_snapshot img {
            transform: scaleX(-1) !important;
            -webkit-transform: scaleX(-1) !important;
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_detector() -> ObjectDetector:
    return ObjectDetector()


def uploaded_file_to_frame(
    uploaded_file,
    mirror: bool = False,
) -> np.ndarray:
    image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(image)

    frame = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2BGR,
    )

    if mirror:
        frame = cv2.flip(frame, 1)

    return frame


def frame_to_png_bytes(frame: np.ndarray) -> bytes:
    success, encoded_image = cv2.imencode(".png", frame)

    if not success:
        raise RuntimeError("Could not encode the processed image.")

    return BytesIO(encoded_image.tobytes()).getvalue()


def main() -> None:
    st.title("AI Vision — Object Detection")

    st.write(
        "Detect objects in images, camera snapshots, and videos "
        "using a pretrained YOLO11 model."
    )

    detector = load_detector()

    with st.sidebar:
        st.header("Detection settings")

        input_mode = st.radio(
            "Input source",
            options=[
                "Upload image",
                "Camera snapshot",
                "Upload video",
            ],
        )

        confidence = st.slider(
            "Confidence threshold",
            min_value=0.10,
            max_value=0.95,
            value=0.50,
            step=0.05,
        )

        st.markdown("---")
        st.write("Model: `YOLO11n`")
        st.write(f"Input mode: `{input_mode}`")

    uploaded_file = None

    if input_mode == "Upload image":
        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"],
        )

    elif input_mode == "Camera snapshot":
        uploaded_file = st.camera_input(
            "Take a picture",
            key="camera_snapshot",
        )

    else:
        uploaded_file = st.file_uploader(
            "Upload a video",
            type=["mp4", "mov", "avi"],
        )

    if input_mode == "Upload video":
        if uploaded_file is None:
            st.info("Upload a video to begin detection.")
            return

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_directory_path = Path(temporary_directory)

            input_path = temporary_directory_path / uploaded_file.name
            output_path = temporary_directory_path / "processed_video.mp4"

            input_path.write_bytes(uploaded_file.getbuffer())

            progress_bar = st.progress(0.0)
            status_text = st.empty()

            def update_progress(progress: float) -> None:
                progress_bar.progress(progress)
                status_text.write(
                    f"Processing video: {progress:.0%}"
                )

            with st.spinner("Processing video..."):
                process_video(
                    input_path=input_path,
                    output_path=output_path,
                    detector=detector,
                    confidence=confidence,
                    progress_callback=update_progress,
                )

            progress_bar.progress(1.0)
            status_text.success("Video processing completed.")

            processed_video_bytes = output_path.read_bytes()

            st.subheader("Processed video")
            st.video(processed_video_bytes)

            st.download_button(
                label="Download processed video",
                data=processed_video_bytes,
                file_name="processed_video.mp4",
                mime="video/mp4",
            )

        return

    if uploaded_file is None:
        if input_mode == "Camera snapshot":
            st.info("Take a picture to begin detection.")
        else:
            st.info("Upload an image to begin detection.")

        return

    frame = uploaded_file_to_frame(
        uploaded_file,
        mirror=input_mode == "Camera snapshot",
    )

    with st.spinner("Detecting objects..."):
        results = detector.detect(
            frame,
            confidence=confidence,
        )

    result = results[0]
    annotated_frame = result.plot()

    class_names = get_detected_class_names(result)
    object_count = len(result.boxes)
    average_confidence = get_average_confidence(result)
    class_summary = format_class_summary(class_names)

    original_column, result_column = st.columns(2)

    with original_column:
        st.subheader("Original image")
        st.image(
            cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            ),
            use_container_width=True,
        )

    with result_column:
        st.subheader("Detection result")
        st.image(
            cv2.cvtColor(
                annotated_frame,
                cv2.COLOR_BGR2RGB,
            ),
            use_container_width=True,
        )

    metric_one, metric_two, metric_three = st.columns(3)

    metric_one.metric(
        "Detected objects",
        object_count,
    )

    metric_two.metric(
        "Average confidence",
        f"{average_confidence:.0%}",
    )

    metric_three.metric(
        "Detected classes",
        len(set(class_names)),
    )

    st.subheader("Detection summary")

    if class_summary:
        st.success(class_summary)
    else:
        st.warning(
            "No objects were detected with the selected confidence threshold."
        )

    result_bytes = frame_to_png_bytes(annotated_frame)

    st.download_button(
        label="Download detection result",
        data=result_bytes,
        file_name="detection_result.png",
        mime="image/png",
    )


if __name__ == "__main__":
    main()