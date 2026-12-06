import os
import cv2
import streamlit as st

from src.video_processor import (
    save_uploaded_video,
    get_video_info,
    validate_video_duration,
    extract_frames,
)
from src.face_detector import detect_faces_in_frames
from src.lip_extractor import extract_mouth_regions
from src.predictor import predict_lip_reading


st.set_page_config(
    page_title="AI-Based Lip Reading System",
    layout="wide",
)

with st.sidebar:
    st.subheader("Video Input")
    uploaded_file = st.file_uploader(
        "Select silent video (~5s)",
        type=["mp4", "avi", "mov"],
        help="Accepted formats: MP4, AVI, MOV (max ~5.5 seconds)",
    )

    if uploaded_file is not None:
        st.video(uploaded_file)
        st.caption(f"Filename: `{uploaded_file.name}`")

    process_clicked = st.button(
        "Process Video",
        type="primary",
        use_container_width=True,
        disabled=(uploaded_file is None),
    )

    st.divider()
    st.subheader("Pipeline Parameters")
    st.caption(
        "- Frame resize: `224 x 224`\n"
        "- Face detector: OpenCV Haar Cascade\n"
        "- Mouth crop: Lower-face ROI (`96 x 48`)\n"
        "- Sequence model: Pending integration"
    )

st.title("AI-Based Lip Reading System")
st.write(
    "Visual speech preprocessing pipeline for silent video validation, frame extraction, "
    "frontal face detection, and approximate lower-face mouth region cropping."
)
st.divider()

if not process_clicked:
    with st.container(border=True):
        st.subheader("Ready to Process")
        st.write(
            "Upload a silent video clip (~5 seconds) from the left panel and click **Process Video** "
            "to inspect extracted frames, face bounding boxes, and cropped mouth sequences."
        )
    st.stop()

progress = st.progress(0, text="Validating video file...")
temp_video_path, err = save_uploaded_video(uploaded_file)

if err:
    progress.empty()
    st.error(err)
    st.stop()

info, err = get_video_info(temp_video_path)
if err:
    progress.empty()
    st.error(err)
    st.stop()

is_valid, dur_err = validate_video_duration(info["duration"])
if not is_valid:
    progress.empty()
    st.error(dur_err)
    st.stop()

progress.progress(25, text="Extracting frames...")
frames, err = extract_frames(temp_video_path, resize_dim=(224, 224))
if err:
    progress.empty()
    st.error(err)
    st.stop()

progress.progress(55, text="Detecting faces...")
detections, detected_count, err = detect_faces_in_frames(frames)
if err:
    progress.empty()
    st.error(err)
    st.stop()

progress.progress(80, text="Cropping mouth regions...")
mouth_crops, err = extract_mouth_regions(frames, detections, output_size=(96, 48))
if err:
    progress.empty()
    st.error(err)
    st.stop()

prediction_result = predict_lip_reading(mouth_crops)
progress.empty()

if temp_video_path and os.path.exists(temp_video_path):
    try:
        os.remove(temp_video_path)
    except OSError:
        pass

st.success("Processing complete.")

with st.container(border=True):
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Duration", f"{info['duration']} s", f"{info['fps']} FPS")
    col2.metric("Extracted Frames", len(frames), "224x224 px")
    col3.metric("Faces Detected", f"{detected_count} / {len(frames)}")
    col4.metric("Mouth Crops", len(mouth_crops), "96x48 px")

if detected_count == 0:
    st.warning(
        "No frontal face was detected in the extracted frames. "
        "Ensure even front lighting and a clear front-facing camera angle."
    )

tab_faces, tab_mouths, tab_model = st.tabs(
    ["Face Detection", "Mouth Regions", "Prediction Module"]
)

with tab_faces:
    face_samples = [d for d in detections if d["bbox"] is not None][:6]
    if not face_samples:
        face_samples = detections[:6]

    cols = st.columns(3)
    for i, item in enumerate(face_samples):
        rgb_img = cv2.cvtColor(item["annotated_bgr"], cv2.COLOR_BGR2RGB)
        with cols[i % 3]:
            st.image(rgb_img, caption=f"Frame {item['frame_idx']}", use_container_width=True)

with tab_mouths:
    st.caption(
        "Lower-face bounding-box crops resized to 96x48 (approximate region, not landmark-based lip tracking)."
    )
    if mouth_crops:
        cols = st.columns(6)
        for i, crop_item in enumerate(mouth_crops[:12]):
            rgb_mouth = cv2.cvtColor(crop_item["mouth_bgr"], cv2.COLOR_BGR2RGB)
            with cols[i % 6]:
                st.image(rgb_mouth, caption=f"Frame {crop_item['frame_idx']}", use_container_width=True)
    else:
        st.info("No mouth regions extracted because no face bounding boxes were found.")

with tab_model:
    with st.container(border=True):
        st.subheader("Sequence Recognition Status")
        st.info(prediction_result["message"])