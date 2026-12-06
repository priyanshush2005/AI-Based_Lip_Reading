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
    page_icon="👄",
    layout="wide",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(90deg, #0f172a 0%, #1e3a8a 100%);
            padding: 1.25rem 1.5rem;
            border-radius: 10px;
            border-left: 5px solid #38bdf8;
            color: #f8fafc;
            margin-bottom: 1.2rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.8rem;
            color: #ffffff;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            color: #cbd5e1;
            font-size: 0.98rem;
        }
        .section-card {
            background-color: #0f172a;
            border: 1px solid #1e293b;
            border-radius: 8px;
            padding: 1rem;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="main-header">
        <h1>AI-Based Lip Reading System</h1>
        <p>
            Major Project Prototype (~50% Milestone): Upload a ~5-second silent video to validate,
            extract frames, detect faces using Haar Cascades, and crop approximate lower-face mouth regions.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.subheader("1. Upload Video")
uploaded_file = st.file_uploader(
    "Choose a silent video (~5 seconds, MP4, AVI, or MOV)",
    type=["mp4", "avi", "mov"],
)

temp_video_path = None
if uploaded_file is not None:
    st.video(uploaded_file)

process_clicked = st.button("Process Video", type="primary", disabled=(uploaded_file is None))

if process_clicked:
    progress = st.progress(0, text="Validating uploaded video...")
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

    progress.progress(25, text="Extracting and resizing video frames...")
    frames, err = extract_frames(temp_video_path, resize_dim=(224, 224))
    if err:
        progress.empty()
        st.error(err)
        st.stop()

    progress.progress(55, text="Running Haar Cascade face detection...")
    detections, detected_count, err = detect_faces_in_frames(frames)
    if err:
        progress.empty()
        st.error(err)
        st.stop()

    progress.progress(80, text="Extracting approximate mouth regions...")
    mouth_crops, err = extract_mouth_regions(frames, detections, output_size=(96, 48))
    if err:
        progress.empty()
        st.error(err)
        st.stop()

    prediction_result = predict_lip_reading(mouth_crops)
    progress.progress(100, text="Processing complete.")

    # Clean up temporary video file
    if temp_video_path and os.path.exists(temp_video_path):
        try:
            os.remove(temp_video_path)
        except OSError:
            pass

    st.success("Video processing completed successfully.")

    st.subheader("2. Processing Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Video Duration", f"{info['duration']} s")
    col2.metric("Extracted Frames", len(frames))
    col3.metric("Faces Detected", f"{detected_count} / {len(frames)}")
    col4.metric("Mouth Crops", len(mouth_crops))

    if detected_count == 0:
        st.warning(
            "No frontal face was detected in the video frames. Try better lighting, "
            "a clearer front-facing view, or a video closer to the camera."
        )

    st.subheader("3. Face Detection Previews")
    face_samples = [d for d in detections if d["bbox"] is not None][:6]
    if not face_samples:
        face_samples = detections[:6]

    face_cols = st.columns(min(3, max(1, len(face_samples))))
    for i, item in enumerate(face_samples):
        rgb_img = cv2.cvtColor(item["annotated_bgr"], cv2.COLOR_BGR2RGB)
        with face_cols[i % len(face_cols)]:
            st.image(rgb_img, caption=f"Frame {item['frame_idx']}", use_container_width=True)

    st.subheader("4. Approximate Mouth-Region Gallery")
    st.caption(
        "Note: Crops are taken from the lower portion of the detected face box as an approximate "
        "mouth region (not precise facial/lip landmark tracking)."
    )
    if mouth_crops:
        mouth_cols = st.columns(min(6, len(mouth_crops)))
        for i, crop_item in enumerate(mouth_crops[:12]):
            rgb_mouth = cv2.cvtColor(crop_item["mouth_bgr"], cv2.COLOR_BGR2RGB)
            with mouth_cols[i % len(mouth_cols)]:
                st.image(rgb_mouth, caption=f"Frame {crop_item['frame_idx']}", use_container_width=True)
    else:
        st.info("No mouth-region crops available because no face was detected.")

    st.subheader("5. AI Prediction Module Status")
    st.info(prediction_result["message"])