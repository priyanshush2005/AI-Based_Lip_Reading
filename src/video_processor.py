import os
import tempfile
import cv2


ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov"}
MAX_DURATION_SECONDS = 5.5


def save_uploaded_video(uploaded_file):
    """Save a Streamlit UploadedFile to a temporary file and return its path."""
    if uploaded_file is None:
        return None, "No video file uploaded."

    ext = os.path.splitext(uploaded_file.name)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return None, f"Unsupported file format '{ext}'. Please upload MP4, AVI, or MOV."

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp_file:
        tmp_file.write(uploaded_file.getbuffer())
        return tmp_file.name, None


def get_video_info(video_path):
    """Return duration in seconds, FPS, and frame count for a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Unable to read the uploaded video file. It may be corrupted."

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if fps is None or fps <= 0 or frame_count <= 0:
        return None, "Could not determine valid video duration or frame rate."

    duration = frame_count / fps
    return {
        "duration": round(duration, 2),
        "fps": round(fps, 2),
        "total_frames_raw": frame_count,
    }, None


def validate_video_duration(duration, max_seconds=MAX_DURATION_SECONDS):
    """Validate that the video is roughly 5 seconds long."""
    if duration <= 0:
        return False, "Invalid video duration."
    if duration > max_seconds:
        return (
            False,
            f"Video duration is {duration:.2f}s. Please upload a video of approximately 5 seconds (max {max_seconds}s).",
        )
    return True, None


def extract_frames(video_path, resize_dim=(224, 224), max_frames=150):
    """Extract consecutive BGR frames, resize them, and return the list."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], "Failed to open video for frame extraction."

    frames = []
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        resized = cv2.resize(frame, resize_dim, interpolation=cv2.INTER_AREA)
        frames.append(resized)

    cap.release()

    if not frames:
        return [], "No frames could be extracted from the video."

    return frames, None