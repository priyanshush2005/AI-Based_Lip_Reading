import cv2


def _load_face_cascade():
    """Load OpenCV's built-in frontal face Haar Cascade classifier."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        return None
    return cascade


def detect_faces_in_frames(frames, scale_factor=1.1, min_neighbors=5, min_size=(50, 50)):
    """
    Detect the primary face in each BGR frame using Haar Cascade.

    Returns:
        detections: list of dicts with keys 'frame_idx', 'bbox' (x, y, w, h),
                    and 'annotated_bgr' (frame with bounding box drawn).
        detected_count: number of frames where at least one face was found.
        error: error message string or None.
    """
    if not frames:
        return [], 0, "No frames provided for face detection."

    cascade = _load_face_cascade()
    if cascade is None:
        return [], 0, "Failed to load OpenCV Haar Cascade face detector."

    detections = []
    detected_count = 0

    for idx, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size,
        )

        annotated = frame.copy()
        best_bbox = None

        if len(faces) > 0:
            detected_count += 1
            # Pick the largest detected face box by area (w * h)
            x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
            best_bbox = (int(x), int(y), int(w), int(h))
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 255), 2)

        detections.append(
            {
                "frame_idx": idx,
                "bbox": best_bbox,
                "annotated_bgr": annotated,
            }
        )

    return detections, detected_count, None