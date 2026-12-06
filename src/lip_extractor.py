import cv2


def extract_mouth_regions(frames, detections, output_size=(96, 48)):
    """
    Extract an approximate lower-face mouth crop from each frame where a face
    was detected, and resize each crop to a consistent dimension.

    Note: This uses a simple lower-face bounding-box ratio rather than facial
    landmark detection.

    Returns:
        mouth_crops: list of dicts with keys 'frame_idx' and 'mouth_bgr'.
        error: error message string or None.
    """
    if not frames or not detections:
        return [], "Frames or face detections are missing for mouth extraction."

    mouth_crops = []
    frame_h, frame_w = frames[0].shape[:2]

    for det in detections:
        bbox = det.get("bbox")
        idx = det.get("frame_idx", 0)
        if bbox is None or idx >= len(frames):
            continue

        x, y, w, h = bbox

        # Approximate mouth region in the lower third of the detected face box
        mouth_x1 = int(x + 0.25 * w)
        mouth_x2 = int(x + 0.75 * w)
        mouth_y1 = int(y + 0.65 * h)
        mouth_y2 = int(y + 0.92 * h)

        # Clamp coordinates to frame boundaries
        mouth_x1 = max(0, min(mouth_x1, frame_w - 1))
        mouth_x2 = max(mouth_x1 + 1, min(mouth_x2, frame_w))
        mouth_y1 = max(0, min(mouth_y1, frame_h - 1))
        mouth_y2 = max(mouth_y1 + 1, min(mouth_y2, frame_h))

        crop = frames[idx][mouth_y1:mouth_y2, mouth_x1:mouth_x2]
        if crop.size == 0:
            continue

        resized_mouth = cv2.resize(crop, output_size, interpolation=cv2.INTER_AREA)
        mouth_crops.append(
            {
                "frame_idx": idx,
                "mouth_bgr": resized_mouth,
            }
        )

    return mouth_crops, None