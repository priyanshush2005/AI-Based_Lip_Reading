import os


def check_local_model_weights(models_dir="models"):
    """Check if any local model weight file (.h5, .keras, .pt, .pth) exists."""
    if not os.path.isdir(models_dir):
        return []

    supported_ext = {".h5", ".keras", ".pt", ".pth"}
    found = []
    for fname in sorted(os.listdir(models_dir)):
        ext = os.path.splitext(fname)[1].lower()
        if ext in supported_ext:
            found.append(os.path.join(models_dir, fname))
    return found


def predict_lip_reading(mouth_crops):
    """
    Placeholder module for future lip-reading model inference.
    Does not generate random, hardcoded, or fake text predictions.
    """
    weights = check_local_model_weights()

    if weights:
        return {
            "status": "pending_integration",
            "message": (
                f"Found local model file(s) ({', '.join(os.path.basename(w) for w in weights)}), "
                "but automated inference is not yet wired into this pipeline. "
                "Video preprocessing and mouth-region extraction are implemented."
            ),
        }

    return {
        "status": "under_development",
        "message": (
            "AI text prediction module is under development. "
            "Video preprocessing and mouth-region extraction are implemented."
        ),
    }