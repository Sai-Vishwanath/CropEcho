import hashlib
import hmac
import os
import threading
import torch
from PIL import Image

YOLOV5_HUB_REF = "ultralytics/yolov5:915bbf2"
EXPECTED_WEIGHTS_SHA256 = "9491153e0f894b9f4672b77ce6d524b0d7d2629ca2f60fbc0cc22cf6110d0278"
_HASH_CHUNK_SIZE = 1024 * 1024

_MODEL_CACHE = {}
_MODEL_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()


def _verify_sha256(model_path, expected):
    if not os.path.isfile(model_path):
        raise RuntimeError(f"YOLOv5 weights file not found: {model_path}")
    digest = hashlib.sha256()
    try:
        with open(model_path, "rb") as fh:
            for chunk in iter(lambda: fh.read(_HASH_CHUNK_SIZE), b""):
                digest.update(chunk)
    except OSError as e:
        raise RuntimeError(f"Unable to read YOLOv5 weights file: {type(e).__name__}") from e
    actual = digest.hexdigest()
    if not hmac.compare_digest(actual.lower(), expected.lower()):
        raise RuntimeError("YOLOv5 weights SHA-256 verification failed")
    return actual


def _get_model(model_path):
    resolved_path = os.path.abspath(model_path)
    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(resolved_path)
        if model is None:
            _verify_sha256(resolved_path, EXPECTED_WEIGHTS_SHA256)
            # Load the custom YOLOv5 model from a pinned hub commit
            try:
                model = torch.hub.load(YOLOV5_HUB_REF, 'custom', path=resolved_path, force_reload=False)
            except Exception as e:
                raise RuntimeError(f"Error loading YOLOv5 model: {e}") from e
            _MODEL_CACHE[resolved_path] = model
        return model


def predict_wheat_quality(image_path, model_path='models/grain_yolov5_best.pt', output_path=None):
    model = _get_model(model_path)

    # Save annotated output to the requested path or default uploads path
    if output_path is not None:
        parent = os.path.dirname(output_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        annotated_path = output_path
    else:
        annotated_path = os.path.join('static', 'uploads', 'annotated_result.jpg')

    with _INFERENCE_LOCK:
        results = model(image_path)
        results.render()  # Draws boxes onto results.ims[0] in place
        rendered_img = Image.fromarray(results.ims[0])
        rendered_img.save(annotated_path)
        predictions_data = results.pandas().xyxy[0].to_dict(orient="records")

    return predictions_data

# --- Test the script locally ---
if __name__ == "__main__":
    import glob
    
    # Search for any file starting with 'test_grain' in the uploads folder
    possible_images = glob.glob("static/uploads/test_grain.*")
    
    if possible_images:
        test_image = possible_images[0]
        print(f"Found test image: {test_image}")
        
        try:
            results = predict_wheat_quality(test_image)
        except Exception as e:
            print(f"\n❌ MODEL ERROR:\n{e}")
        else:
            if len(results) == 0:
                print("\n⚠️ No wheat grains detected in the image.")
            else:
                print("\n✅ Detections found:")
                for det in results:
                    print(f"- {det['name']} (Confidence: {det['confidence']:.2f})")
    else:
         print("Please place a test image named 'test_grain.jpg' or 'test_grain.png' in static/uploads/")