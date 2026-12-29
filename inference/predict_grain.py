import hashlib
import hmac
import os
import threading
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import models, ops, transforms

YOLOV5_HUB_REF = "ultralytics/yolov5:915bbf2"
EXPECTED_WEIGHTS_SHA256 = "9491153e0f894b9f4672b77ce6d524b0d7d2629ca2f60fbc0cc22cf6110d0278"
_HASH_CHUNK_SIZE = 1024 * 1024

_IMPURITY_CLASSES = ("bark", "stone", "straw", "wheat husk")
_WHEATVISION_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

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
            # Load the custom YOLOv5 model from a pinned hub commit without interactive stdin prompt
            try:
                model = torch.hub.load(
                    YOLOV5_HUB_REF,
                    'custom',
                    path=resolved_path,
                    force_reload=False,
                    trust_repo=True,
                )
            except Exception as e:
                raise RuntimeError(f"Error loading YOLOv5 model: {e}") from e
            _MODEL_CACHE[resolved_path] = model
        return model


def _load_wheatvision_model(model_path='models/wheatvision_defect_resnet50.pth'):
    resolved_path = os.path.abspath(model_path)
    if not os.path.isfile(resolved_path):
        return None
    with _MODEL_LOCK:
        entry = _MODEL_CACHE.get(resolved_path)
        if entry is None:
            ckpt = torch.load(resolved_path, map_location=torch.device('cpu'), weights_only=True)
            classes = ckpt['class_names']
            model = models.resnet50()
            model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
            model.load_state_dict(ckpt['model_state_dict'])
            model.eval()
            entry = (model, classes)
            _MODEL_CACHE[resolved_path] = entry
        return entry


def _relabel_with_wheatvision(
    image_path,
    predictions_data,
    wv_path='models/wheatvision_defect_resnet50.pth',
    max_crops=120,
    min_cls_conf=0.75,
):
    """Two-stage refinement: classify YOLOv5 grain box crops with WheatVision ResNet-50.

    Labels low-confidence or tiny crops as 'uncertain' instead of forcing them into
    healthy/bad, and marks boxes beyond max_crops as 'unscored' so callers report
    honest coverage rather than silently dropping detected grains.
    """
    entry = _load_wheatvision_model(wv_path)
    if entry is None or not predictions_data:
        return predictions_data, False
    cls_model, classes = entry

    non_impurity_ranked = sorted(
        (
            i for i, d in enumerate(predictions_data)
            if "impurity" not in str(d.get("name", "")).lower()
        ),
        key=lambda i: float(predictions_data[i].get("confidence", 0.0)),
        reverse=True,
    )
    if not non_impurity_ranked:
        return predictions_data, False

    candidate_indices = non_impurity_ranked[:max_crops]
    unscored_indices = set(non_impurity_ranked[max_crops:])

    with Image.open(image_path) as raw_img:
        im = raw_img.convert("RGB")
    w, h = im.size
    tensors = []
    valid_indices = []
    tiny_indices = set()
    for i in candidate_indices:
        d = predictions_data[i]
        x1, y1, x2, y2 = float(d["xmin"]), float(d["ymin"]), float(d["xmax"]), float(d["ymax"])
        pw, ph = (x2 - x1) * 0.12, (y2 - y1) * 0.12
        box = (max(0, int(x1 - pw)), max(0, int(y1 - ph)), min(w, int(x2 + pw)), min(h, int(y2 + ph)))
        if box[2] - box[0] < 8 or box[3] - box[1] < 8:
            tiny_indices.add(i)
            continue
        tensors.append(_WHEATVISION_TF(im.crop(box)))
        valid_indices.append(i)

    preds = []
    if tensors:
        with _INFERENCE_LOCK, torch.no_grad():
            for start in range(0, len(tensors), 32):
                batch = torch.stack(tensors[start:start + 32])
                logits = cls_model(batch)
                probs = torch.nn.functional.softmax(logits, dim=1)
                confs, idxs = probs.max(dim=1)
                preds.extend(zip(idxs.tolist(), confs.tolist()))

    updated = [dict(d) for d in predictions_data]
    for i in tiny_indices:
        updated[i]["name"] = "uncertain"
        updated[i]["confidence"] = 0.0
    for i in unscored_indices:
        updated[i]["name"] = "unscored"
    for i, (cls_idx, conf_val) in zip(valid_indices, preds):
        wv_label = classes[int(cls_idx)]
        conf_f = float(conf_val)
        if conf_f < float(min_cls_conf):
            updated[i]["name"] = "uncertain"
        else:
            updated[i]["name"] = "healthy seed" if wv_label == "healthy" else "bad seed"
        updated[i]["confidence"] = round(conf_f, 4)

    return updated, True


def predict_wheat_quality(
    image_path,
    model_path='models/grain_yolov5_best.pt',
    output_path=None,
    wheatvision_path='models/wheatvision_defect_resnet50.pth',
):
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
        raw_preds = results.pandas().xyxy[0].to_dict(orient="records")

    predictions_data, used_two_stage = _relabel_with_wheatvision(
        image_path, raw_preds, wv_path=wheatvision_path
    )

    if used_two_stage or len(predictions_data) > 30:
        # Draw clean color-coded boxes matching the final (two-stage or dense) labels
        with Image.open(image_path) as raw_img:
            rendered_img = raw_img.convert("RGB")
        draw = ImageDraw.Draw(rendered_img)
        for det in predictions_data:
            name = str(det.get("name", "")).lower()
            if name == "unscored":
                continue  # Don't draw noisy boxes over hundreds of unscored grains
            if "healthy" in name or "good" in name:
                color = (34, 197, 94)    # green
            elif "bad" in name or "damaged" in name or "broken" in name:
                color = (239, 68, 68)    # red
            elif name == "uncertain":
                color = (100, 116, 139)  # slate gray
            else:
                color = (245, 158, 11)   # amber
            draw.rectangle(
                [float(det["xmin"]), float(det["ymin"]), float(det["xmax"]), float(det["ymax"])],
                outline=color,
                width=2,
            )
    else:
        results.render()  # Draws labeled boxes onto results.ims[0] in place
        rendered_img = Image.fromarray(results.ims[0])
    rendered_img.save(annotated_path)

    return predictions_data


def _letterbox_640(image):
    """Resize RGB PIL image preserving aspect ratio onto a 640x640 gray canvas."""
    target = 640
    w, h = image.size
    scale = min(target / max(1, w), target / max(1, h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = image.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target, target), (114, 114, 114))
    pad_x, pad_y = (target - nw) // 2, (target - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas


def predict_wheat_impurity(
    image_path,
    model_path='models/grain_impurity_yolov8n.torchscript',
    conf_thresh=0.35,
    iou_thresh=0.45,
):
    """Run TorchScript YOLOv8n impurity detection (bark, stone, straw, wheat husk).

    Returns None when the TorchScript artifact is absent so callers degrade cleanly.
    """
    resolved_path = os.path.abspath(model_path)
    if not os.path.isfile(resolved_path):
        return None

    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(resolved_path)
        if model is None:
            model = torch.jit.load(resolved_path, map_location=torch.device('cpu'))
            model.eval()
            _MODEL_CACHE[resolved_path] = model

    with Image.open(image_path) as raw_img:
        canvas = _letterbox_640(raw_img.convert("RGB"))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    with _INFERENCE_LOCK, torch.no_grad():
        raw_out = model(tensor)
    preds = raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out
    # YOLOv8 head outputs (1, 4 + nc, 8400) -> transpose to (8400, 4 + nc)
    preds = preds[0].transpose(0, 1)
    boxes_cxcywh = preds[:, :4]
    cls_scores = preds[:, 4:4 + len(_IMPURITY_CLASSES)]
    scores, cls_ids = cls_scores.max(dim=1)
    keep_mask = scores >= float(conf_thresh)

    counts = {}
    detections = []
    if keep_mask.any():
        cxcywh = boxes_cxcywh[keep_mask]
        sc = scores[keep_mask]
        ci = cls_ids[keep_mask]
        xyxy = torch.empty_like(cxcywh)
        xyxy[:, 0] = cxcywh[:, 0] - cxcywh[:, 2] * 0.5
        xyxy[:, 1] = cxcywh[:, 1] - cxcywh[:, 3] * 0.5
        xyxy[:, 2] = cxcywh[:, 0] + cxcywh[:, 2] * 0.5
        xyxy[:, 3] = cxcywh[:, 1] + cxcywh[:, 3] * 0.5
        keep_idx = ops.nms(xyxy, sc, float(iou_thresh))
        for idx in keep_idx.tolist()[:50]:
            label = _IMPURITY_CLASSES[int(ci[idx].item())]
            conf = round(float(sc[idx].item()) * 100.0, 1)
            counts[label] = counts.get(label, 0) + 1
            detections.append({"label": label, "confidence": conf})

    return {
        "available": True,
        "total": sum(counts.values()),
        "counts": dict(sorted(counts.items())),
        "detections": detections,
    }


def predict_wheat_defect_cls(image_path, model_path='models/wheatvision_defect_resnet50.pth'):
    """Run companion WheatVision ResNet-50 binary screen (healthy vs damaged).

    Returns None when the checkpoint is absent so callers degrade cleanly.
    """
    entry = _load_wheatvision_model(model_path)
    if entry is None:
        return None
    model, classes = entry

    with Image.open(image_path) as raw_img:
        img = raw_img.convert("RGB")
    tensor = _WHEATVISION_TF(img).unsqueeze(0)
    with _INFERENCE_LOCK, torch.no_grad():
        probs = torch.nn.functional.softmax(model(tensor)[0], dim=0)
        conf, pred_idx = torch.max(probs, 0)
    return {
        "available": True,
        "label": classes[int(pred_idx.item())],
        "confidence": round(float(conf.item()) * 100.0, 1),
    }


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