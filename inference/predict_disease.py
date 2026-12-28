import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import os
import threading

Image.MAX_IMAGE_PIXELS = 25_000_000

# 1. Define the exact same transformations used during training
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 2. List your 15 classes in the exact order they were trained
class_names = [
    'aphid', 'black_rust', 'blast', 'brown_rust', 'common_root_rot', 
    'fusarium_head_blight', 'healthy', 'leaf_blight', 'mildew', 'mite', 
    'septoria', 'smut', 'stem_fly', 'tan_spot', 'yellow_rust'
]

_MODEL_CACHE = {}
_MODEL_LOCK = threading.Lock()

# Multi-crop checkpoint registry (Wheat uses legacy raw state_dict format;
# Cotton and Paddy use dict checkpoints saved by scripts/train_disease_gpu.py).
_CROP_MODEL_PATHS = {
    'Wheat': 'models/disease_resnet50.pth',
    'Cotton': 'models/cotton_disease_resnet50.pth',
    'Paddy': 'models/paddy_disease_resnet50.pth',
}

_eval_transform_gpu = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def is_crop_disease_model_available(crop_type):
    path = _CROP_MODEL_PATHS.get(crop_type)
    return bool(path and os.path.isfile(path))


def _get_checkpoint_model(model_path):
    resolved_path = os.path.abspath(model_path)
    with _MODEL_LOCK:
        entry = _MODEL_CACHE.get(resolved_path)
        if entry is None:
            ckpt = torch.load(resolved_path, map_location=torch.device('cpu'), weights_only=True)
            ckpt_classes = ckpt['class_names']
            model = models.resnet50()
            model.fc = torch.nn.Linear(model.fc.in_features, len(ckpt_classes))
            model.load_state_dict(ckpt['model_state_dict'])
            model.eval()
            entry = (model, ckpt_classes)
            _MODEL_CACHE[resolved_path] = entry
        return entry


def _get_model(model_path):
    resolved_path = os.path.abspath(model_path)
    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(resolved_path)
        if model is None:
            # Initialize a blank ResNet50 architecture
            model = models.resnet50()
            
            # Modify the final layer to match your 15 classes
            num_ftrs = model.fc.in_features
            model.fc = torch.nn.Linear(num_ftrs, len(class_names))
            
            # Load your trained weights into the architecture
            # weights_only=True is a security best practice for loading PyTorch models
            state_dict = torch.load(resolved_path, map_location=torch.device('cpu'), weights_only=True)
            model.load_state_dict(state_dict)
            
            model.eval() # Set to evaluation mode (This will work now!)
            _MODEL_CACHE[resolved_path] = model
        return model


def predict_wheat_disease(image_path, model_path='models/disease_resnet50.pth'):
    model = _get_model(model_path)
    
    # Load and transform the image (closing the handle promptly on Windows)
    with Image.open(image_path) as raw_img:
        image = raw_img.convert('RGB')
    input_tensor = transform(image).unsqueeze(0) # Add batch dimension
    
    # Run the prediction
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, predicted_idx = torch.max(probabilities, 0)
        
    predicted_class = class_names[predicted_idx.item()]
    confidence_score = confidence.item() * 100
    
    return predicted_class, confidence_score


def predict_crop_disease(image_path, crop_type='Wheat'):
    """Predict leaf disease for Wheat, Cotton, or Paddy using its trained ResNet-50 checkpoint."""
    if crop_type not in _CROP_MODEL_PATHS:
        raise ValueError(f"Unsupported crop type: {crop_type}")
    model_path = _CROP_MODEL_PATHS[crop_type]
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Disease model checkpoint missing for {crop_type}: {model_path}")
    if crop_type == 'Wheat':
        return predict_wheat_disease(image_path, model_path=model_path)

    model, ckpt_classes = _get_checkpoint_model(model_path)
    with Image.open(image_path) as raw_img:
        image = raw_img.convert('RGB')
    input_tensor = _eval_transform_gpu(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, predicted_idx = torch.max(probabilities, 0)
    return ckpt_classes[predicted_idx.item()], confidence.item() * 100

# --- Test the script locally ---
# --- Test the script locally ---
if __name__ == "__main__":
    import glob
    
    # Search for any file starting with 'test_disease' in the uploads folder
    possible_images = glob.glob("static/uploads/test_disease.*")
    
    if possible_images:
        # Grab the first matching file it finds (.png, .jpg, .jpeg, etc.)
        test_image = possible_images[0] 
        print(f"Found test image: {test_image}")
        
        disease, conf = predict_wheat_disease(test_image)
        print(f"Prediction: {disease} ({conf:.2f}% confidence)")
    else:
        print("Please place a test image named 'test_disease.jpg' or 'test_disease.png' in static/uploads/")