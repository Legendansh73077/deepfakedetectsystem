import os
import tempfile
import numpy as np
from PIL import Image, ImageChops, ImageEnhance
from PIL.ExifTags import TAGS

# Try to import torch safely
try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# -----------------
# 1. Error Level Analysis (ELA)
# -----------------
def compute_ela(image, quality=93, scale=20):
    """
    Computes Error Level Analysis (ELA) of a PIL Image.
    Returns: ELA PIL Image and statistical metrics (mean error, max error).
    """
    # Create temp files for re-compression
    temp_dir = tempfile.gettempdir()
    temp_file = os.path.join(temp_dir, "temp_ela_comp.jpg")
    
    # Check if image has an alpha channel (PNG/WEBP). If so, convert to RGB.
    if image.mode != 'RGB':
        image = image.convert('RGB')
        
    # Save image with specific JPEG quality
    image.save(temp_file, 'JPEG', quality=quality)
    compressed_image = Image.open(temp_file)
    
    # Calculate pixel-by-pixel absolute difference
    ela_image = ImageChops.difference(image, compressed_image)
    
    # Calculate statistics from the raw difference before scaling
    ela_arr = np.array(ela_image)
    mean_diff = float(np.mean(ela_arr))
    std_diff = float(np.std(ela_arr))
    max_diff = int(np.max(ela_arr))
    
    # Scale differences to make them visible
    enhanced_ela = ImageEnhance.Brightness(ela_image).enhance(scale)
    
    # Clean up temp file
    try:
        os.remove(temp_file)
    except Exception:
        pass
        
    return enhanced_ela, {
        "mean_difference": mean_diff,
        "std_difference": std_diff,
        "max_difference": max_diff
    }

# -----------------
# 2. High-Frequency Noise Inconsistency Mapping
# -----------------
def compute_noise_map(image):
    """
    Extracts high-frequency noise using a simple Laplacian/high-pass equivalent.
    """
    if image.mode != 'L':
        img_gray = image.convert('L')
    else:
        img_gray = image
        
    # Standard 3x3 Laplacian high-pass filter kernel
    # [ 0,  1,  0]
    # [ 1, -4,  1]
    # [ 0,  1,  0]
    img_arr = np.array(img_gray, dtype=np.float32)
    h, w = img_arr.shape
    
    # Compute high frequency residuals
    residuals = np.zeros_like(img_arr)
    # Apply fast approximation
    residuals[1:-1, 1:-1] = np.abs(
        img_arr[1:-1, 1:-1] * -4.0 + 
        img_arr[:-2, 1:-1] + img_arr[2:, 1:-1] + 
        img_arr[1:-1, :-2] + img_arr[1:-1, 2:]
    )
    
    # Normalize to 0-255 range and enhance contrast
    residuals = np.clip(residuals * 4, 0, 255).astype(np.uint8)
    return Image.fromarray(residuals)

# -----------------
# 3. EXIF Metadata Parsing
# -----------------
def extract_image_metadata(image):
    """
    Extracts EXIF metadata from PIL Image. Checks for editing tools.
    """
    metadata = {}
    software_detected = None
    
    # Extract raw EXIF if present
    info = image._getexif() if hasattr(image, '_getexif') else None
    
    if info:
        for tag, value in info.items():
            decoded = TAGS.get(tag, tag)
            if decoded == "Software":
                software_detected = str(value)
            metadata[decoded] = str(value)
            
    # Check common software indicators in metadata
    editing_keywords = ["photoshop", "gimp", "canva", "adobe", "lightroom", "affinity", "pixelmator"]
    is_edited = False
    
    if software_detected:
        is_edited = any(kw in software_detected.lower() for kw in editing_keywords)
    
    return {
        "raw_metadata": metadata,
        "software": software_detected or "No software signature found",
        "has_editing_signature": is_edited,
        "camera_make": metadata.get("Make", "Unknown"),
        "camera_model": metadata.get("Model", "Unknown"),
        "date_taken": metadata.get("DateTimeOriginal", metadata.get("DateTime", "Unknown"))
    }

# -----------------
# 4. Deepfake Face Classifier (PyTorch Inference)
# -----------------
if HAS_TORCH:
    class SimpleDeepfakeCNN(nn.Module):
        def __init__(self):
            super(SimpleDeepfakeCNN, self).__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4))
            )
            self.classifier = nn.Sequential(
                nn.Linear(1024, 128),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(128, 2)
            )
            
        def forward(self, x):
            x = self.features(x)
            x = x.view(x.size(0), -1)
            x = self.classifier(x)
            return x
else:
    class SimpleDeepfakeCNN:
        pass

def predict_image_forgery(image_pil):
    """
    Predicts if the image is a Deepfake or Manipulated.
    Integrates EXIF software checks, ELA statistics, and CNN classifier.
    """
    labels = ["Likely Original", "Likely Deepfake / Manipulated"]
    
    # 1. Gather Metadata & ELA Features
    metadata_res = extract_image_metadata(image_pil)
    ela_enhanced, ela_stats = compute_ela(image_pil)
    
    # 2. PyTorch Model path
    model_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(os.path.dirname(model_dir), "models", "image_model.pth")
    
    model_loaded = False
    prediction_idx = 0
    confidence = 0.5
    
    if HAS_TORCH and os.path.exists(model_path):
        try:
            # Instantiate and load weights
            model = SimpleDeepfakeCNN()
            model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
            model.eval()
            
            # Prepare image (resize to 64x64, normalize to tensor)
            img_resized = image_pil.convert('RGB').resize((64, 64))
            img_arr = np.array(img_resized, dtype=np.float32) / 255.0
            # transpose: HWC to CHW
            img_arr = img_arr.transpose(2, 0, 1)
            # Add batch dimension: 1x3x64x64
            img_tensor = torch.from_numpy(img_arr).unsqueeze(0)
            
            with torch.no_grad():
                logits = model(img_tensor)
                probs = torch.softmax(logits, dim=1)[0]
                prediction_idx = int(torch.argmax(probs))
                confidence = float(probs[prediction_idx])
                model_loaded = True
        except Exception as e:
            print(f"Error executing image CNN: {e}")
            
    # 3. Decision Fusion Engine (Fallback Heuristics if CNN fails or weights missing)
    if not model_loaded:
        # Heuristics based on Metadata + ELA anomalies
        # Natural images have moderate ELA mean differences. Edited or GAN-synthesized photos 
        # have significant local variations and high ELA differences.
        score = 0.4 # default neutral baseline
        
        # Software indicators
        if metadata_res["has_editing_signature"]:
            score += 0.35
            
        # ELA statistics check: high standard deviation or high mean diff indicates pixel anomalies
        if ela_stats["mean_difference"] > 8.0:
            score += 0.25
        if ela_stats["std_difference"] > 12.0:
            score += 0.20
            
        score = min(max(score, 0.0), 1.0)
        
        if score > 0.6:
            prediction_idx = 1
            confidence = score
        else:
            prediction_idx = 0
            confidence = 1.0 - score
            
    prediction = labels[prediction_idx]
    
    # 4. Generate explanation reasons
    reasons = []
    if metadata_res["has_editing_signature"]:
        reasons.append(f"Image contains metadata identifying editing software: '{metadata_res['software']}'.")
    if ela_stats["mean_difference"] > 7.0:
        reasons.append(f"High compression error level variation detected (Mean: {ela_stats['mean_difference']:.2f}). Indicates copy-move splicing or double compression.")
    if ela_stats["std_difference"] > 10.0:
        reasons.append(f"Large variance in compression error (StdDev: {ela_stats['std_difference']:.2f}), suggesting high-frequency boundary edits typical of face-swaps.")
    if not metadata_res["raw_metadata"]:
        reasons.append("No camera EXIF metadata found (common for screenshots, web-saved graphics, or stripped deepfake outputs).")
        
    if not reasons:
        if prediction_idx == 0:
            reasons.append("Uniform ELA patterns across boundaries. No double compression signatures found.")
        else:
            reasons.append("Visual patterns show minor compression inconsistencies suggesting local alterations.")
            
    return {
        "prediction": prediction,
        "confidence": confidence,
        "reasons": reasons,
        "metadata": metadata_res,
        "ela_stats": ela_stats
    }
