import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2

# =========================
# DEVICE
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# CLASSES (doivent matcher ImageFolder)
# IMPORTANT : ordre alphabétique auto par ImageFolder
# =========================
CLASSES = ["Alluvial_Soil", "Arid_Soil", "Black_Soil",
           "Laterite_Soil", "Mountain_Soil", "Red_Soil", "Yellow_Soil"]


# =========================
# LOAD MODEL 
# =========================
def load_model(model_path="efficientnet_soil_1.pth"):
    model = models.efficientnet_b0(weights=None)

    # même tête de classification que dans train.py
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))

    # charger les poids entraînés
    state_dict = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()
    return model

# =========================
# PREPROCESS 
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])

# =========================
# PREDICTION IMAGE
# =========================
def predict_image(model, image: Image.Image):
    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)

    soil_class = CLASSES[pred.item()]
    confidence = conf.item()

    return soil_class, confidence, img_tensor


# =========================
# GRAD-CAM STABLE
# =========================
def generate_gradcam(model, img_tensor, class_idx):
    features = []
    gradients = []

    def forward_hook(module, input, output):
        features.append(output)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    target_layer = model.features[-1]

    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_backward_hook(backward_hook)

    output = model(img_tensor)
    loss = output[0, class_idx]

    model.zero_grad()
    loss.backward()

    fmap = features[0].squeeze().cpu().data.numpy()
    grad = gradients[0].squeeze().cpu().data.numpy()

    weights = np.mean(grad, axis=(1, 2))
    cam = np.zeros(fmap.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * fmap[i]

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (224, 224))

    cam -= cam.min()
    cam /= (cam.max() + 1e-8)

    fh.remove()
    bh.remove()

    return cam