import io
import json
from typing import Dict, List

import torch
import torch.nn as nn
from flask import Flask, jsonify, request
from PIL import Image
from torchvision import models, transforms

app = Flask(__name__)
DEVICE = "cpu"

GATEKEEPER_MODEL_PATH = "models/gatekeeper_model.pt"
BREED_MODEL_PATH = "models/best_breed_classifier_b3.pt"
CLASSES_PATH = "models/breed_class_names.json"
gatekeeper_class_names = ["Buffalo", "Cattle", "other"]

# Detection thresholds tuned for safer rejection on weak evidence.
GK_ACCEPT_THRESHOLD = 0.60
BREED_MIN_CONFIDENCE = 0.35
TRANSFORMER_WEIGHT = 0.40
ARR_WEIGHT = 0.60

with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    breed_class_names = json.load(f)

gatekeeper_model = models.efficientnet_b0()
num_features_b0 = gatekeeper_model.classifier[1].in_features
gatekeeper_model.classifier[1] = nn.Linear(num_features_b0, len(gatekeeper_class_names))
gatekeeper_model.load_state_dict(torch.load(GATEKEEPER_MODEL_PATH, map_location=DEVICE))
gatekeeper_model.eval()

breed_model = models.efficientnet_b3()
num_features_b3 = breed_model.classifier[1].in_features
breed_model.classifier[1] = nn.Linear(num_features_b3, len(breed_class_names))
breed_model.load_state_dict(torch.load(BREED_MODEL_PATH, map_location=DEVICE))
breed_model.eval()

print("Models loaded successfully.")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

gatekeeper_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

breed_transforms = transforms.Compose([
    transforms.Resize(320),
    transforms.CenterCrop(300),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

def transform_image(image_bytes: bytes, transform_pipeline):
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    return transform_pipeline(image).unsqueeze(0)


def softmax_with_temperature(logits: torch.Tensor, temperature: float = 1.35) -> torch.Tensor:
    return torch.nn.functional.softmax(logits / temperature, dim=1)


def arr_reweight(probabilities: torch.Tensor, alpha: float = 0.15) -> torch.Tensor:
    adjusted = probabilities * (1.0 + alpha * (probabilities - probabilities.mean(dim=1, keepdim=True)))
    return adjusted / adjusted.sum(dim=1, keepdim=True)


def build_topk_payload(probabilities: torch.Tensor, k: int = 3) -> List[Dict[str, object]]:
    topk_probs, topk_indices = torch.topk(probabilities, k=min(k, probabilities.shape[1]), dim=1)
    payload = []
    for i in range(topk_probs.shape[1]):
        confidence = topk_probs[0][i].item()
        breed_index = topk_indices[0][i].item()
        payload.append(
            {
                "breed": breed_class_names[breed_index],
                "confidence": f"{confidence * 100:.2f}%",
                "score": round(confidence, 6),
            }
        )
    return payload


def branch_accuracy_proxy(probabilities: torch.Tensor) -> float:
    """
    Accuracy proxy for single-image inference.
    Uses top-1 confidence as reliability estimate in [0, 1].
    """
    return float(torch.max(probabilities, dim=1).values[0].item())


def build_fusion_debug(
    base_probs: torch.Tensor,
    arr_probs: torch.Tensor,
    transformer_probs: torch.Tensor,
    fusion_probs: torch.Tensor,
) -> Dict[str, object]:
    return {
        "weights": {"arr": ARR_WEIGHT, "transformer": TRANSFORMER_WEIGHT},
        "top3_base": build_topk_payload(base_probs, k=3),
        "top3_arr": build_topk_payload(arr_probs, k=3),
        "top3_transformer": build_topk_payload(transformer_probs, k=3),
        "top3_fusion": build_topk_payload(fusion_probs, k=3),
        "accuracy_proxy": {
            "base": round(branch_accuracy_proxy(base_probs), 6),
            "arr": round(branch_accuracy_proxy(arr_probs), 6),
            "transformer": round(branch_accuracy_proxy(transformer_probs), 6),
            "fusion": round(branch_accuracy_proxy(fusion_probs), 6),
        },
    }


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    try:
        image_bytes = file.read()

        gatekeeper_tensor = transform_image(image_bytes, gatekeeper_transforms)
        with torch.no_grad():
            gatekeeper_logits = gatekeeper_model(gatekeeper_tensor)
            gatekeeper_probs = torch.nn.functional.softmax(gatekeeper_logits, dim=1)
            gatekeeper_confidence, gatekeeper_index = torch.max(gatekeeper_probs, 1)
            gatekeeper_prediction = gatekeeper_class_names[gatekeeper_index[0]]
            gk_conf = gatekeeper_confidence.item()

        if gatekeeper_prediction == "other" or gk_conf < GK_ACCEPT_THRESHOLD:
            return jsonify({
                "prediction_type": "Invalid Image",
                "message": "Unable to confidently detect cattle or buffalo in the image.",
                "gatekeeper": {
                    "label": gatekeeper_prediction,
                    "confidence": f"{gk_conf * 100:.2f}%",
                },
            })

        breed_tensor = transform_image(image_bytes, breed_transforms)
        with torch.no_grad():
            breed_logits = breed_model(breed_tensor)
            base_probs = torch.nn.functional.softmax(breed_logits, dim=1)

            transformer_probs = softmax_with_temperature(breed_logits)
            arr_probs = arr_reweight(base_probs)
            fusion_probs = (ARR_WEIGHT * arr_probs) + (TRANSFORMER_WEIGHT * transformer_probs)
            fusion_probs = fusion_probs / fusion_probs.sum(dim=1, keepdim=True)

            top_predictions = build_topk_payload(fusion_probs, k=3)
            top_score = top_predictions[0]["score"]
            fusion_debug = build_fusion_debug(base_probs, arr_probs, transformer_probs, fusion_probs)

            if top_score < BREED_MIN_CONFIDENCE:
                return jsonify(
                    {
                        "prediction_type": "Low Confidence",
                        "animal_type": gatekeeper_prediction,
                        "message": "Detection passed but breed confidence is too low. Try a clearer image.",
                        "gatekeeper_confidence": f"{gk_conf * 100:.2f}%",
                        "predictions": top_predictions,
                        "fusion_debug": fusion_debug,
                    }
                )

        return jsonify({
            "prediction_type": "Breed",
            "animal_type": gatekeeper_prediction,
            "gatekeeper_confidence": f"{gk_conf * 100:.2f}%",
            "predictions": top_predictions,
            "fusion_debug": fusion_debug,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)