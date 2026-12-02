import os
import io
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
from ultralytics import YOLO

app = Flask(__name__)
CORS(app)

# One entry per trained model: weights file, confidence threshold,
# and the CiviAI category that model detects.
MODELS = [
    {"path": "best.pt", "conf": 0.25, "category": "road_damage"},      # pothole model
    {"path": "garbage.pt", "conf": 0.30, "category": "garbage"},       # garbage model
    {"path": "streetlight.pt", "conf": 0.35, "category": "streetlight"},  # streetlight model
]
for m in MODELS:
    m["model"] = YOLO(m["path"])

LABELS = {
    "road_damage": "Road Damage / Pothole",
    "garbage": "Garbage Overflow",
    "streetlight": "Broken Streetlight",
    "other": "Other Issue",
}


@app.route("/")
def home():
    return jsonify({"status": "CiviAI YOLO server running", "models": len(MODELS)})


@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")

    # Run every model and keep the single most confident detection.
    best_category, best_conf = None, 0.0
    for m in MODELS:
        results = m["model"](image, conf=m["conf"], verbose=False)
        for box in results[0].boxes:
            conf = float(box.conf[0])
            if conf > best_conf:
                best_conf = conf
                best_category = m["category"]

    if best_category is None:
        return jsonify({
            "category": "other",
            "label": LABELS["other"],
            "confidence": 0.0,
            "message": "No known issue detected. Please select the category manually.",
        })

    return jsonify({
        "category": best_category,
        "label": LABELS[best_category],
        "confidence": round(best_conf, 2),
        "message": "Issue detected",
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)