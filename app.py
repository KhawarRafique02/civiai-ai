import os
import io
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
from ultralytics import YOLO

app = Flask(__name__)
CORS(app)

model = YOLO("best.pt")
CONF_THRESHOLD = 0.25

CLASS_TO_CATEGORY = {"pothole": "road_damage"}
LABELS = {"road_damage": "Road Damage / Pothole", "other": "Other Issue"}

@app.route("/")
def home():
    return jsonify({"status": "CiviAI YOLO server running"})

@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
    results = model(image, conf=CONF_THRESHOLD)

    best_name, best_conf = None, 0.0
    for box in results[0].boxes:
        conf = float(box.conf[0])
        if conf > best_conf:
            best_conf = conf
            best_name = model.names[int(box.cls[0])]

    if best_name is None:
        return jsonify({"category": "other", "label": LABELS["other"], "confidence": 0.0,
                        "message": "No known issue detected. Please select the category manually."})

    category = CLASS_TO_CATEGORY.get(best_name, "other")
    return jsonify({"category": category, "label": LABELS.get(category, "Other Issue"),
                    "confidence": round(best_conf, 2), "message": "Issue detected"})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)