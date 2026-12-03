import os
import io
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
from ultralytics import YOLO

app = Flask(__name__)
CORS(app)

# One entry per trained model.
#  conf   = minimum score this model needs before we trust it
#  weight = bonus/penalty used only when comparing models with each other
MODELS = [
    {"path": "best.pt", "conf": 0.35, "weight": 1.8, "category": "road_damage"},
    {"path": "garbage.pt", "conf": 0.55, "weight": 1.0, "category": "garbage"},
    {"path": "streetlight.pt", "conf": 0.75, "weight": 1.0, "category": "streetlight"},
    {"path": "water.pt", "conf": 0.40, "weight": 1.0, "category": "water_leakage"},
]
for m in MODELS:
    m["model"] = YOLO(m["path"])

LABELS = {
    "road_damage": "Road Damage / Pothole",
    "garbage": "Garbage Overflow",
    "streetlight": "Streetlight",
    "water_leakage": "Water Leakage",
    "other": "Other Issue",
}

DEBUG_CONF = 0.10  # every model is run this low so we can SEE its real score


@app.route("/")
def home():
    return jsonify({"status": "CiviAI YOLO server running", "models": len(MODELS)})


@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")

    # 1) top score of every model (even weak ones), for debugging
    scores = {}
    for m in MODELS:
        results = m["model"](image, conf=DEBUG_CONF, verbose=False)
        top = max((float(b.conf[0]) for b in results[0].boxes), default=0.0)
        scores[m["category"]] = round(top, 2)
    print("SCORES:", scores, flush=True)

    # 2) keep only models above their own threshold, then compare using weight
    best_category, best_rank, best_conf = None, 0.0, 0.0
    for m in MODELS:
        c = scores[m["category"]]
        if c < m["conf"]:
            continue
        rank = c * m["weight"]
        if rank > best_rank:
            best_rank, best_conf, best_category = rank, c, m["category"]

    if best_category is None:
        return jsonify({
            "category": "other",
            "label": LABELS["other"],
            "confidence": 0.0,
            "scores": scores,
            "message": "No known issue detected. Please select the category manually.",
        })

    return jsonify({
        "category": best_category,
        "label": LABELS[best_category],
        "confidence": round(best_conf, 2),
        "scores": scores,
        "message": "Issue detected",
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)