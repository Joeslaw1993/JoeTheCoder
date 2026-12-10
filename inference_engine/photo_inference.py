import os
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify

app = Flask(__name__)

# Loading the pretrained multi-class keras model using some environment variable for the model path.
MODEL_PATH = os.getenv("MODEL_PATH", "../traffic_sign_model.keras")
model = None

# Attempt to load trained multi-class Keras model on startup
if os.path.exists(MODEL_PATH):
    try:
        # setting up MobileNetV2 preprocessing for the model 
        custom_objects = {
            "preprocess_input": tf.keras.applications.mobilenet_v2.preprocess_input
        }
        model = tf.keras.models.load_model(MODEL_PATH, custom_objects=custom_objects)
        print(f"[+] Loaded multi-class Keras model from: {MODEL_PATH}")
    except Exception as err:
        print(f"[-] Error loading model file {MODEL_PATH}: {err}")
else:
    print(f"[*] Warning: {MODEL_PATH} not found on disk. Falling back to stub mode.")

# the seven traffic sign classes that the model can predict
CLASS_NAMES = [
    "no_parking",
    "no_u_turn",
    "pedestrian_crossing",
    "speed_limit_30",
    "speed_limit_50",
    "speed_limit_80",
    "stop"
]

# Attempt to load trained multi-class Keras model on startup
if os.path.exists(MODEL_PATH):
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"[+] Loaded multi-class Keras model from: {MODEL_PATH}")
    except Exception as err:
        print(f"[-] Error loading model file {MODEL_PATH}: {err}")
else:
    print(f"[*] Warning: {MODEL_PATH} not found on disk. Falling back to stub mode.")


def predict_traffic_sign(image_path: str):
    """
    Reads image from shared volume, resizes to 224x224, 
    and applies multi-class softmax classification across 7 traffic sign categories.
    """
    if model is None:
        raise RuntimeError("Model is not loaded.")

    # Reading in the raw image from shared NFS pvc.
    img_raw = tf.io.read_file(image_path)
    
    # Decode image into 3-channel RGB tensor.
    img_tensor = tf.io.decode_image(img_raw, channels=3, expand_animations=False)
    
    # Resizing the image so the model can accept it (224x224)
    img_resized = tf.image.resize(img_tensor, [224, 224])
    
    # Add batch dimension: (224, 224, 3) -> (1, 224, 224, 3)
    img_batch = tf.expand_dims(img_resized, axis=0)
    
    # Inference the photo
    predictions = model.predict(img_batch, verbose=0)[0]
    
    # 6. Extract top classes. This will be future work for the frontend to display top 2 predictions and their probabilities.
    top_indices = np.argsort(predictions)[::-1]
    top_index = int(top_indices[0])
    label = CLASS_NAMES[top_index]
    confidence = float(predictions[top_index]) * 100

    # Build breakdown dictionary for all classes
    class_probabilities = {
        name: round(float(prob) * 100, 2)
        for name, prob in zip(CLASS_NAMES, predictions)
    }

    # Logging for container stdout (will be visible via `kubectl logs`)
    print(f"[INFERENCE] File: {image_path}")
    print(f"[INFERENCE] Top Prediction: {label} ({confidence:.2f}% confidence)")
    print(f"[INFERENCE] Probabilities: {class_probabilities}\n")

    return {
        "label": label,
        "confidence": round(confidence, 2),
        "top_2": [
            {"class": CLASS_NAMES[idx], "confidence": round(float(predictions[idx]) * 100, 2)}
            for idx in top_indices[:2]
        ],
        "all_probabilities": class_probabilities
    }


@app.route('/predict', methods=['POST'])
def predict_endpoint():
    data = request.get_json()
    if not data or 'filepath' not in data:
        return jsonify({"error": "Missing 'filepath' in request payload"}), 400

    image_path = data['filepath']
    if not os.path.exists(image_path):
        return jsonify({"error": f"Image file not found: {image_path}"}), 404

    try:
        result = predict_traffic_sign(image_path)
        # extra information to return for frontend to display. This is future work.
        return jsonify({
            "status": "success",
            "prediction": result["label"],
            "confidence": result["confidence"],
            "top_2": result["top_2"],
            "probabilities": result["all_probabilities"]
        }), 200

    except Exception as e:
        print(f"[-] Inference Error: {str(e)}")
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)