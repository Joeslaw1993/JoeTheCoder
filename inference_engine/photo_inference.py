import os
from flask import Flask, request, jsonify
import tensorflow as tf

app = Flask(__name__)

MODEL_PATH = os.getenv("MODEL_PATH", "stop_sign_classifier.keras")
model = None

# Attempt to load trained binary Keras model on startup
if os.path.exists(MODEL_PATH):
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"[+] Loaded binary Keras model from: {MODEL_PATH}")
    except Exception as err:
        print(f"[-] Error loading model file {MODEL_PATH}: {err}")
else:
    print(f"[*] Warning: {MODEL_PATH} not found on disk. Falling back to stub mode.")


def predict_stop_sign(image_path: str, threshold: float = 0.5):
    """
    Runs native TensorFlow I/O decoding, resizes image to 224x224, 
    and applies binary sigmoid classification.
    """

    # 1. Read raw image from shared NFS volume mount path
    img_raw = tf.io.read_file(image_path)
    
    # 2. Decode image into 3-channel RGB tensor
    img_tensor = tf.io.decode_image(img_raw, channels=3, expand_animations=False)
    
    # 3. Resize to match model expected 224x224 input shape
    img_resized = tf.image.resize(img_tensor, [224, 224])
    
    # 4. Add batch dimension: (224, 224, 3) -> (1, 224, 224, 3)
    img_batch = tf.expand_dims(img_resized, axis=0)
    
    # 5. Execute inference
    prediction = float(model.predict(img_batch, verbose=0)[0][0])
    
    # 6. Map binary sigmoid output score
    if prediction >= threshold:
        confidence = prediction * 100
        label = "Stop Sign"
    else:
        confidence = (1 - prediction) * 100
        label = "No Stop Sign"

    # Log to container stdout (visible via `kubectl logs`)
    print(f"[INFERENCE] File: {image_path}")
    print(f"[INFERENCE] Label: {label} ({confidence:.2f}% confidence)")
    print(f"[INFERENCE] Raw Sigmoid Output: {prediction:.4f}\n")

    return {
        "label": label,
        "confidence": round(confidence, 2),
        "raw_output": round(prediction, 4)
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
        result = predict_stop_sign(image_path)
        return jsonify({
            "status": "success",
            "prediction": result["label"],
            "confidence": result["confidence"],
            "raw_output": result["raw_output"]
        }), 200

    except Exception as e:
        print(f"[-] Inference Error: {str(e)}")
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)