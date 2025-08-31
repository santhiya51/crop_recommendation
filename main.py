from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import json
from PIL import Image
import io
import os

app = Flask(__name__)

# Load the trained model
MODEL_PATH = "trained_plant_disease_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

# Load disease details JSON
json_path = os.path.join(os.path.dirname(__file__), "disease_data.json")
if not os.path.exists(json_path):
    raise FileNotFoundError(f"Error: {json_path} not found!")

with open(json_path, "r") as file:
    disease_info = json.load(file)

# Class names (Ensure these match your model's trained labels)
class_names = list(disease_info.keys())

print(f"Total Classes in JSON: {len(class_names)}")
print("Class Names in JSON:", class_names)

def model_prediction(image):
    """Preprocess and predict the plant disease from an image."""
    # Resize image to match model input size
    image = image.resize((128, 128))
    
    # Convert image to array (no normalization, to match Streamlit version)
    input_arr = tf.keras.preprocessing.image.img_to_array(image)
    input_arr = np.expand_dims(input_arr, axis=0)  # Shape: (1, 128, 128, 3)

    # Optional debugging info
    print("Input shape:", input_arr.shape)
    print("Min/Max pixel values:", input_arr.min(), input_arr.max())

    predictions = model.predict(input_arr)
    print("Prediction probabilities:", predictions)

    return np.argmax(predictions)

@app.route("/")
def index():
    """Render the homepage."""
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    """Handle image upload, make predictions, and return disease details with natural pesticides."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    try:
        file.stream.seek(0)  # Reset stream just in case
        image = Image.open(io.BytesIO(file.read())).convert("RGB")  # Ensure RGB format

        result_index = model_prediction(image)  # Predict class index
        print(f"Predicted Index: {result_index}")

        if result_index >= len(class_names):
            return jsonify({
                "error": f"Prediction index {result_index} is out of range! Expected max index: {len(class_names) - 1}"
            }), 500

        predicted_disease = class_names[result_index]
        disease_details = disease_info.get(predicted_disease, {})

        response = {
            "disease": predicted_disease,
            "symptoms": disease_details.get("symptoms", "No details available."),
            "causes": disease_details.get("causes", "No details available."),
            "natural_pesticides": disease_details.get("natural_pesticides", [])
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5001)
