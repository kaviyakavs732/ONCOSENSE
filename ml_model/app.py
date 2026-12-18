from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import numpy as np
import cv2
import os
import joblib
import tflite_runtime.interpreter as tflite
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet

app = Flask(__name__, static_folder="static", static_url_path="/static")
<<<<<<< HEAD

=======
>>>>>>> 5a7d9bc (switch to TFLite for Render Free)
CORS(app, resources={r"/*": {"origins": "*"}})

@app.before_request
def handle_preflight():
    if request.method == "OPTIONS":
        response = jsonify({"ok": True})
        response.headers.add('Access-Control-Allow-Origin', '*')
        response.headers.add('Access-Control-Allow-Headers', '*')
        response.headers.add('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        return response

@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', '*')
    response.headers.add('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
    return response

@app.route("/")
def home():
    return jsonify({"status": "OncoSense ML API is Live!"})

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "models": "loaded"})

<<<<<<< HEAD
print("Loading models...")
cnn_model = load_model("breast_cancer_cnn_final.h5")
rf_model  = joblib.load("rf_model.pkl")
print("Models loaded!")

IMG_SIZE = 224

last_conv_layer_name = None
for layer in reversed(cnn_model.layers):
    if "conv" in layer.name or "expand" in layer.name:
        try:
            if len(layer.output.shape) == 4:
                last_conv_layer_name = layer.name
                break
        except:
            continue

print("Grad-CAM layer:", last_conv_layer_name)

feature_extractor = Model(
    inputs=cnn_model.input,
    outputs=cnn_model.layers[-3].output
)

def generate_gradcam(img_array):
    grad_model = tf.keras.models.Model(
        [cnn_model.inputs],
        [cnn_model.get_layer(last_conv_layer_name).output,
         cnn_model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()
    return heatmap

def overlay_heatmap(heatmap, img):
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    return cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

=======
print("Loading TFLite model...")
interpreter = tflite.Interpreter(model_path="breast_cancer_cnn.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
print("TFLite loaded!")

try:
    rf_model = joblib.load("rf_model.pkl")
    print("RF loaded!")
except:
    rf_model = None
    print("RF not loaded, using CNN only")

IMG_SIZE = 224

>>>>>>> 5a7d9bc (switch to TFLite for Render Free)
def predict_stage(prob, is_malignant):
    if not is_malignant:
        return "N/A (Benign)"
    if prob < 0.6: return "Stage 1 (Early)"
    elif prob < 0.7: return "Stage 2 (Moderate)"
    elif prob < 0.85: return "Stage 3 (Advanced)"
    else: return "Stage 4 (Critical)"

def birads_score(prob):
    if prob < 0.2: return "BI-RADS 1"
    elif prob < 0.4: return "BI-RADS 2"
    elif prob < 0.6: return "BI-RADS 3"
    elif prob < 0.8: return "BI-RADS 4"
    else: return "BI-RADS 5"

def generate_pdf(data, image_path, gradcam_path):
    pdf_path = "static/report.pdf"
<<<<<<< HEAD
    doc      = SimpleDocTemplate(pdf_path)
    styles   = getSampleStyleSheet()
    content  = []
=======
    doc = SimpleDocTemplate(pdf_path)
    styles = getSampleStyleSheet()
    content = []
>>>>>>> 5a7d9bc (switch to TFLite for Render Free)
    content.append(Paragraph("OncoSense - Breast Cancer Detection Report", styles["Title"]))
    content.append(Spacer(1, 20))
    content.append(Paragraph("Prediction: " + data["prediction"], styles["Normal"]))
    content.append(Paragraph("Stage: " + data["stage"], styles["Normal"]))
    content.append(Paragraph("BI-RADS: " + data["birads"], styles["Normal"]))
    content.append(Spacer(1, 20))
    if os.path.exists(image_path):
        content.append(Paragraph("Original Image", styles["Heading2"]))
        content.append(RLImage(image_path, width=200, height=200))
    if os.path.exists(gradcam_path):
        content.append(Paragraph("Grad-CAM Heatmap", styles["Heading2"]))
        content.append(RLImage(gradcam_path, width=200, height=200))
    content.append(Spacer(1, 20))
<<<<<<< HEAD
    content.append(Paragraph(
        "DISCLAIMER: This report is AI-assisted and for educational purposes only. "
        "Results must be confirmed by a certified radiologist.",
        styles["Normal"]
    ))
    doc.build(content)
    return pdf_path

@app.route("/api/predict", methods=["POST", "OPTIONS"])
=======
    content.append(Paragraph("DISCLAIMER: This report is AI-assisted and for educational purposes only. Results must be confirmed by a certified radiologist.", styles["Normal"]))
    doc.build(content)
    return pdf_path

@app.route("/api/predict", methods=["POST"])
>>>>>>> 5a7d9bc (switch to TFLite for Render Free)
def predict():
    try:
        if "file" not in request.files:
<<<<<<< HEAD
            return jsonify({"error": "No file uploaded. Send field name 'file'."}), 400
=======
            return jsonify({"error": "No file uploaded."}), 400
>>>>>>> 5a7d9bc (switch to TFLite for Render Free)
        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "Empty filename."}), 400
        os.makedirs("static", exist_ok=True)
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
<<<<<<< HEAD
            return jsonify({"error": "Could not decode image. Upload a valid JPG or PNG."}), 400
        original_path = "static/original.jpg"
        cv2.imwrite(original_path, img)
        img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img_norm    = img_resized / 255.0
        img_input   = np.expand_dims(img_norm, axis=0)
        cnn_prob = float(cnn_model.predict(img_input, verbose=0)[0][0])
        features = feature_extractor.predict(img_input, verbose=0).flatten()
        rf_prob  = float(rf_model.predict_proba(features.reshape(1, -1))[0][1])
        final_prob = (cnn_prob + rf_prob) / 2
        result     = "Malignant" if final_prob > 0.5 else "Benign"
        is_malignant = result == "Malignant"
        stage      = predict_stage(final_prob, is_malignant)
        birads     = birads_score(final_prob)
        print(f"[Predict] CNN={cnn_prob:.4f} RF={rf_prob:.4f} Final={final_prob:.4f} -> {result}")
        gradcam_path = "static/gradcam.jpg"
        if last_conv_layer_name:
            heatmap    = generate_gradcam(img_input)
            gradcam_img = overlay_heatmap(heatmap, img)
            cv2.imwrite(gradcam_path, gradcam_img)
        else:
            cv2.imwrite(gradcam_path, img)
        generate_pdf(
            {"prediction": result, "stage": stage, "birads": birads, "confidence": final_prob * 100},
            original_path,
            gradcam_path
        )
=======
            return jsonify({"error": "Could not decode image."}), 400
        original_path = "static/original.jpg"
        cv2.imwrite(original_path, img)
        img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img_norm = img_resized / 255.0
        img_input = np.expand_dims(img_norm, axis=0).astype(np.float32)
        interpreter.set_tensor(input_details[0]['index'], img_input)
        interpreter.invoke()
        cnn_prob = float(interpreter.get_tensor(output_details[0]['index'])[0][0])
        final_prob = cnn_prob
        result = "Malignant" if final_prob > 0.5 else "Benign"
        is_malignant = result == "Malignant"
        stage = predict_stage(final_prob, is_malignant)
        birads = birads_score(final_prob)
        print(f"[Predict] CNN={cnn_prob:.4f} Final={final_prob:.4f} -> {result}")
        gradcam_path = "static/gradcam.jpg"
        cv2.imwrite(gradcam_path, img)
        generate_pdf({"prediction": result, "stage": stage, "birads": birads, "confidence": final_prob * 100}, original_path, gradcam_path)
>>>>>>> 5a7d9bc (switch to TFLite for Render Free)
        return jsonify({
            "prediction": result,
            "stage": stage,
            "birads": birads,
            "confidence": round(final_prob * 100, 2),
            "isMalignant": result == "Malignant",
            "gradcam_image": "static/gradcam.jpg",
            "report": "static/report.pdf"
        })
    except Exception as e:
        import traceback
        print("[ERROR]", traceback.format_exc())
        return jsonify({"error": str(e)}), 500

@app.route("/download-report")
def download_report():
    pdf_path = "static/report.pdf"
    if not os.path.exists(pdf_path):
        return jsonify({"error": "No report generated yet."}), 404
    return send_file(pdf_path, as_attachment=True, download_name="oncosense_report.pdf")

if __name__ == "__main__":
<<<<<<< HEAD
    print("OncoSense Flask API -> http://127.0.0.1:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
=======
    app.run(host="0.0.0.0", port=5000)
>>>>>>> 5a7d9bc (switch to TFLite for Render Free)
