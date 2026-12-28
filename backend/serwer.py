import torch, os, tempfile, config
from PIL import Image
from flask import Flask, current_app, jsonify, request
from preprocces import Standarize
from check_prediction import ModelPredictionChecker
from ResNet_classificator import build_resnet_model
from gradCam import gradcam_overlay

def init_checker(model_path):
    device = config.get_device()

    standarize = Standarize(torch.zeros(3), torch.ones(3))
    model = build_resnet_model(standarize)
    weights = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(weights)
    model.to(device)
    model.eval()
    return ModelPredictionChecker(model)

def create_app():
    app = Flask(__name__)

    app.extensions["resnet"] = init_checker("models/model_trained.pt")

    # Setting header for browser, apparrently it is neccessary
    @app.after_request
    def allow_frontend(response):
        response.headers["Access-Control-Allow-Origin"] = os.environ.get(
            "FRONTEND_ORIGIN", "http://localhost:3000"
        )
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
        response.headers["Vary"] = "Origin"

        return response

    @app.post("/resnet_prediction")
    def predict():
        image_bytes = request.get_data()
        if not image_bytes:
            return jsonify({"error": "Haven't found a file"}), 400

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name

        try:
            checker = current_app.extensions["resnet"]
            predicted_class, predicted_confidence, patch_index = checker(tmp_path)
            gradcam = gradcam_overlay(checker.model, tmp_path, predicted_class)
        finally:
            os.remove(tmp_path)

        return jsonify({
                "predicted_class": config.CLASS_NAMES[predicted_class],
                "predicted_confidence": predicted_confidence,
                "patch_index": patch_index,
                "gradcam": gradcam
              })
    
    return app

if __name__ == "__main__":
    app = create_app()
    app.run(debug=True, use_reloader=False)
