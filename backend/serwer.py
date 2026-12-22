import torch, os, tempfile
from PIL import Image
from flask import Flask, current_app, jsonify, request
from preprocces import Standarize
from check_prediction import ModelPredictionChecker
from ResNet_classificator import build_resnet_model

def init_checker(model_path):
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    standarize = Standarize(torch.zeros(3), torch.ones(3))
    model = build_resnet_model(standarize)
    weights = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(weights)
    model.to(device)
    model.eval()
    return ModelPredictionChecker(model)

def create_app():
    app = Flask(__name__)

    app.extensions["resnet"] = init_checker("models/resnet.pt")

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
            result = checker(tmp_path)
        finally:
            os.remove(tmp_path)

        return jsonify({"predicted_class": result[0], "predicted_confidence": result[1]})
    return app

if __name__ == "__main__":
    app = create_app()
    app.run(debug=True, use_reloader=False)
