import torch, config
from preprocces import Standarize
from check_prediction import ModelPredictionChecker
from ResNet_classificator import build_resnet_model

if torch.cuda.is_available():
    device = 'cuda'
elif torch.backends.mps.is_available():
    device = 'mps'
else:
    device = 'cpu'

# Standarizer for rgb (3 values)
dummy_channels = 3
standarize = Standarize(torch.zeros(dummy_channels), torch.ones(dummy_channels))

# Load the model
model = build_resnet_model(standarize)
weights = torch.load(r"models\model_trained.pt", map_location=device, weights_only=True)
model.load_state_dict(weights)

checker = ModelPredictionChecker(model)

print(checker(config.IMAGES_PATH / "8_pcb.jpg"))