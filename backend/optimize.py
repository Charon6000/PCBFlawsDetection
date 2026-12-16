import torch,optuna, config, torchmetrics
import torch.nn as nn
from ResNet_classificator import ResNet34
from preprocces import train_valid_test_Loaders, split_data
from train import train_with_early_stopping, evaluate


# standarization layer
class Standarize(nn.Module):
    def __init__(self, sample):
        super().__init__()
        flat = torch.flatten(sample, start_dim=1)
        mean = flat.mean(dim=0, keepdim=True)
        std = flat.std(dim=0, keepdim=True)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, X):
        return (X-self.mean)/self.std
    
# spliting data and setting standarizer
train_data, valid_data, test_data = split_data()
all_images = torch.stack([img for img, _ in train_data])
standarize = Standarize(all_images)

# Loaders for smaller and more random training per epoch
train_loader, valid_loader, test_loader = train_valid_test_Loaders(train_data, valid_data, test_data)

def objective(trial, train_loader, valid_loader, model_dict, device):
    n_epochs = 100
    model = ResNet34().to(device)
    learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-4, log=True)
    max_lr = trial.suggest_float("max_lr", 1e-3, 1e-2, log=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.NAdam(model.parameters(), lr = learning_rate, betas=(.9, .999))
    metrics = torchmetrics.Accuracy(task="multiclass", num_classes=6).to(device)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, epochs=n_epochs, steps_per_epoch=len(train_loader), max_lr=max_lr)
    print(f"Starting optimization of {n_epochs} n_epochs, learning_rate {learning_rate}")
    history = train_with_early_stopping(model, optimizer, criterion, metrics, train_loader, valid_loader, n_epochs, scheduler=scheduler, device=device)

    model_dict[trial.number] ={
        "model_hyperparameters": {"max_lr": max_lr, "learning_rate": learning_rate},
    }
    return evaluate(model, valid_loader, metrics, device)

torch.manual_seed(42)

# Checking for the most optiml device to train
if torch.cuda.is_available():
    device = 'cuda'
elif torch.backends.mps.is_available():
    device = 'mps'
else:
    device = 'cpu'

# Set optuna
sampler = optuna.samplers.TPESampler(seed=42)
pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5, interval_steps=1)
study = optuna.create_study(direction='maximize', sampler=sampler, pruner=pruner)

model_dict = {}

# Start optuna optimization
objective_with_data = lambda trial: objective(trial, train_loader, valid_loader, model_dict, device=device)
study.optimize(objective_with_data, n_trials=10)

# Save best params
torch.save(model_dict[study.best_trial.number], config.MODELS / "bestModelParams.pt")
print("The best parameters:", study.best_params)
print("The best score:", study.best_value)