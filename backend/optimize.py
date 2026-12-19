import torch, optuna, config, torchmetrics, copy, argparse
import torch.nn as nn
from ResNet_classificator import ResNet34
from preprocces import train_valid_test_Loaders, split_data, Standarize
from train import train_with_early_stopping, evaluate

def build_model(standarize):
    return nn.Sequential(standarize, ResNet34(num_classes=config.NUM_CLASSES))

def objective(trial, train_loader, valid_loader, model_dict, device, n_epochs, standarize):
    model = build_model(copy.deepcopy(standarize)).to(device)
    max_lr = trial.suggest_float("max_lr", 3e-4, 3e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.NAdam(model.parameters(), lr = max_lr, betas=(.9, .999), weight_decay=weight_decay)
    metrics = torchmetrics.Accuracy(task="multiclass", num_classes=config.NUM_CLASSES).to(device)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, epochs=n_epochs, steps_per_epoch=len(train_loader), max_lr=max_lr)
    checkpoint_path = config.MODELS / f"trial_{trial.number}.pt"
    print(f"Starting optimization of {n_epochs} n_epochs, max_lr {max_lr}, weight_decay {weight_decay}")
    history = train_with_early_stopping(model, optimizer, criterion, metrics, train_loader, valid_loader, n_epochs, patience=15, checkpoint_path=checkpoint_path, scheduler=scheduler, device=device, warmup_epochs=int(n_epochs * config.RAISE_LR))

    model_dict[trial.number] ={
        "model_hyperparameters": {"max_lr": max_lr, "weight_decay": weight_decay},
    }
    return evaluate(model, valid_loader, metrics, device)

def main(n_epochs, n_trials):
    torch.manual_seed(config.SEED)

    # Checking for the most optiml device to train
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'

    # spliting data and setting standarizer
    train_data, valid_data, test_data = split_data()
    standarize = Standarize.from_data(train_data.X)

    # Loaders for smaller and more random training per epoch
    train_loader, valid_loader, test_loader = train_valid_test_Loaders(train_data, valid_data, test_data)

    # Set optuna
    sampler = optuna.samplers.TPESampler(seed=config.SEED)
    pruner = optuna.pruners.NopPruner()
    study = optuna.create_study(direction='maximize', sampler=sampler, pruner=pruner)

    model_dict = {}

    # Start optuna optimization
    objective_with_data = lambda trial: objective(trial, train_loader, valid_loader, model_dict, device=device, n_epochs= n_epochs, standarize=standarize)
    study.optimize(objective_with_data, n_trials=n_trials)

    # Keep only the best trial
    best_number = study.best_trial.number
    for trial in config.MODELS.glob("trial_*.pt"):
        if trial.name == f"trial_{best_number}.pt":
            trial.replace(config.MODELS / "model_trainde.pt")
        else:
            trial.unlink()

    # Save best params
    torch.save(model_dict[best_number], config.MODELS / "bestModelParams.pt")
    print("The best parameters:", study.best_params)
    print("The best score:", study.best_value)

    # Final check of saved model performance
    model = build_model(copy.deepcopy(standarize)).to(device)
    model.load_state_dict(torch.load(config.MODELS / "model_trained.pt", map_location = device))
    metrics = torchmetrics.Accuracy(task="multiclass", num_classes=6).to(device)
    print("Test accuracy: ", evaluate(model, test_loader, metrics, device))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--trials", type=int, default=10)
    args = parser.parse_args()
    main(args.epochs, args.trials)
