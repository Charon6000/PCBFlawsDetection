import torch, torchvision, config, optuna, copy, time
import torch.nn as nn
import torchvision.transforms.v2 as T

def train_with_early_stopping(model, optimizer, criterion, metric, train_loader, valid_loader, n_epochs, patience=10, checkpoint_path = config.MODELS / "model_trained.pt", scheduler = None, device = 'cpu', warmup_epochs=0):
    history = {"train_losses":[], "train_metrics":[], "valid_metrics":[]}
    best_metric = .0
    patience_counter = 0
    for epoch in range(n_epochs):
        total_loss = .0
        metric.reset()
        model.train()
        t0 = time.time()

        # Training
        for X_batch, Y_batch in train_loader:
            X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)
            y_pred = model(X_batch)
            loss = criterion(y_pred, Y_batch)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad()
            metric.update(y_pred, Y_batch)

        # Saving the best model
        train_metric = metric.compute().item()
        valid_metric = evaluate(model, valid_loader, metric, device).item()
        if valid_metric > best_metric:
            torch.save(model.state_dict(), checkpoint_path)
            best_metric = valid_metric
            best = " (best)"
            patience_counter = 0
        else:
            if epoch >= warmup_epochs: 
                patience_counter += 1
            best = ""

        # Show feedback
        t1 = time.time()
        history["train_losses"].append(total_loss/len(train_loader))
        history["valid_metrics"].append(valid_metric)
        history["train_metrics"].append(train_metric)
        print(f"\nEpoch: {epoch + 1}/{n_epochs}, loss: {history["train_losses"][-1]:.4f}, train score: {train_metric:.4f}, valid score: {valid_metric:.4f}, time: {t1-t0:.4f}s{best}")

        if patience <= patience_counter:
            print("Early stopping!")
            break
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return history

def evaluate(model, valid_loader, metrics, device):
    model.eval()
    metrics.reset()
    with torch.no_grad():
        for X_batch, Y_batch in valid_loader:
            X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)
            y_pred = model(X_batch)
            metrics.update(y_pred, Y_batch)
    return metrics.compute()

