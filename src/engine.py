import torch

def train_one_epoch(model, device, optimizer, loss_fn, loader, custom_train=None):
    total_loss = 0
    total_size = 0
    correct = 0
    if custom_train is not None:
        custom_train(model)
    else:
        model.train()
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        optimizer.zero_grad()
        logits = model(batch_x)
        loss = loss_fn(logits, batch_y)
        loss.backward()
        optimizer.step()
        pred = logits.argmax(dim=1)
        total_size += batch_y.size(0)
        total_loss += loss.item() * batch_y.size(0)
        correct += (pred == batch_y).sum().item()
    if total_size == 0:
        raise ValueError("data is empty")
    epoch_loss = total_loss / total_size
    epoch_accuracy = correct / total_size
    metrics = {
        "loss": epoch_loss,
        "accuracy": epoch_accuracy
    }
    return metrics

def evaluate(model, device, loader, loss_fn):
    total_loss = 0
    total_size = 0
    correct = 0
    model.eval()
    with torch.inference_mode():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            logits = model(batch_x)
            pred = logits.argmax(dim=1)
            loss = loss_fn(logits, batch_y)
            total_loss += loss.item() * batch_y.size(0)
            total_size += batch_y.size(0)
            correct += (pred == batch_y).sum().item()
    if total_size == 0:
        raise ValueError("data is empty")
    epoch_loss = total_loss / total_size
    epoch_accuracy = correct / total_size
    metrics = {
        "loss": epoch_loss,
        "accuracy": epoch_accuracy
    }
    return metrics

def fit(model, device, loader_train, loader_val, loss_fn, optimizer, epochs, custom_train=None, min_delta=None, scheduler=None, patience=None):

    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if min_delta <= 0:
        raise ValueError("min delta must be positive")
    if patience is not None and patience <= 0:
        raise ValueError("patience must be positive")
    
    best_loss = float("inf")
    best_loss_model = float("inf")
    counter = 0
    train_loss_history = []
    train_accuracy_history = []
    val_loss_history = []
    val_accuracy_history = []

    for epoch in range(epochs):
        train_metrics = train_one_epoch(model=model, device=device, optimizer=optimizer, loss_fn=loss_fn, loader=loader_train, custom_train=custom_train)
        train_loss_history.append(train_metrics["loss"])
        train_accuracy_history.append(train_metrics["accuracy"])
        print(f"train. epoch: {epoch + 1}, loss: {train_metrics["loss"]:.2f}. accuracy: {(train_metrics["accuracy"] * 100):.1f}%")
        val_metrics = evaluate(model=model, device=device, loader=loader_val, loss_fn=loss_fn)
        val_loss_history.append(val_metrics["loss"])
        val_accuracy_history.append(val_metrics["accuracy"])
        print(f"val. epoch: {epoch + 1}. loss: {val_metrics["loss"]:.2f}. accuracy: {(val_metrics["accuracy"] * 100):.1f}%")
        if scheduler is not None:
            scheduler(val_metrics["loss"])

        improved = val_metrics["loss"] < best_loss - min_delta
        improved_model = val_metrics["loss"] < best_loss_model

        if patience is None and improved_model:
            best_loss_model = val_metrics["loss"]
            print(f"better model found in epoch: {epoch + 1}. with this loss: {val_metrics["loss"]}. and this accuracy: {val_metrics["accuracy"]* 100}%")
        elif patience is not None and improved:
            best_loss = val_metrics["loss"]
            counter = 0
            print(f"better model found in early stoping method in epoch: {epoch + 1}. with this loss: {val_metrics["loss"]}. and this accuracy: {val_metrics["accuracy"]* 100}%")
        elif patience is not None and improved == False:
            counter += 1
            if counter >= patience:
                print(f"early stoped in epoch: {epoch + 1}. best loss is {best_loss}")
                break
    results = {
        "train_loss_history": train_loss_history,
        "train_accuracy_history": train_accuracy_history,
        "val_loss_history": val_loss_history,
        "val_accuracy_history": val_accuracy_history
    }
    return results