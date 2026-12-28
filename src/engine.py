import torch
from pathlib import Path

try:
    from .checkpointing import load_checkpoint, save_checkpoint
except ImportError:
    from checkpointing import load_checkpoint, save_checkpoint
from torch.utils.data import TensorDataset, DataLoader

def train_one_epoch(model, device, optimizer, loss_fn, loader, custom_train=None, mix_up_data=None, alpha=None, caching=False):
    total_loss = 0
    total_size = 0
    correct = 0
    if custom_train is not None:
        custom_train(model)
    else:
        model.train()
    if caching not in [False, True]:
        raise ValueError("caching must be false or true")
    for batch_x, batch_y in loader:
        if mix_up_data is None:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            if caching == False:
                logits = model(batch_x)
            elif caching == True:
                logits = model.fc(batch_x)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            optimizer.step()
            pred = logits.argmax(dim=1)
            total_size += batch_y.size(0)
            total_loss += loss.item() * batch_y.size(0)
            correct += (pred == batch_y).sum().item()
        else:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            mix_image, lam, label_a, label_b = mix_up_data(batch_x, batch_y, alpha)
            if caching == False:
                logits = model(mix_image)
            elif caching == True:
                logits = model.fc(mix_image)
            loss_a = loss_fn(logits, label_a)
            loss_b = loss_fn(logits, label_b)
            loss = loss_a * lam + (1 - lam) * loss_b
            loss.backward()
            optimizer.step()
            total_size += batch_y.size(0)
            total_loss += loss.item() * batch_y.size(0)
    if total_size == 0:
        raise ValueError("data is empty")
    epoch_loss = total_loss / total_size
    if mix_up_data is None:
        epoch_accuracy = correct / total_size
        metrics = {
            "loss": epoch_loss,
            "accuracy": epoch_accuracy
        }
    else:
        metrics = {
            "loss": epoch_loss
        }
    return metrics

def evaluate(model, device, loader, loss_fn, caching=False):
    total_loss = 0
    total_size = 0
    correct = 0
    model.eval()
    if caching not in [False, True]:
        raise ValueError("caching must be false or true")
    with torch.inference_mode():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            if caching == False:
                logits = model(batch_x)
            elif caching == True:
                logits = model.fc(batch_x)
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

def feature_extractor(model, device, loader, batch_size, shuffel=True):
    features = []
    labels = []
    model = model.to(device)
    model.eval()
    with torch.inference_mode():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            feature = model(batch_x)
            features.append(feature.cpu())
            labels.append(batch_y.cpu())
    features = torch.cat(features, dim=0)
    labels = torch.cat(labels, dim=0)
    tensor = TensorDataset(features, labels)
    data = DataLoader(tensor, batch_size=batch_size, shuffle=shuffel)
    return data



def fit(
    model,
    device,
    loader_train,
    loader_val,
    loss_fn,
    optimizer,
    epochs,
    custom_train=None,
    min_delta=None,
    scheduler=None,
    patience=None,
    mix_up_fn=None,
    alpha=None,
    caching=False,
    *,
    checkpoint_dir=None,
    resume_from=None,
    save_every=1,
    scaler=None,
    restore_rng=False,
):

    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if min_delta is None or min_delta <= 0:
        raise ValueError("min delta must be positive")
    if patience is not None and patience <= 0:
        raise ValueError("patience must be positive")
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if resume_from is None:
            automatic_last_checkpoint = checkpoint_dir / "last.pt"
            if automatic_last_checkpoint.is_file():
                resume_from = automatic_last_checkpoint
    if not isinstance(save_every, int) or isinstance(save_every, bool) or save_every <= 0:
        raise ValueError("save_every must be a positive integer")
    
    best_loss = float("inf")
    best_loss_model = float("inf")
    counter = 0
    train_loss_history = []
    train_accuracy_history = []
    val_loss_history = []
    val_accuracy_history = []
    start_epoch = 0
    should_stop = False

    if resume_from is not None:
        checkpoint = load_checkpoint(
            resume_from,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            restore_rng=restore_rng,
        )
        extra = checkpoint.get("extra", {})
        start_epoch = int(checkpoint.get("epoch", 0))
        train_loss_history = list(extra.get("train_loss_history", []))
        train_accuracy_history = list(extra.get("train_accuracy_history", []))
        val_loss_history = list(extra.get("val_loss_history", []))
        val_accuracy_history = list(extra.get("val_accuracy_history", []))
        best_loss = float(extra.get("best_loss", best_loss))
        best_loss_model = float(extra.get("best_loss_model", best_loss_model))
        counter = int(extra.get("early_stop_counter", 0))

        if checkpoint_dir is None:
            checkpoint_dir = Path(resume_from).parent

    for epoch in range(start_epoch, epochs):
        train_metrics = train_one_epoch(model=model, device=device, optimizer=optimizer, loss_fn=loss_fn, loader=loader_train, custom_train=custom_train, mix_up_data=mix_up_fn, alpha=alpha, caching=caching)
        train_loss_history.append(train_metrics["loss"])
        if mix_up_fn is None:
            train_accuracy_history.append(train_metrics["accuracy"])
            print(f"train. epoch: {epoch + 1}, loss: {train_metrics["loss"]:.2f}. accuracy: {(train_metrics["accuracy"] * 100):.1f}%")
        else:
            print(f"train. epoch: {epoch + 1}, loss: {train_metrics["loss"]:.2f}.")
        val_metrics = evaluate(model=model, device=device, loader=loader_val, loss_fn=loss_fn, caching=caching)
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
                should_stop = True

        if checkpoint_dir is not None:
            checkpoint_extra = {
                "train_loss_history": train_loss_history,
                "train_accuracy_history": train_accuracy_history,
                "val_loss_history": val_loss_history,
                "val_accuracy_history": val_accuracy_history,
                "best_loss": best_loss,
                "best_loss_model": best_loss_model,
                "early_stop_counter": counter,
            }
            should_save_periodic = (epoch + 1) % save_every == 0 or epoch + 1 == epochs
            if should_save_periodic:
                save_checkpoint(
                    checkpoint_dir / "last.pt",
                    model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch + 1,
                    extra=checkpoint_extra,
                )
            if improved_model:
                save_checkpoint(
                    checkpoint_dir / "best.pt",
                    model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch + 1,
                    extra=checkpoint_extra,
                )
        if should_stop:
            break
    results = {
        "train_loss_history": train_loss_history,
        "train_accuracy_history": train_accuracy_history,
        "val_loss_history": val_loss_history,
        "val_accuracy_history": val_accuracy_history
    }
    return results