"""Train and compare five models on MNIST. Run: python train.py"""

import csv
import math
import platform
import shutil
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
SEED = 42
EPOCHS = 5
BATCH_SIZE = 128


def load_data():
    path = ROOT / "data" / "mnist.npz"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        temp = path.with_suffix(".download")
        with urlopen(DATA_URL, timeout=45) as source, temp.open("wb") as destination:
            shutil.copyfileobj(source, destination)
        temp.replace(path)
    with np.load(path) as data:
        train_images, train_labels = data["x_train"], data["y_train"]
        test_images, test_labels = data["x_test"], data["y_test"]
    assert train_images.shape == (60_000, 28, 28)
    assert test_images.shape == (10_000, 28, 28)
    order = np.random.default_rng(SEED).permutation(len(train_images))
    validation_ids, train_ids = order[:6000], order[6000:]

    def dataset(images, labels):
        return TensorDataset(torch.tensor(images, dtype=torch.float32).unsqueeze(1) / 255,
                             torch.tensor(labels, dtype=torch.long))

    return (dataset(train_images[train_ids], train_labels[train_ids]),
            dataset(train_images[validation_ids], train_labels[validation_ids]),
            dataset(test_images, test_labels), test_images, test_labels)


def build_model(cnn):
    if not cnn:
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10))
    return nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(16 * 7 * 7, 10),
    )


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    predictions, true_labels = [], []
    for images, labels in loader:
        predictions.append(model(images).argmax(dim=1))
        true_labels.append(labels)
    predicted = torch.cat(predictions).numpy()
    actual = torch.cat(true_labels).numpy()
    return float((predicted == actual).mean()), predicted


def save_csv(name, rows):
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    RESULTS.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    train, validation, test, test_images, test_labels = load_data()
    validation_loader = DataLoader(validation, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test, batch_size=BATCH_SIZE)
    configs = [
        ("Basic network + Adam", False, torch.optim.Adam, {"lr": .001}),
        ("CNN + Adam", True, torch.optim.Adam, {"lr": .001}),
        ("CNN + SGD", True, torch.optim.SGD, {"lr": .05}),
        ("CNN + SGD momentum", True, torch.optim.SGD, {"lr": .05, "momentum": .9}),
        ("CNN + RMSprop", True, torch.optim.RMSprop, {"lr": .001}),
    ]
    summaries, history, predictions = [], [], {}
    for name, cnn, optimizer_class, settings in configs:
        # The seed resets model weights and batch order at the start of every run.
        torch.manual_seed(SEED)
        model = build_model(cnn)
        train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True,
                                  generator=torch.Generator().manual_seed(SEED))
        optimizer = optimizer_class(model.parameters(), **settings)
        loss_function = nn.CrossEntropyLoss()
        elapsed_training = 0.0
        threshold_epoch = None
        for epoch in range(1, EPOCHS + 1):
            model.train()
            total_loss = 0.0
            start = perf_counter()
            for images, labels in train_loader:
                optimizer.zero_grad()
                loss = loss_function(model(images), labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(labels)
            elapsed_training += perf_counter() - start
            train_loss = total_loss / len(train)
            assert math.isfinite(train_loss)
            validation_accuracy, _ = evaluate(model, validation_loader)
            if validation_accuracy >= .95 and threshold_epoch is None:
                threshold_epoch = epoch
            history.append({"run": name, "epoch": epoch, "train_loss": train_loss,
                            "validation_accuracy": validation_accuracy,
                            "training_seconds_so_far": elapsed_training})
            print(f"{name}, epoch {epoch}/{EPOCHS}, val accuracy {validation_accuracy:.2%}", flush=True)

        test_accuracy, test_predictions = evaluate(model, test_loader)
        predictions[name] = test_predictions
        summaries.append({"run": name, "learning_rate": settings["lr"],
                          "momentum": settings.get("momentum", 0),
                          "parameters": sum(parameter.numel() for parameter in model.parameters()),
                          "final_validation_accuracy": validation_accuracy,
                          "test_accuracy": test_accuracy,
                          "test_correct": int((test_predictions == test_labels).sum()),
                          "training_seconds": elapsed_training,
                          "first_epoch_at_95pct": threshold_epoch})

    save_csv("metrics.csv", summaries)
    save_csv("learning_curves.csv", history)
    save_csv("test_predictions.csv", [
        {"index": i, "actual": int(label),
         **{name: int(predicted[i]) for name, predicted in predictions.items()}}
        for i, label in enumerate(test_labels)
    ])
    (RESULTS / "run_info.txt").write_text(
        f"Python {platform.python_version()}\nPyTorch {torch.__version__}\nCPU (4 threads)\n"
        f"Seed {SEED}\nEpochs {EPOCHS}\nBatch size {BATCH_SIZE}\n"
        f"Training {len(train)}\nValidation {len(validation)}\nTest {len(test)}\n",
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    for name, cnn, *_ in configs:
        if cnn:
            run = [row for row in history if row["run"] == name]
            ax.plot([row["epoch"] for row in run],
                    [100 * row["validation_accuracy"] for row in run],
                    marker="o", label=name.removeprefix("CNN + "))
    ax.set(xlabel="Epoch", ylabel="Validation accuracy (%)",
           xticks=range(1, EPOCHS + 1))
    ax.grid(alpha=.24)
    ax.legend(loc="lower right")
    fig.savefig(RESULTS / "validation_accuracy.png", dpi=180)
    plt.close(fig)

    # Select the model for the error gallery using validation accuracy.
    best = max(summaries[1:], key=lambda row: row["final_validation_accuracy"])["run"]
    predicted = predictions[best]
    errors = np.flatnonzero(predicted != test_labels)
    sample = np.random.default_rng(SEED).choice(errors, size=8, replace=False)
    fig, axes = plt.subplots(2, 4, figsize=(8, 3.8), layout="constrained")
    for ax, i in zip(axes.flat, sample):
        ax.imshow(test_images[i], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"True {test_labels[i]} / Pred. {predicted[i]}", fontsize=10)
        ax.axis("off")
    fig.savefig(RESULTS / "wrong_predictions.png", dpi=180)
    plt.close(fig)
    mistakes = sorted(
        [(int(((test_labels == a) & (predicted == p)).sum()), a, p)
         for a in range(10) for p in range(10) if a != p],
        reverse=True,
    )
    save_csv("top_mistakes.csv", [
        {"run": best, "actual": a, "predicted": p, "count": count}
        for count, a, p in mistakes[:5]
    ])
    save_csv("error_examples.csv", [
        {"run": best, "test_index": int(i), "actual": int(test_labels[i]),
         "predicted": int(predicted[i])}
        for i in sample
    ])
    print(f"Saved results to {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
