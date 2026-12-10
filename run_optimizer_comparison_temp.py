from pathlib import Path
import pandas as pd
import torch
from src.pipeline import train_model

if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use a CUDA-enabled environment.")

    out = Path("outputs")
    rows = []

    experiments = [
        ("sgd", 0.01, 0.0),
        ("sgd_momentum", 0.01, 0.9),
        ("adam", 0.001, 0.0),
    ]

    for optimizer, lr, momentum in experiments:
        print(
            f"\nRunning {optimizer}: lr={lr}, momentum={momentum}",
            flush=True,
        )

        _, history, checkpoint = train_model(
            root=".",
            name="resnet18",
            epochs=10,
            batch=32,
            lr=lr,
            optimizer=optimizer,
            mode="head",
            device_name="cuda",
            size=256,
            checkpoint_dir=out / "optimizer_checkpoints" / optimizer,
        )

        history_dir = out / "optimizer_histories"
        history_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(
            history_dir / f"{optimizer}.csv",
            index=False,
        )

        best_acc_epoch = max(
            range(len(history["val_accuracy"])),
            key=lambda i: history["val_accuracy"][i],
        )

        rows.append({
            "optimizer": optimizer,
            "learning_rate": lr,
            "momentum": momentum,
            "batch_size": 32,
            "epoch_budget": 10,
            "epochs_completed": len(history["train_loss"]),
            "best_validation_accuracy": max(history["val_accuracy"]),
            "best_accuracy_epoch": best_acc_epoch + 1,
            "final_validation_accuracy": history["val_accuracy"][-1],
            "best_validation_qwk": max(history["val_kappa"]),
            "final_validation_qwk": history["val_kappa"][-1],
            "final_train_loss": history["train_loss"][-1],
            "final_validation_loss": history["val_loss"][-1],
            "checkpoint": str(checkpoint),
        })

    table_dir = out / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(table_dir / "optimizer_comparison.csv", index=False)

    print("\nResults:")
    print(results.to_string(index=False))
    print(f"\nSaved: {table_dir / 'optimizer_comparison.csv'}")
