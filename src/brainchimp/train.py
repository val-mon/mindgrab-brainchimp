import argparse
import csv
import os
import random
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

import brainchimp
from brainchimp.dataset import MacaqueDataset
from brainchimp.meshnet import MeshNet
from brainchimp.metrics import dice

ROOT = Path(brainchimp.__file__).resolve().parents[2]
os.chdir(ROOT)

torch.manual_seed(0)
np.random.seed(0)
random.seed(0)

device = (
    torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"  # type: ignore
)
amp = device != "cpu"


def init_model(lr, decay, frozens):
    # load the model
    model = MeshNet(1, 2, 15, "data/mindgrab/model.json")
    state = torch.load(
        "data/mindgrab/model.pth",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state, strict=True)
    model = model.to(device)

    # freeze first layers
    for name, param in model.named_parameters():
        layer_number = int(name.split(".")[1])
        if layer_number < frozens:
            param.requires_grad = False

    # define optimizer
    optimizer = torch.optim.Adam(
        filter(lambda param: param.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=decay,
    )
    scaler = torch.amp.GradScaler(device, enabled=amp)

    return model, optimizer, scaler


def params_check(model):
    """
    Verify the proportion of frozen parameters
    """
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print("trainable params : ", trainable)
    total = sum(param.numel() for param in model.parameters())
    print("total params     : ", total)

    print("proportion       : ", round(trainable / total, 2))


def dice_loss(logits, y, smooth=1.0):
    p = logits.softmax(dim=1)
    loss = 0.0
    length = p.shape[1]

    for c in range(length):
        t = (y == c).float()
        inter = (p[:, c] * t).sum(dim=(1, 2, 3))
        loss += 1 - (2 * inter + smooth) / ((p[:, c] + t).sum(dim=(1, 2, 3)) + smooth)

    return loss / length


def train(dataloader, model, optimizer, scheduler, scaler):
    model.train()
    train_loss = 0.0

    for X, y in dataloader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            logits = model(X)

        loss = dice_loss(logits.float(), y).mean()
        train_loss += loss.item()

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

    return train_loss / len(dataloader)


def test(dataloader, model):
    model.eval()
    test_loss = 0.0
    dice_scores = []

    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)

            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                logits = model(X)

            loss = dice_loss(logits.float(), y).mean()
            test_loss += loss.item()

            for pred, truth in zip(logits.argmax(dim=1).cpu().numpy(), y.cpu().numpy()):
                dice_scores.append(dice(pred == 1, truth == 1))

    return float(test_loss / len(dataloader)), float(np.mean(dice_scores))


def save_training_plot(path, train_losses, validation_losses=None):
    fig, ax = plt.subplots()
    nb_epochs = range(1, len(train_losses) + 1)

    ax.plot(nb_epochs, train_losses, label="Train")
    if validation_losses:
        ax.plot(nb_epochs, validation_losses, label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss over time")
    ax.legend()
    ax.grid(True)

    fig.savefig(path)
    plt.close(fig)


def validate_hyperparameters(
    out,
    df,
    batch_size,
    crop,
    epochs,
    frozens,
    lr,
    decay,
):
    out_path = ROOT / out
    out_path.mkdir(parents=True, exist_ok=True)

    sites = df["site"].unique().to_list()
    nb_sites = len(sites)
    val_dices = {site: 0 for site in sites}

    # site cross validation
    for i, site in enumerate(sites):
        print(f"site: {site} ({i + 1}/{nb_sites})")

        model, optimizer, scaler = init_model(lr, decay, frozens)

        df_train = df.filter(pl.col("site") != site)
        train_dataloader = DataLoader(
            MacaqueDataset(df_train, crop),
            batch_size=batch_size,
            shuffle=True,
        )

        df_validation = df.filter(pl.col("site") == site)
        validation_dataloader = DataLoader(
            MacaqueDataset(df_validation),
            batch_size=batch_size,
            shuffle=False,
        )

        total_steps = epochs * len(train_dataloader)
        pct_start = min(0.9, max(0.1, 1.1 / total_steps))
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr,
            epochs=epochs,
            steps_per_epoch=len(train_dataloader),
            div_factor=100,
            pct_start=pct_start,
        )

        site_dir = out_path / str(site)
        site_dir.mkdir(parents=True, exist_ok=True)

        best_dice = float("-inf")
        train_losses = []
        validation_losses = []
        data = []

        # training loop
        for epoch in range(epochs):
            print("\t", f"epoch {epoch + 1}/{epochs}")
            epoch_lr = optimizer.param_groups[0]["lr"]

            train_loss = train(train_dataloader, model, optimizer, scheduler, scaler)
            validation_loss, val_dice = test(validation_dataloader, model)
            val_dices[site] = val_dice

            # save best model
            if val_dice > best_dice:
                best_dice = val_dice
                torch.save(model.state_dict(), site_dir / "best.pth")

            train_losses.append(train_loss)
            validation_losses.append(validation_loss)
            data.append(
                {
                    "epoch": epoch + 1,
                    "lr": epoch_lr,
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    "val_dice": val_dice,
                }
            )

        # savings
        with open(site_dir / "log.csv", "w", newline="") as csvfile:
            fieldnames = ["epoch", "lr", "train_loss", "validation_loss", "val_dice"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)
        save_training_plot(site_dir / "training.png", train_losses, validation_losses)

    stats = np.array(list(val_dices.values()), dtype=float)
    with open(out_path / "stats.txt", "w") as f:
        f.write(f"avg dice: {stats.mean()}\n")
        f.write(f"std dice: {stats.std()}\n")
        f.write(f"dice per site: {val_dices}\n")


def fine_tune_mindgrab(
    out,
    df,
    batch_size,
    crop,
    epochs,
    frozens,
    lr,
    decay,
):
    """Fine tune the model with all the sites."""
    out_path = ROOT / out
    out_path.mkdir(parents=True, exist_ok=True)

    model, optimizer, scaler = init_model(lr, decay, frozens)
    train_dataloader = DataLoader(
        MacaqueDataset(df, crop),
        batch_size=batch_size,
        shuffle=True,
    )

    total_steps = epochs * len(train_dataloader)
    pct_start = min(0.9, max(0.1, 1.1 / total_steps))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(train_dataloader),
        div_factor=100,
        pct_start=pct_start,
    )

    train_losses = []
    data = []

    # training loop
    for epoch in range(epochs):
        print(f"epoch {epoch + 1}/{epochs}")
        epoch_lr = optimizer.param_groups[0]["lr"]

        train_loss = train(train_dataloader, model, optimizer, scheduler, scaler)

        train_losses.append(train_loss)
        data.append(
            {
                "epoch": epoch + 1,
                "lr": epoch_lr,
                "train_loss": train_loss,
            }
        )

    # savings
    with open(out_path / "log.csv", "w", newline="") as csvfile:
        fieldnames = ["epoch", "lr", "train_loss"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)
    save_training_plot(out_path / "training.png", train_losses)
    torch.save(model.state_dict(), out_path / "final.pth")


if __name__ == "__main__":
    print(f"device: {device}")
    parser = argparse.ArgumentParser()

    # constants
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--table", type=str, default="data/train.parquet")
    parser.add_argument("--testsite", type=str, default="ion")

    # hyperparameters
    parser.add_argument("--batchsize", type=int, default=1)
    parser.add_argument("--crop", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--frozens", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--decay", type=float, default=1e-4)

    args = parser.parse_args()
    df = pl.read_parquet(args.table)
    df_without_testsite = df.filter(df["site"] != args.testsite)

    if args.finetune:
        if args.out is None:
            out = "data/mindgrab_finetuned/final_model"
            outpath = ROOT / out
            if outpath.exists():
                shutil.rmtree(outpath)
        else:
            out = args.out
        fine_tune_mindgrab(
            out=out,
            df=df_without_testsite,
            batch_size=args.batchsize,
            crop=args.crop,
            epochs=args.epochs,
            frozens=args.frozens,
            lr=args.lr,
            decay=args.decay,
        )
    else:
        if args.out is None:
            out = "data/mindgrab_finetuned/test"
            outpath = ROOT / out
            if outpath.exists():
                shutil.rmtree(outpath)
        else:
            out = args.out

        validate_hyperparameters(
            out=out,
            df=df_without_testsite,
            batch_size=args.batchsize,
            crop=args.crop,
            epochs=args.epochs,
            frozens=args.frozens,
            lr=args.lr,
            decay=args.decay,
        )
