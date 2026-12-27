"""
train.py
~~~~~~~~

Trains one model, chosen by name, on the images in dataset/.

    python train.py --model lenet
    python train.py --model convnext --epochs 10
    python train.py --model resnet --limit 64 --epochs 1     # quick test

The best weights go to weights/<model>_best.pth and the numbers of every epoch
to logs/<model>.csv.
"""

import argparse
import csv
import time

import torch
from torch import nn

import configs
from data_pipeline.dataset import CLASSES, build_dataloader
from models.alexnet import AlexNet
from models.convnexttinynet import ConvNeXtTiny
from models.googlenet import GoogLeNet
from models.lenet import LeeNet
from models.resnet import ResNet50


def build_model(name, pretrained=True):
    num_classes = len(CLASSES)
    if name == "lenet":
        return LeeNet(num_classes=num_classes)
    if name == "alexnet":
        return AlexNet(num_classes=num_classes)
    if name == "googlenet":
        return GoogLeNet(num_classes=num_classes)
    if name == "resnet":
        return ResNet50(num_classes=num_classes)
    if name == "convnext":
        return ConvNeXtTiny(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"unknown model: {name}")


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # GPU of Apple computers
        return torch.device("mps")
    return torch.device("cpu")


def macro_f1(predictions, labels, num_classes):
    """
    F1 is calculated for each class alone and then averaged, so a small class
    counts as much as a big one. Accuracy can hide a class that always fails.
    """
    scores = []
    for c in range(num_classes):
        true_pos = ((predictions == c) & (labels == c)).sum().item()
        false_pos = ((predictions == c) & (labels != c)).sum().item()
        false_neg = ((predictions != c) & (labels == c)).sum().item()
        total = 2 * true_pos + false_pos + false_neg
        scores.append(2 * true_pos / total if total > 0 else 0.0)
    return sum(scores) / num_classes


def run_epoch(model, loader, criterion, device, optimizer=None):
    """
    One pass over the data. With an optimizer the model learns, without one it
    is only evaluated. Returns (loss, accuracy, macro-F1).
    """
    training = optimizer is not None
    model.train(training)  # turns dropout and BatchNorm updates on or off

    total_loss = 0.0
    all_predictions, all_labels = [], []

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # the loss is a batch average, so multiply by the batch size
            total_loss += loss.item() * len(labels)
            all_predictions.append(logits.argmax(dim=1).cpu())
            all_labels.append(labels.cpu())

    predictions, labels = torch.cat(all_predictions), torch.cat(all_labels)
    accuracy = (predictions == labels).float().mean().item()
    return total_loss / len(labels), accuracy, macro_f1(predictions, labels, len(CLASSES))


def parse_args():
    parser = argparse.ArgumentParser(description="Train one CNN on the brain tumor images.")
    parser.add_argument("--model", required=True, choices=list(configs.MODEL_CONFIGS))
    parser.add_argument("--data-dir", default=configs.DATASET_DIR)
    parser.add_argument("--epochs", type=int, default=configs.EPOCHS)
    parser.add_argument("--batch-size", type=int, help="default: from configs.py")
    parser.add_argument("--lr", type=float, help="default: from configs.py")
    parser.add_argument("--workers", type=int, default=configs.NUM_WORKERS)
    parser.add_argument("--limit", type=int, help="use only N images per split (quick test)")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="train ConvNeXt from zero, without ImageNet weights")
    return parser.parse_args()


def main():
    args = parse_args()
    config = configs.MODEL_CONFIGS[args.model]
    batch_size = args.batch_size or config.batch_size
    lr = args.lr or config.lr

    torch.manual_seed(configs.SEED)
    device = pick_device()

    train_loader = build_dataloader(args.data_dir, "train", config.image_size, batch_size,
                                    args.workers, args.limit, configs.SEED)
    val_loader = build_dataloader(args.data_dir, "val", config.image_size, batch_size,
                                  args.workers, args.limit, configs.SEED)

    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=configs.WEIGHT_DECAY)

    # a quick test gets its own file names, so it never replaces real results
    run_name = args.model if args.limit is None else f"{args.model}_test"
    configs.WEIGHTS_DIR.mkdir(exist_ok=True)
    configs.LOGS_DIR.mkdir(exist_ok=True)
    weights_path = configs.WEIGHTS_DIR / f"{run_name}_best.pth"
    log_path = configs.LOGS_DIR / f"{run_name}.csv"

    print(f"{args.model} on {device}: {len(train_loader.dataset)} train images, "
          f"{len(val_loader.dataset)} val images, batch {batch_size}, lr {lr}")

    best_f1 = -1.0
    with open(log_path, "w", newline="") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "train_loss", "train_acc", "train_f1",
                         "val_loss", "val_acc", "val_f1", "seconds"])

        for epoch in range(1, args.epochs + 1):
            start = time.time()
            train_scores = run_epoch(model, train_loader, criterion, device, optimizer)
            val_scores = run_epoch(model, val_loader, criterion, device)
            seconds = time.time() - start

            # macro-F1 picks the best epoch, because the classes are not balanced
            is_best = val_scores[2] > best_f1
            if is_best:
                best_f1 = val_scores[2]
                torch.save({"model": args.model, "classes": CLASSES, "epoch": epoch,
                            "val_f1": best_f1, "state_dict": model.state_dict()},
                           weights_path)

            print(f"epoch {epoch}/{args.epochs}  "
                  "train loss {:.4f} acc {:.3f} f1 {:.3f}  |  ".format(*train_scores)
                  + "val loss {:.4f} acc {:.3f} f1 {:.3f}".format(*val_scores)
                  + f"  ({seconds:.1f}s)" + ("  * best" if is_best else ""))
            writer.writerow([epoch, *(f"{x:.4f}" for x in train_scores + val_scores),
                             f"{seconds:.1f}"])
            log_file.flush()  # keeps the log even if the training is stopped

    print(f"best val macro-F1 {best_f1:.3f}, weights saved to {weights_path}")


if __name__ == "__main__":
    main()
