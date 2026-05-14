#!/usr/bin/env python
"""
Fast external validation for 'Ours' model.
Train on full NCT-CRC-HE-100K (or subsample), Evaluate on CRC-VAL-HE-7K.
Supports CUDA and CPU automatically.
"""
import os, sys, json, time, gc, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import classification_report, balanced_accuracy_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from data.dataset import MedicalImageDataset
from data.transforms import get_train_transforms, get_val_transforms
from models.full_model import create_model
from training.losses import CombinedLoss


def stratified_subsample(dataset, max_per_class=1200):
    """Take a stratified subsample from the dataset."""
    from collections import defaultdict
    class_indices = defaultdict(list)
    for idx, (_, label) in enumerate(dataset.samples):
        class_indices[label].append(idx)

    selected = []
    for cls_idx, indices in class_indices.items():
        np.random.seed(42)
        if len(indices) > max_per_class:
            chosen = np.random.choice(indices, max_per_class, replace=False).tolist()
        else:
            chosen = indices
        selected.extend(chosen)

    np.random.seed(42)
    np.random.shuffle(selected)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir', default='data/NCT-CRC-HE/NCT-CRC-HE-100K')
    parser.add_argument('--val_dir', default='data/NCT-CRC-HE/CRC-VAL-HE-7K')
    parser.add_argument('--output_dir', default='outputs_nctcrc_full')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--subsample', type=int, default=0,
                        help='Max samples per class for training (0=use all)')
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_path = os.path.join(PROJECT_ROOT, args.train_dir)
    val_path = os.path.join(PROJECT_ROOT, args.val_dir)

    train_dataset = MedicalImageDataset(train_path, transform=get_train_transforms((224, 224)))
    val_dataset = MedicalImageDataset(val_path, transform=get_val_transforms((224, 224)))

    classes = train_dataset.classes
    num_classes = len(classes)

    # Subsample if requested
    if args.subsample > 0:
        indices = stratified_subsample(train_dataset, max_per_class=args.subsample)
        train_subset = Subset(train_dataset, indices)
        print(f"Subsampled: {len(train_subset)} from {len(train_dataset)} (max {args.subsample}/class)")
    else:
        train_subset = train_dataset

    print(f"Train: {len(train_subset)} images, Val: {len(val_dataset)} images, {num_classes} classes")

    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=(device.type == 'cuda'),
                              drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=(device.type == 'cuda'))

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  MODEL: ours (ConvNeXt V2 + CBAM + AWF + Hybrid Head)")
    print(f"  Train: {len(train_subset)}, Val: {len(val_dataset)}")
    print(f"  Batch size: {args.batch_size}, Device: {device}")
    print(f"{'='*60}")

    model = create_model(num_classes, model_size='base').to(device)
    criterion = CombinedLoss(num_classes=num_classes, label_smoothing=0.05)
    # Use SGD with momentum - needs 50% less memory than Adam for optimizer states
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr * 10, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    use_amp = (device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda') if use_amp else None

    best_acc = 0
    patience_counter = 0
    best_state = None

    start = time.time()

    for epoch in range(args.epochs):
        model.train()
        correct, total, batch_count = 0, 0, 0
        epoch_start = time.time()

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            if use_amp:
                with torch.amp.autocast('cuda'):
                    out = model(images)
                    losses = criterion(out, labels)
                    loss = losses['total']
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(images)
                losses = criterion(out, labels)
                loss = losses['total']
                loss.backward()
                optimizer.step()

            _, preds = out['logits'].max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            batch_count += 1

            if batch_count % 100 == 0:
                elapsed = time.time() - epoch_start
                speed = total / elapsed
                print(f"    batch {batch_count}, acc: {100*correct/total:.1f}%, "
                      f"speed: {speed:.0f} img/s, elapsed: {elapsed/60:.1f}min")

        scheduler.step()
        train_acc = 100.0 * correct / total

        # Validate
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                out = model(images)
                _, preds = out['logits'].max(1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        val_acc = 100.0 * val_correct / val_total

        epoch_time = time.time() - epoch_start
        print(f"  Epoch {epoch+1}/{args.epochs}: Train={train_acc:.2f}% Val={val_acc:.2f}% "
              f"({epoch_time/60:.1f}min)")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            print(f"    >> New best: {val_acc:.2f}%")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"    Early stopping at epoch {epoch+1}")
                break

    if best_state:
        model.load_state_dict(best_state)

    train_time = time.time() - start

    # Final evaluation
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            out = model(images)
            _, preds = out['logits'].max(1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    acc = 100.0 * (y_true == y_pred).mean()
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=classes, digits=4, output_dict=True)

    results = {
        'model': 'ours',
        'accuracy': acc,
        'balanced_accuracy': bal_acc,
        'f1_macro': report['macro avg']['f1-score'],
        'f1_weighted': report['weighted avg']['f1-score'],
        'train_time_min': train_time / 60,
        'best_val_acc': best_acc,
        'train_size': len(train_subset),
        'val_size': len(val_dataset),
    }

    print(f"\n  FINAL RESULTS:")
    print(f"  Accuracy: {acc:.2f}%")
    print(f"  Balanced Accuracy: {bal_acc:.4f}")
    print(f"  F1 Macro: {report['macro avg']['f1-score']:.4f}")
    print(f"  Time: {train_time/60:.1f} min")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4))

    with open(os.path.join(args.output_dir, 'ours_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.output_dir}/ours_results.json")


if __name__ == '__main__':
    main()
