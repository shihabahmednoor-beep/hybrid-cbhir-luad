#!/usr/bin/env python
"""
External Validation on Kimia Patch24C dataset.
Train on Kimia train set, evaluate on Kimia validate set.
"""
import os, sys, json, time, gc, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, balanced_accuracy_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from data.dataset import KimiaPatch24CDataset
from data.transforms import get_train_transforms, get_val_transforms
from models.full_model import create_model
from training.losses import CombinedLoss
import torchvision.models as tvm


def create_baseline_model(name, num_classes):
    if name == 'resnet50':
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.DEFAULT)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == 'efficientnet_b0':
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif name == 'densenet121':
        m = tvm.densenet121(weights=tvm.DenseNet121_Weights.DEFAULT)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    else:
        raise ValueError(f"Unknown: {name}")
    return m


def train_and_evaluate(model, train_loader, val_loader, num_classes, epochs, lr, patience, device, is_ours=False):
    """Train and evaluate a model."""
    if is_ours:
        criterion = CombinedLoss(num_classes=num_classes, label_smoothing=0.05)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_acc = 0
    patience_counter = 0
    best_state = None

    start = time.time()

    for epoch in range(epochs):
        model.train()
        correct, total, batch_count = 0, 0, 0
        epoch_start = time.time()

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            if is_ours:
                out = model(images)
                losses = criterion(out, labels)
                loss = losses['total']
                _, preds = out['logits'].max(1)
            else:
                logits = model(images)
                loss = criterion(logits, labels)
                _, preds = logits.max(1)

            loss.backward()
            optimizer.step()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            batch_count += 1
            if batch_count % 50 == 0:
                elapsed = time.time() - epoch_start
                print(f"    batch {batch_count}, acc: {100*correct/total:.1f}%, elapsed: {elapsed/60:.1f}min", flush=True)

        scheduler.step()
        train_acc = 100.0 * correct / total

        # Validate
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                if is_ours:
                    out = model(images)
                    _, preds = out['logits'].max(1)
                else:
                    logits = model(images)
                    _, preds = logits.max(1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        val_acc = 100.0 * val_correct / val_total

        print(f"  Epoch {epoch+1}/{epochs}: Train={train_acc:.2f}% Val={val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            print(f"    >> New best: {val_acc:.2f}%")
        else:
            patience_counter += 1
            if patience_counter >= patience:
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
            if is_ours:
                out = model(images)
                _, preds = out['logits'].max(1)
            else:
                logits = model(images)
                _, preds = logits.max(1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    acc = 100.0 * (y_true == y_pred).mean()
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    # Get class names from dataset
    classes = train_loader.dataset.classes
    report = classification_report(y_true, y_pred, target_names=classes, digits=4, output_dict=True)

    return {
        'accuracy': acc,
        'balanced_accuracy': bal_acc,
        'f1_macro': report['macro avg']['f1-score'],
        'f1_weighted': report['weighted avg']['f1-score'],
        'train_time_min': train_time / 60,
        'best_val_acc': best_acc,
    }, classification_report(y_true, y_pred, target_names=classes, digits=4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir', default='data/Kimia Patch24C/train/images')
    parser.add_argument('--val_dir', default='data/Kimia Patch24C/validate/images')
    parser.add_argument('--output_dir', default='outputs_kimia')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--models', nargs='+',
                        default=['resnet50', 'efficientnet_b0', 'densenet121', 'ours'])
    parser.add_argument('--cpu', action='store_true', help='Force CPU')
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device('cpu') if args.cpu else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    train_path = os.path.join(PROJECT_ROOT, args.train_dir)
    val_path = os.path.join(PROJECT_ROOT, args.val_dir)

    train_dataset = KimiaPatch24CDataset(train_path, transform=get_train_transforms((224, 224)))
    val_dataset = KimiaPatch24CDataset(val_path, transform=get_val_transforms((224, 224)))

    classes = train_dataset.classes
    num_classes = len(classes)
    print(f"Train: {len(train_dataset)} images, Val: {len(val_dataset)} images, {num_classes} classes")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=(device.type == 'cuda'),
                              drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=(device.type == 'cuda'))

    os.makedirs(args.output_dir, exist_ok=True)
    all_results = {}

    for model_name in args.models:
        print(f"\n{'='*60}")
        print(f"  MODEL: {model_name}")
        print(f"{'='*60}")

        if model_name == 'ours':
            model = create_model(num_classes, model_size='base').to(device)
            is_ours = True
        else:
            model = create_baseline_model(model_name, num_classes).to(device)
            is_ours = False

        results, report_str = train_and_evaluate(
            model, train_loader, val_loader, num_classes,
            args.epochs, args.lr, args.patience, device, is_ours
        )
        results['model'] = model_name
        results['train_size'] = len(train_dataset)
        results['val_size'] = len(val_dataset)
        all_results[model_name] = results

        print(f"\n  Accuracy: {results['accuracy']:.2f}%")
        print(f"  Balanced Accuracy: {results['balanced_accuracy']:.4f}")
        print(f"  F1 Macro: {results['f1_macro']:.4f}")
        print(report_str)

        with open(os.path.join(args.output_dir, f'{model_name}_results.json'), 'w') as f:
            json.dump(results, f, indent=2)

        del model
        torch.cuda.empty_cache()
        gc.collect()

    # Summary
    print(f"\n{'='*60}")
    print(f"  KIMIA PATCH24C EXTERNAL VALIDATION")
    print(f"{'='*60}")
    print(f"{'Model':<20} {'Acc(%)':>8} {'Bal.Acc':>8} {'F1 Mac':>8} {'Time':>8}")
    print("-" * 55)
    for name, r in all_results.items():
        print(f"{name:<20} {r['accuracy']:>7.2f}% {r['balanced_accuracy']:>8.4f} "
              f"{r['f1_macro']:>8.4f} {r['train_time_min']:>6.1f}m")


if __name__ == '__main__':
    main()
