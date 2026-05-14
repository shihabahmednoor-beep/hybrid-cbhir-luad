#!/usr/bin/env python
"""
Fair External Validation: All models trained on same 10.8K stratified subsample.
Train on NCT-CRC-HE-100K subsample (1200/class), Evaluate on CRC-VAL-HE-7K.
"""
import os, sys, json, time, gc, argparse
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import classification_report, balanced_accuracy_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from data.dataset import MedicalImageDataset
from data.transforms import get_train_transforms, get_val_transforms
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


def stratified_subsample(dataset, max_per_class=1200, seed=42):
    """Take a stratified subsample from the dataset."""
    class_indices = defaultdict(list)
    for idx, (_, label) in enumerate(dataset.samples):
        class_indices[label].append(idx)

    selected = []
    rng = np.random.RandomState(seed)
    for cls_idx, indices in class_indices.items():
        if len(indices) > max_per_class:
            chosen = rng.choice(indices, max_per_class, replace=False).tolist()
        else:
            chosen = indices
        selected.extend(chosen)

    rng.shuffle(selected)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir', default='data/NCT-CRC-HE/NCT-CRC-HE-100K')
    parser.add_argument('--val_dir', default='data/NCT-CRC-HE/CRC-VAL-HE-7K')
    parser.add_argument('--output_dir', default='outputs_nctcrc_fair')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--subsample', type=int, default=1200)
    parser.add_argument('--models', nargs='+',
                        default=['resnet50', 'efficientnet_b0', 'densenet121'])
    args = parser.parse_args()

    torch.manual_seed(42)
    # Force CPU since RTX 5070 not supported
    device = torch.device('cpu')
    print(f"Device: {device}")

    train_path = os.path.join(PROJECT_ROOT, args.train_dir)
    val_path = os.path.join(PROJECT_ROOT, args.val_dir)

    train_dataset = MedicalImageDataset(train_path, transform=get_train_transforms((224, 224)))
    val_dataset = MedicalImageDataset(val_path, transform=get_val_transforms((224, 224)))

    classes = train_dataset.classes
    num_classes = len(classes)

    # Stratified subsample (SAME subsample for all models to be fair)
    indices = stratified_subsample(train_dataset, max_per_class=args.subsample, seed=42)
    train_subset = Subset(train_dataset, indices)
    print(f"Subsampled: {len(train_subset)} from {len(train_dataset)} (max {args.subsample}/class)")
    print(f"Train: {len(train_subset)} images, Val: {len(val_dataset)} images, {num_classes} classes")

    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    os.makedirs(args.output_dir, exist_ok=True)
    all_results = {}

    for model_name in args.models:
        print(f"\n{'='*60}")
        print(f"  MODEL: {model_name}")
        print(f"  Train: {len(train_subset)}, Val: {len(val_dataset)}")
        print(f"{'='*60}", flush=True)

        model = create_baseline_model(model_name, num_classes).to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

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
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                _, preds = logits.max(1)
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
                    logits = model(images)
                    _, preds = logits.max(1)
                    val_correct += (preds == labels).sum().item()
                    val_total += labels.size(0)
            val_acc = 100.0 * val_correct / val_total
            epoch_time = time.time() - epoch_start
            print(f"  Epoch {epoch+1}/{args.epochs}: Train={train_acc:.2f}% Val={val_acc:.2f}% ({epoch_time/60:.1f}min)", flush=True)

            if val_acc > best_acc:
                best_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"    >> New best: {val_acc:.2f}%", flush=True)
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    print(f"    Early stopping at epoch {epoch+1}", flush=True)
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
                logits = model(images)
                _, preds = logits.max(1)
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        acc = 100.0 * (y_true == y_pred).mean()
        bal_acc = balanced_accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=classes, digits=4, output_dict=True)

        results = {
            'model': model_name,
            'accuracy': acc,
            'balanced_accuracy': bal_acc,
            'f1_macro': report['macro avg']['f1-score'],
            'f1_weighted': report['weighted avg']['f1-score'],
            'train_time_min': train_time / 60,
            'best_val_acc': best_acc,
            'train_size': len(train_subset),
            'val_size': len(val_dataset),
        }
        all_results[model_name] = results
        print(f"  Acc: {acc:.2f}% Bal: {bal_acc:.4f} F1: {report['macro avg']['f1-score']:.4f}", flush=True)

        with open(os.path.join(args.output_dir, f'{model_name}_results.json'), 'w') as f:
            json.dump(results, f, indent=2)

        del model
        gc.collect()

    # Save summary
    with open(os.path.join(args.output_dir, 'summary.json'), 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  FAIR COMPARISON ON 10.8K SUBSAMPLE")
    print(f"{'='*60}")
    for name, r in all_results.items():
        print(f"{name:<20} Acc:{r['accuracy']:>6.2f}% Bal:{r['balanced_accuracy']:>.4f} F1:{r['f1_macro']:>.4f} Time:{r['train_time_min']:>.1f}m", flush=True)


if __name__ == '__main__':
    main()
