#!/usr/bin/env python
"""
External Validation: Train on NCT-CRC-HE-100K, Evaluate on CRC-VAL-HE-7K.
Uses separate train/val directories (no split needed).
"""
import os, sys, json, time, gc, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, balanced_accuracy_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from data.dataset import MedicalImageDataset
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


class SimpleTrainer:
    def __init__(self, model, train_loader, val_loader, epochs, lr, patience, device):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.device = device
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-6)
        self.use_amp = (device.type == 'cuda')
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None
        self.patience = patience
        self.best_acc = 0
        self.patience_counter = 0
        self.best_state = None

    def train(self):
        for epoch in range(self.epochs):
            self.model.train()
            correct, total, batch_count = 0, 0, 0
            for images, labels in self.train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                if self.use_amp:
                    with torch.amp.autocast('cuda'):
                        logits = self.model(images)
                        loss = self.criterion(logits, labels)
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    logits = self.model(images)
                    loss = self.criterion(logits, labels)
                    loss.backward()
                    self.optimizer.step()
                _, preds = logits.max(1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                batch_count += 1
                if batch_count % 200 == 0:
                    print(f"    batch {batch_count}, running acc: {100*correct/total:.1f}%")
            self.scheduler.step()
            train_acc = 100.0 * correct / total
            val_acc = self.validate()
            print(f"  Epoch {epoch+1}/{self.epochs}: Train={train_acc:.2f}% Val={val_acc:.2f}%")

            if val_acc > self.best_acc:
                self.best_acc = val_acc
                self.best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                self.patience_counter = 0
                print(f"    >> New best: {val_acc:.2f}%")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"    Early stopping at epoch {epoch+1}")
                    break
        if self.best_state:
            self.model.load_state_dict(self.best_state)

    def validate(self):
        self.model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                logits = self.model(images)
                _, preds = logits.max(1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        return 100.0 * correct / total

    def evaluate(self):
        self.model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                logits = self.model(images)
                _, preds = logits.max(1)
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())
        return np.array(y_true), np.array(y_pred)


class OursTrainer(SimpleTrainer):
    def __init__(self, model, train_loader, val_loader, num_classes, epochs, lr, patience, device):
        super().__init__(model, train_loader, val_loader, epochs, lr, patience, device)
        self.criterion = CombinedLoss(num_classes=num_classes, label_smoothing=0.05)

    def train(self):
        for epoch in range(self.epochs):
            self.model.train()
            correct, total, batch_count = 0, 0, 0
            for images, labels in self.train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                if self.use_amp:
                    with torch.amp.autocast('cuda'):
                        out = self.model(images)
                        losses = self.criterion(out, labels)
                        loss = losses['total']
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    out = self.model(images)
                    losses = self.criterion(out, labels)
                    loss = losses['total']
                    loss.backward()
                    self.optimizer.step()
                _, preds = out['logits'].max(1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                batch_count += 1
                if batch_count % 200 == 0:
                    print(f"    batch {batch_count}, running acc: {100*correct/total:.1f}%")
            self.scheduler.step()
            train_acc = 100.0 * correct / total
            val_acc = self.validate()
            print(f"  Epoch {epoch+1}/{self.epochs}: Train={train_acc:.2f}% Val={val_acc:.2f}%")

            if val_acc > self.best_acc:
                self.best_acc = val_acc
                self.best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                self.patience_counter = 0
                print(f"    >> New best: {val_acc:.2f}%")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"    Early stopping at epoch {epoch+1}")
                    break
        if self.best_state:
            self.model.load_state_dict(self.best_state)

    def validate(self):
        self.model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                out = self.model(images)
                _, preds = out['logits'].max(1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        return 100.0 * correct / total

    def evaluate(self):
        self.model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                out = self.model(images)
                _, preds = out['logits'].max(1)
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())
        return np.array(y_true), np.array(y_pred)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir', default='data/NCT-CRC-HE/NCT-CRC-HE-100K')
    parser.add_argument('--val_dir', default='data/NCT-CRC-HE/CRC-VAL-HE-7K')
    parser.add_argument('--output_dir', default='outputs_nctcrc_full')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--models', nargs='+',
                        default=['resnet50', 'efficientnet_b0', 'densenet121', 'ours'])
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_path = os.path.join(PROJECT_ROOT, args.train_dir)
    val_path = os.path.join(PROJECT_ROOT, args.val_dir)

    train_dataset = MedicalImageDataset(train_path, transform=get_train_transforms((224, 224)))
    val_dataset = MedicalImageDataset(val_path, transform=get_val_transforms((224, 224)))

    classes = train_dataset.classes
    num_classes = len(classes)
    print(f"Train: {len(train_dataset)} images, Val: {len(val_dataset)} images, {num_classes} classes")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    os.makedirs(args.output_dir, exist_ok=True)
    all_results = {}

    for model_name in args.models:
        print(f"\n{'='*60}")
        print(f"  MODEL: {model_name}")
        print(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}")
        print(f"{'='*60}")

        if model_name == 'ours':
            model = create_model(num_classes, model_size='base').to(device)
            trainer = OursTrainer(model, train_loader, val_loader, num_classes,
                                 args.epochs, args.lr, args.patience, device)
        else:
            model = create_baseline_model(model_name, num_classes).to(device)
            trainer = SimpleTrainer(model, train_loader, val_loader,
                                   args.epochs, args.lr, args.patience, device)

        start = time.time()
        trainer.train()
        train_time = time.time() - start

        y_true, y_pred = trainer.evaluate()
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
            'best_val_acc': trainer.best_acc,
            'train_size': len(train_dataset),
            'val_size': len(val_dataset),
        }
        all_results[model_name] = results

        print(f"\n  Accuracy: {acc:.2f}%")
        print(f"  Balanced Accuracy: {bal_acc:.4f}")
        print(f"  F1 Macro: {report['macro avg']['f1-score']:.4f}")
        print(f"  Time: {train_time/60:.1f} min")
        print(classification_report(y_true, y_pred, target_names=classes, digits=4))

        # Save individual result
        with open(os.path.join(args.output_dir, f'{model_name}_results.json'), 'w') as f:
            json.dump(results, f, indent=2)

        del model, trainer
        torch.cuda.empty_cache()
        gc.collect()

    # Save summary
    with open(os.path.join(args.output_dir, 'summary.json'), 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print("  EXTERNAL VALIDATION (Train: 100K, Val: 7K)")
    print(f"{'='*60}")
    print(f"{'Model':<20} {'Acc(%)':>8} {'Bal.Acc':>8} {'F1 Mac':>8} {'Time':>8}")
    print("-" * 55)
    for name, r in all_results.items():
        print(f"{name:<20} {r['accuracy']:>7.2f}% {r['balanced_accuracy']:>8.4f} "
              f"{r['f1_macro']:>8.4f} {r['train_time_min']:>6.1f}m")


if __name__ == '__main__':
    main()
