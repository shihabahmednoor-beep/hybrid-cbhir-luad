#!/usr/bin/env python
"""
Class Imbalance - Resumable single-epoch training.
Runs N epochs, saves checkpoint, exits. Can be called repeatedly to complete training.
"""
import os, sys, json, argparse, time, gc, numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from data.dataset import MedicalImageDataset
from data.transforms import get_train_transforms, get_val_transforms
from data.dataloader import TransformSubset
from training.losses import FocalLoss
from training.metrics import compute_metrics
from models.full_model import create_model


def create_weighted_sampler(dataset, indices):
    labels = np.array([dataset.samples[i][1] for i in indices])
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    sample_weights = torch.from_numpy(class_weights[labels]).double()
    return WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)


class BalancedCombinedLoss(nn.Module):
    def __init__(self, loss_fn):
        super().__init__()
        self.loss_fn = loss_fn
    def forward(self, outputs, targets, triplet_data=None):
        cls_loss = self.loss_fn(outputs['logits'], targets)
        return {'classification': cls_loss, 'total': cls_loss}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='trainingX')
    parser.add_argument('--output_dir', default='outputs_class_balance/balance_focal_plus_sampler')
    parser.add_argument('--epochs_per_run', type=int, default=3)
    parser.add_argument('--max_epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--evaluate_only', action='store_true')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load dataset
    data_dir = os.path.join(PROJECT_ROOT, args.data_dir)
    full_dataset = MedicalImageDataset(data_dir, transform=None)
    num_classes = len(full_dataset.classes)

    # Consistent split
    total = len(full_dataset)
    val_size = int(total * 0.2)
    train_size = total - val_size
    g = torch.Generator().manual_seed(args.seed)
    all_indices = torch.randperm(total, generator=g).numpy()
    train_indices = all_indices[:train_size]
    val_indices = all_indices[train_size:]

    # Transforms & loaders
    train_dataset = TransformSubset(Subset(full_dataset, train_indices.tolist()), get_train_transforms((224, 224)))
    val_dataset = TransformSubset(Subset(full_dataset, val_indices.tolist()), get_val_transforms((224, 224)))

    sampler = create_weighted_sampler(full_dataset, train_indices)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # Checkpoint paths
    ckpt_dir = os.path.join(args.output_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    best_path = os.path.join(ckpt_dir, 'best_model.pth')
    state_path = os.path.join(ckpt_dir, 'train_state.json')

    # Load training state
    state = {'epoch': 0, 'best_val_acc': 0.0, 'patience_counter': 0, 'done': False}
    if os.path.exists(state_path):
        with open(state_path) as f:
            state = json.load(f)

    if state['done']:
        print(f"Training already complete at epoch {state['epoch']}. Best acc: {state['best_val_acc']:.2f}%")
        if not args.evaluate_only:
            print("Use --evaluate_only to re-evaluate.")
            return

    if args.evaluate_only:
        # Just evaluate best model
        model = create_model(num_classes, model_size='base').to(device)
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        _evaluate_and_save(model, val_loader, num_classes, device, args.output_dir, state)
        return

    # Create model
    model = create_model(num_classes, model_size='base').to(device)
    criterion = BalancedCombinedLoss(FocalLoss(gamma=2.0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda')

    # Resume from checkpoint
    if os.path.exists(best_path) and state['epoch'] > 0:
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        if 'optimizer_state_dict' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        print(f"Resumed from epoch {state['epoch']}, best_acc={state['best_val_acc']:.2f}%")

    start_epoch = state['epoch']
    end_epoch = min(start_epoch + args.epochs_per_run, args.max_epochs)
    best_val_acc = state['best_val_acc']
    patience_counter = state['patience_counter']

    print(f"Training epochs {start_epoch+1} to {end_epoch} (patience: {patience_counter}/{args.patience})")

    for epoch in range(start_epoch, end_epoch):
        # Train
        model.train()
        total_loss, correct, total = 0, 0, 0
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss_dict = criterion(outputs, labels)
                loss = loss_dict['total']
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            preds = outputs['logits'].argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if (batch_idx + 1) % 100 == 0:
                print(f"  Epoch {epoch+1}, batch {batch_idx+1}/{len(train_loader)}, loss={loss.item():.4f}")

        train_acc = 100.0 * correct / total
        train_loss = total_loss / len(train_loader)

        # Validate
        model.eval()
        val_correct, val_total, val_loss_sum = 0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss_dict = criterion(outputs, labels)
                preds = outputs['logits'].argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                val_loss_sum += loss_dict['total'].item()

        val_acc = 100.0 * val_correct / val_total
        val_loss = val_loss_sum / len(val_loader)

        print(f"Epoch {epoch+1}/{args.max_epochs}: train_loss={train_loss:.4f}, train_acc={train_acc:.1f}%, val_loss={val_loss:.4f}, val_acc={val_acc:.2f}%")

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch + 1,
                'val_acc': val_acc,
            }, best_path)
            print(f"  >> New best model! ({val_acc:.2f}%)")
        else:
            patience_counter += 1
            print(f"  No improvement. Patience: {patience_counter}/{args.patience}")

        # Save state
        state = {
            'epoch': epoch + 1,
            'best_val_acc': best_val_acc,
            'patience_counter': patience_counter,
            'done': patience_counter >= args.patience or (epoch + 1) >= args.max_epochs
        }
        with open(state_path, 'w') as f:
            json.dump(state, f)

        if patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch+1}!")
            state['done'] = True
            with open(state_path, 'w') as f:
                json.dump(state, f)
            break

    print(f"\nRun complete. Trained epochs {start_epoch+1}-{epoch+1}. Best acc: {best_val_acc:.2f}%")

    if state['done']:
        print("Training finished! Running final evaluation...")
        model_eval = create_model(num_classes, model_size='base').to(device)
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model_eval.load_state_dict(ckpt['model_state_dict'])
        _evaluate_and_save(model_eval, val_loader, num_classes, device, args.output_dir, state)


def _evaluate_and_save(model, val_loader, num_classes, device, output_dir, state):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            with torch.amp.autocast('cuda'):
                outputs = model(images)
            preds = outputs['logits'].argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    metrics = compute_metrics(all_preds, all_labels, num_classes)

    results = {
        'experiment': 'focal_plus_sampler',
        'description': 'Focal Loss (gamma=2.0) + Weighted Random Sampler',
        'best_val_acc': state['best_val_acc'],
        'epochs_trained': state['epoch'],
        'metrics': {},
        'per_class': {},
    }
    for key in ['accuracy', 'f1_macro', 'f1_weighted', 'precision_macro', 'recall_macro', 'kappa', 'mcc', 'balanced_accuracy']:
        if key in metrics:
            results['metrics'][key] = float(metrics[key])
    for key, val in metrics.items():
        if key.startswith(('f1_label_', 'recall_label_', 'precision_label_')):
            results['per_class'][key] = float(val)

    results_path = os.path.join(output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nFinal Results:")
    print(f"  Accuracy: {state['best_val_acc']:.2f}%")
    print(f"  F1 Macro: {results['metrics'].get('f1_macro', 0):.4f}")
    print(f"  Balanced Accuracy: {results['metrics'].get('balanced_accuracy', 0):.4f}")
    print(f"  Saved to: {results_path}")


if __name__ == '__main__':
    main()
