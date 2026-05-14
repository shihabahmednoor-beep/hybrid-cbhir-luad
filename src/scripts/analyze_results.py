"""
Results Analysis Script
سكريبت تحليل النتائج

Comprehensive analysis and visualization of training results.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from visualization import (
    TrainingVisualizer,
    MetricsVisualizer,
    ComparisonVisualizer,
    ReportGenerator
)
from training import (
    compute_advanced_metrics,
    compute_eta_metrics,
    MetricsComparator
)


def load_checkpoint(checkpoint_path: str) -> dict:
    """Load training checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    return checkpoint


def analyze_single_experiment(
    checkpoint_path: str,
    output_dir: str,
    class_names: list = None
) -> dict:
    """
    Analyze a single experiment.

    Args:
        checkpoint_path: Path to model checkpoint
        output_dir: Output directory for plots and reports
        class_names: Names of classes

    Returns:
        Dictionary with all metrics and paths
    """
    print(f"\n{'='*60}")
    print("Analyzing Experiment")
    print(f"{'='*60}")

    # Load checkpoint
    print(f"Loading: {checkpoint_path}")
    checkpoint = load_checkpoint(checkpoint_path)

    history = checkpoint.get('history', {})
    config = {
        'model_size': checkpoint.get('model_size', 'unknown'),
        'num_classes': checkpoint.get('num_classes', 5),
        'best_val_acc': checkpoint.get('best_val_acc', 0),
        'classes': checkpoint.get('classes', [])
    }

    if class_names is None:
        class_names = checkpoint.get('classes', [f'Class_{i}' for i in range(config['num_classes'])])

    # Create visualizers
    training_viz = TrainingVisualizer(output_dir)
    metrics_viz = MetricsVisualizer(output_dir, class_names)
    report_gen = ReportGenerator(output_dir, "Medical Image Analysis")

    # Generate training plots
    print("\nGenerating training plots...")
    training_plots = training_viz.plot_all(history)

    # Prepare metrics
    metrics = {
        'accuracy': history.get('val_acc', [0])[-1] / 100 if history.get('val_acc') else 0,
        'best_accuracy': max(history.get('val_acc', [0])) / 100,
        'final_train_acc': history.get('train_acc', [0])[-1] / 100 if history.get('train_acc') else 0,
        'final_val_loss': history.get('val_loss', [0])[-1] if history.get('val_loss') else 0,
        'total_epochs': len(history.get('train_loss', [])),
    }

    # Add eta metrics if available
    if 'eta_p' in history:
        metrics['eta_p'] = history['eta_p'][-1] if history['eta_p'] else 0
        metrics['eta_w'] = history['eta_w'][-1] if history['eta_w'] else 0
        metrics['eta_tot'] = history['eta_tot'][-1] if history['eta_tot'] else 0

    # Generate reports
    print("\nGenerating reports...")
    all_plots = {**training_plots}

    report_paths = report_gen.generate_all_reports(
        history=history,
        metrics=metrics,
        config=config,
        plots=all_plots,
        class_names=class_names
    )

    print(f"\nAnalysis complete!")
    print(f"Output directory: {output_dir}")

    return {
        'metrics': metrics,
        'plots': all_plots,
        'reports': report_paths
    }


def compare_experiments(
    checkpoint_paths: list,
    experiment_names: list,
    output_dir: str
) -> dict:
    """
    Compare multiple experiments.

    Args:
        checkpoint_paths: List of checkpoint paths
        experiment_names: Names for each experiment
        output_dir: Output directory

    Returns:
        Comparison results
    """
    print(f"\n{'='*60}")
    print("Comparing Experiments")
    print(f"{'='*60}")

    comparison_viz = ComparisonVisualizer(output_dir)
    results = {}
    histories = {}

    for path, name in zip(checkpoint_paths, experiment_names):
        print(f"Loading: {name}")
        checkpoint = load_checkpoint(path)
        history = checkpoint.get('history', {})

        results[name] = {
            'accuracy': max(history.get('val_acc', [0])) / 100,
            'final_val_acc': history.get('val_acc', [0])[-1] / 100 if history.get('val_acc') else 0,
            'min_val_loss': min(history.get('val_loss', [float('inf')])),
            'epochs': len(history.get('train_loss', []))
        }

        if 'eta_p' in history:
            results[name]['eta_p'] = history['eta_p'][-1] if history['eta_p'] else 0
            results[name]['eta_w'] = history['eta_w'][-1] if history['eta_w'] else 0
            results[name]['eta_tot'] = history['eta_tot'][-1] if history['eta_tot'] else 0

        histories[name] = history

    # Generate comparison plots
    print("\nGenerating comparison plots...")

    plots = {}

    # Model comparison
    plots['model_comparison'] = comparison_viz.plot_model_comparison(
        results, metric='accuracy', title='Accuracy Comparison'
    )

    # Convergence comparison
    plots['convergence'] = comparison_viz.plot_convergence_comparison(
        histories, metric='val_acc', title='Validation Accuracy Convergence'
    )

    # Eta comparison if available
    if all('eta_tot' in results[name] for name in experiment_names):
        plots['eta_comparison'] = comparison_viz.plot_eta_comparison(
            results, title='η Metrics Comparison'
        )

    # Multi-metric comparison
    available_metrics = ['accuracy', 'final_val_acc']
    if all('eta_tot' in results[name] for name in experiment_names):
        available_metrics.extend(['eta_p', 'eta_w', 'eta_tot'])

    plots['multi_metric'] = comparison_viz.plot_multi_metric_comparison(
        results, available_metrics, title='Multi-Metric Comparison'
    )

    # Generate comparison report
    report_path = comparison_viz.generate_comparison_report(results)
    plots['report'] = report_path

    print(f"\nComparison complete!")
    print(f"Output directory: {output_dir}")

    return {
        'results': results,
        'plots': plots
    }


def main():
    parser = argparse.ArgumentParser(description='Analyze Training Results')
    parser.add_argument('--checkpoint', type=str, help='Path to single checkpoint')
    parser.add_argument('--checkpoints', type=str, nargs='+', help='Paths to multiple checkpoints for comparison')
    parser.add_argument('--names', type=str, nargs='+', help='Names for experiments (for comparison)')
    parser.add_argument('--output_dir', type=str, default='./analysis_output', help='Output directory')
    parser.add_argument('--classes', type=str, nargs='+', help='Class names')

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.checkpoint:
        # Single experiment analysis
        analyze_single_experiment(
            args.checkpoint,
            args.output_dir,
            args.classes
        )
    elif args.checkpoints:
        # Multiple experiment comparison
        names = args.names or [f'Experiment_{i}' for i in range(len(args.checkpoints))]
        compare_experiments(
            args.checkpoints,
            names,
            args.output_dir
        )
    else:
        # Default: analyze all checkpoints in outputs folder
        outputs_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'outputs')
        checkpoints_dir = os.path.join(outputs_dir, 'checkpoints')

        if os.path.exists(checkpoints_dir):
            best_model = os.path.join(checkpoints_dir, 'best_model.pth')
            if os.path.exists(best_model):
                analyze_single_experiment(
                    best_model,
                    args.output_dir,
                    args.classes
                )
            else:
                print(f"No checkpoint found at: {best_model}")
        else:
            print(f"Checkpoints directory not found: {checkpoints_dir}")
            print("Usage:")
            print("  python analyze_results.py --checkpoint path/to/checkpoint.pth")
            print("  python analyze_results.py --checkpoints exp1.pth exp2.pth --names Exp1 Exp2")


if __name__ == '__main__':
    main()
