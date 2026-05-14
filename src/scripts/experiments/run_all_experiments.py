#!/usr/bin/env python
"""
Unified Experiment Runner
تشغيل جميع التجارب

Runs all experiments in sequence:
  1. Inference Benchmarking (fastest — no training)
  2. Ablation Study
  3. Baseline Comparisons
  4. Class Imbalance Experiments
  5. 5-Fold Cross-Validation (slowest — last)

Usage:
    # Run everything
    python scripts/experiments/run_all_experiments.py --data_dir trainingX

    # Run specific experiments
    python scripts/experiments/run_all_experiments.py --experiments benchmark ablation

    # Quick test (fewer epochs)
    python scripts/experiments/run_all_experiments.py --epochs 10 --quick
"""

import os
import sys
import argparse
import subprocess
import time
import json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))


def run_command(cmd, description):
    """Run a subprocess command with timing."""
    print(f"\n{'#' * 80}")
    print(f"  {description}")
    print(f"  Command: {' '.join(cmd)}")
    print(f"{'#' * 80}\n")

    start = time.time()
    result = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        capture_output=False  # Show output in real-time
    )
    elapsed = time.time() - start

    status = "[OK] SUCCESS" if result.returncode == 0 else "[FAIL] FAILED"
    print(f"\n{status} - {description} ({elapsed/60:.1f} minutes)")

    return result.returncode == 0, elapsed


def parse_args():
    parser = argparse.ArgumentParser(description='Run All Experiments')
    parser.add_argument('--data_dir', type=str, default='trainingX')
    parser.add_argument('--output_root', type=str, default='outputs_experiments')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no_amp', action='store_true')
    parser.add_argument('--quick', action='store_true',
                        help='Quick test mode (10 epochs, 2 folds)')
    parser.add_argument('--experiments', nargs='+',
                        default=['benchmark', 'ablation', 'baselines',
                                 'class_balance', 'kfold'],
                        help='Which experiments to run')
    return parser.parse_args()


def main():
    args = parse_args()

    # Quick mode overrides
    if args.quick:
        args.epochs = 10
        args.patience = 5
        print("⚡ QUICK MODE: 10 epochs, reduced experiments")

    python_exe = sys.executable
    output_root = os.path.join(PROJECT_ROOT, args.output_root)
    os.makedirs(output_root, exist_ok=True)

    # Common args
    common = [
        '--data_dir', args.data_dir,
        '--epochs', str(args.epochs),
        '--batch_size', str(args.batch_size),
        '--lr', str(args.lr),
        '--patience', str(args.patience),
        '--num_workers', str(args.num_workers),
        '--seed', str(args.seed),
    ]
    if args.no_amp:
        common.append('--no_amp')

    # Track results
    experiment_log = []
    total_start = time.time()

    # ============================================================
    # 1. Inference Benchmarking (no training needed)
    # ============================================================
    if 'benchmark' in args.experiments:
        cmd = [
            python_exe, os.path.join(SCRIPTS_DIR, 'benchmark_inference.py'),
            '--output_dir', os.path.join(output_root, 'benchmark'),
            '--num_runs', '50' if args.quick else '100',
        ]
        if args.quick:
            cmd.extend(['--models', 'ours_full', 'resnet50'])
        success, elapsed = run_command(cmd, "INFERENCE BENCHMARKING")
        experiment_log.append(('benchmark', success, elapsed))

    # ============================================================
    # 2. Ablation Study
    # ============================================================
    if 'ablation' in args.experiments:
        ablation_variants = ['full', 'no_cbam', 'no_fusion', 'global_only']
        if not args.quick:
            ablation_variants.extend(['no_spatial', 'no_attention'])

        cmd = [
            python_exe, os.path.join(SCRIPTS_DIR, 'run_ablation.py'),
            '--output_dir', os.path.join(output_root, 'ablation'),
            '--variants'] + ablation_variants + common
        success, elapsed = run_command(cmd, "ABLATION STUDY")
        experiment_log.append(('ablation', success, elapsed))

    # ============================================================
    # 3. Baseline Comparisons
    # ============================================================
    if 'baselines' in args.experiments:
        baseline_models = ['resnet50', 'efficientnet_b0', 'densenet121',
                           'convnext_v2_vanilla', 'ours_full']
        if args.quick:
            baseline_models = ['resnet50', 'ours_full']

        cmd = [
            python_exe, os.path.join(SCRIPTS_DIR, 'run_baselines.py'),
            '--output_dir', os.path.join(output_root, 'baselines'),
            '--models'] + baseline_models + common
        success, elapsed = run_command(cmd, "BASELINE COMPARISONS")
        experiment_log.append(('baselines', success, elapsed))

    # ============================================================
    # 4. Class Imbalance Experiments
    # ============================================================
    if 'class_balance' in args.experiments:
        balance_exps = ['baseline', 'focal_loss', 'weighted_ce',
                        'weighted_sampler', 'focal_plus_sampler']
        if args.quick:
            balance_exps = ['baseline', 'focal_loss', 'weighted_sampler']

        cmd = [
            python_exe, os.path.join(SCRIPTS_DIR, 'run_class_balance.py'),
            '--output_dir', os.path.join(output_root, 'class_balance'),
            '--experiments'] + balance_exps + common
        success, elapsed = run_command(cmd, "CLASS IMBALANCE EXPERIMENTS")
        experiment_log.append(('class_balance', success, elapsed))

    # ============================================================
    # 5. K-Fold Cross-Validation (most time-consuming)
    # ============================================================
    if 'kfold' in args.experiments:
        n_folds = '2' if args.quick else '5'
        cmd = [
            python_exe, os.path.join(SCRIPTS_DIR, 'run_kfold.py'),
            '--output_dir', os.path.join(output_root, 'kfold'),
            '--n_folds', n_folds,
        ] + common
        success, elapsed = run_command(cmd, f"{n_folds}-FOLD CROSS-VALIDATION")
        experiment_log.append(('kfold', success, elapsed))

    # ============================================================
    # Final Summary
    # ============================================================
    total_time = time.time() - total_start

    print("\n" + "=" * 80)
    print("  ALL EXPERIMENTS COMPLETE")
    print("=" * 80)
    print(f"\n{'Experiment':<25} {'Status':<12} {'Time':>15}")
    print("-" * 55)

    for name, success, elapsed in experiment_log:
        status = "✅ Success" if success else "❌ Failed"
        print(f"{name:<25} {status:<12} {elapsed/60:>12.1f} min")

    print("-" * 55)
    print(f"{'TOTAL':<25} {'':12} {total_time/60:>12.1f} min")
    print(f"{'':25} {'':12} ({total_time/3600:>11.1f} hours)")
    print("=" * 80)

    # Save log
    log = {
        'experiments': [
            {'name': n, 'success': s, 'time_minutes': round(t/60, 1)}
            for n, s, t in experiment_log
        ],
        'total_time_minutes': round(total_time / 60, 1),
        'total_time_hours': round(total_time / 3600, 2),
        'args': vars(args),
    }
    log_path = os.path.join(output_root, 'experiment_log.json')
    with open(log_path, 'w') as f:
        json.dump(log, f, indent=2)

    print(f"\nLog saved to: {log_path}")
    print(f"Results in: {output_root}/")
    print(f"  ├── benchmark/")
    print(f"  ├── ablation/")
    print(f"  ├── baselines/")
    print(f"  ├── class_balance/")
    print(f"  └── kfold/")

    # Check for failures
    failures = [n for n, s, _ in experiment_log if not s]
    if failures:
        print(f"\n[WARN] Failed experiments: {failures}")
        sys.exit(1)


if __name__ == '__main__':
    main()
