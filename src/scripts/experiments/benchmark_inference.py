#!/usr/bin/env python
"""
Inference Benchmarking Script
قياس كفاءة الاستدلال

Measures:
  1. Inference time (ms per image)
  2. Throughput (images/sec)
  3. FLOPs (using fvcore or manual estimation)
  4. Peak GPU memory usage
  5. Model size on disk
  6. Comparison across all models (baselines + ours)

Usage:
    python scripts/experiments/benchmark_inference.py
"""

import os
import sys
import json
import argparse
import time
import gc
import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from models.full_model import create_model


def count_parameters(model):
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def estimate_flops(model, input_size=(1, 3, 224, 224), device='cpu'):
    """
    Estimate FLOPs using fvcore if available, otherwise manual estimation.
    """
    try:
        from fvcore.nn import FlopCountAnalysis
        dummy = torch.randn(input_size).to(device)
        model = model.to(device)
        model.eval()

        flops = FlopCountAnalysis(model, dummy)
        total_flops = flops.total()
        return total_flops
    except ImportError:
        # Manual estimation based on parameter count
        # Rough rule: FLOPs ≈ 2 × MACs ≈ 2 × params × input_spatial
        total_params, _ = count_parameters(model)
        estimated_flops = total_params * 2 * (input_size[2] * input_size[3]) / (224 * 224)
        return int(estimated_flops)
    except Exception as e:
        print(f"  FLOPs estimation failed: {e}")
        return -1


def benchmark_inference_time(model, device, batch_sizes=[1, 4, 8, 16],
                              input_size=(3, 224, 224), num_warmup=20, num_runs=100):
    """
    Benchmark inference time with different batch sizes.
    """
    model = model.to(device)
    model.eval()

    results = {}

    for bs in batch_sizes:
        dummy = torch.randn(bs, *input_size).to(device)

        # Warmup
        with torch.no_grad():
            for _ in range(num_warmup):
                _ = model(dummy)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        # Benchmark
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start = time.perf_counter()

                _ = model(dummy)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                end = time.perf_counter()

                times.append((end - start) * 1000)  # ms

        times = np.array(times)
        results[f'batch_{bs}'] = {
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'median_ms': float(np.median(times)),
            'min_ms': float(np.min(times)),
            'max_ms': float(np.max(times)),
            'per_image_ms': float(np.mean(times) / bs),
            'throughput_ips': float(bs / (np.mean(times) / 1000)),
        }

    return results


def benchmark_memory(model, device, batch_size=16, input_size=(3, 224, 224)):
    """Measure peak GPU memory usage during inference."""
    if not torch.cuda.is_available():
        return {'peak_memory_mb': -1, 'allocated_mb': -1}

    model = model.to(device)
    model.eval()

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    dummy = torch.randn(batch_size, *input_size).to(device)

    with torch.no_grad():
        _ = model(dummy)

    torch.cuda.synchronize()

    peak_mem = torch.cuda.max_memory_allocated() / 1e6  # MB
    current_mem = torch.cuda.memory_allocated() / 1e6

    return {
        'peak_memory_mb': float(peak_mem),
        'allocated_mb': float(current_mem),
        'batch_size': batch_size
    }


def get_model_size_mb(model):
    """Get model size in MB (from parameters and buffers, no file I/O)."""
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / 1e6


def benchmark_single_model(model_name, model, device, args):
    """Run full benchmark for a single model."""
    print(f"\n{'=' * 60}")
    print(f"  Benchmarking: {model_name}")
    print(f"{'=' * 60}")

    results = {'model': model_name}

    # 1. Parameter count
    total, trainable = count_parameters(model)
    results['parameters'] = {
        'total': total,
        'trainable': trainable,
        'total_M': round(total / 1e6, 2),
    }
    print(f"  Parameters: {total:,} ({total/1e6:.2f}M)")

    # 2. Model size
    size_mb = get_model_size_mb(model)
    results['model_size_mb'] = round(size_mb, 2)
    print(f"  Model size: {size_mb:.2f} MB")

    # 3. FLOPs
    flops = estimate_flops(model, device=device)
    results['flops'] = flops
    results['gflops'] = round(flops / 1e9, 2) if flops > 0 else -1
    if flops > 0:
        print(f"  FLOPs: {flops/1e9:.2f} GFLOPs")

    # 4. Inference time
    batch_sizes = [1, 4, 8, 16] if args.full_benchmark else [1, 16]
    timing = benchmark_inference_time(
        model, device,
        batch_sizes=batch_sizes,
        num_warmup=args.warmup_runs,
        num_runs=args.num_runs
    )
    results['inference_time'] = timing

    for bs_key, t in timing.items():
        print(f"  {bs_key}: {t['mean_ms']:.2f}ms total, "
              f"{t['per_image_ms']:.2f}ms/image, "
              f"{t['throughput_ips']:.1f} img/s")

    # 5. Memory
    if torch.cuda.is_available():
        memory = benchmark_memory(model, device)
        results['memory'] = memory
        print(f"  Peak GPU memory: {memory['peak_memory_mb']:.1f} MB")

    return results


def parse_args():
    parser = argparse.ArgumentParser(description='Inference Benchmarking')
    parser.add_argument('--output_dir', type=str, default='outputs_benchmark')
    parser.add_argument('--num_runs', type=int, default=100,
                        help='Number of inference runs for timing')
    parser.add_argument('--warmup_runs', type=int, default=20)
    parser.add_argument('--full_benchmark', action='store_true',
                        help='Test all batch sizes (1,4,8,16)')
    parser.add_argument('--models', nargs='+',
                        default=['ours_full', 'resnet50', 'efficientnet_b0',
                                 'densenet121', 'convnext_v2_vanilla'],
                        help='Models to benchmark')
    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

    os.makedirs(args.output_dir, exist_ok=True)

    num_classes = 4  # WSSS4LUAD

    all_results = {}

    for model_name in args.models:
        try:
            # Import baseline creators if needed
            if model_name == 'ours_full':
                model = create_model(num_classes, model_size='base')
            elif model_name == 'resnet50':
                from scripts.experiments.run_baselines import create_resnet50
                model = create_resnet50(num_classes)
            elif model_name == 'efficientnet_b0':
                from scripts.experiments.run_baselines import create_efficientnet_b0
                model = create_efficientnet_b0(num_classes)
            elif model_name == 'densenet121':
                from scripts.experiments.run_baselines import create_densenet121
                model = create_densenet121(num_classes)
            elif model_name == 'convnext_v2_vanilla':
                from scripts.experiments.run_baselines import create_convnext_v2_vanilla
                model = create_convnext_v2_vanilla(num_classes)
            else:
                print(f"Unknown model: {model_name}, skipping")
                continue

            results = benchmark_single_model(model_name, model, device, args)
            all_results[model_name] = results

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        except Exception as e:
            print(f"Error benchmarking {model_name}: {e}")
            import traceback
            traceback.print_exc()

    # Save results
    output_path = os.path.join(args.output_dir, 'benchmark_results.json')
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Print summary table
    print("\n" + "=" * 100)
    print("  INFERENCE BENCHMARK SUMMARY")
    print("=" * 100)
    print(f"{'Model':<25} {'Params(M)':>10} {'Size(MB)':>10} {'GFLOPs':>10} "
          f"{'ms/img(b1)':>12} {'ms/img(b16)':>12} {'img/s(b16)':>12}")
    print("-" * 100)

    for name, res in all_results.items():
        params_m = res['parameters']['total_M']
        size_mb = res['model_size_mb']
        gflops = res.get('gflops', -1)
        ms_b1 = res['inference_time'].get('batch_1', {}).get('per_image_ms', -1)
        ms_b16 = res['inference_time'].get('batch_16', {}).get('per_image_ms', -1)
        ips_b16 = res['inference_time'].get('batch_16', {}).get('throughput_ips', -1)

        marker = " *" if name == 'ours_full' else ""
        print(f"{name:<25} {params_m:>10.2f} {size_mb:>10.2f} {gflops:>10.2f} "
              f"{ms_b1:>12.2f} {ms_b16:>12.2f} {ips_b16:>12.1f}{marker}")

    print("=" * 100)
    print(f"\nResults saved to: {output_path}")


if __name__ == '__main__':
    main()
