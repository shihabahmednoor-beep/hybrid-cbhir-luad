#!/usr/bin/env python
"""
Generate new professional academic figures:
1. Training pipeline diagram
2. Results dashboard (comprehensive summary)
3. Datasets overview
4. Performance heatmap
5. Method comparison matrix
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.gridspec import GridSpec

plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 150,
})

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'paper', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# Figure 1: Training Pipeline Diagram
# ============================================================
def fig_training_pipeline():
    """Professional training pipeline flowchart."""
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis('off')

    def box(ax, x, y, w, h, text, color='#E3F2FD', edge='#1976D2', fontsize=10, bold=True):
        rect = FancyBboxPatch((x, y), w, h,
                              boxstyle="round,pad=0.3",
                              facecolor=color, edgecolor=edge, linewidth=2)
        ax.add_patch(rect)
        weight = 'bold' if bold else 'normal'
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=fontsize, fontweight=weight, wrap=True)

    def arrow(ax, x1, y1, x2, y2, color='#333333'):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color=color, lw=2))

    # Stage 1: Input
    box(ax, 2, 35, 14, 8, 'WSSS4LUAD\nDataset\n(10,087 patches)',
        color='#FFF3E0', edge='#F57C00', fontsize=10)

    # Stage 2: Preprocessing
    box(ax, 20, 35, 14, 8, 'Preprocessing\n(Resize, Normalize,\nAugmentation)',
        color='#E8F5E9', edge='#388E3C', fontsize=10)

    # Stage 3: Model components
    box(ax, 38, 40, 14, 6, 'ConvNeXt V2\nBackbone',
        color='#E3F2FD', edge='#1976D2', fontsize=10)
    box(ax, 38, 32, 14, 6, 'CBAM\nAttention',
        color='#F3E5F5', edge='#7B1FA2', fontsize=10)
    box(ax, 38, 24, 14, 6, 'Adaptive\nWeighted Fusion',
        color='#FFEBEE', edge='#C62828', fontsize=10)
    box(ax, 38, 16, 14, 6, 'Hybrid\nRepresentation Head',
        color='#E0F7FA', edge='#00838F', fontsize=10)

    # Stage 4: Outputs
    box(ax, 58, 37, 14, 6, 'Classification\n(4 classes)',
        color='#F1F8E9', edge='#689F38', fontsize=10)
    box(ax, 58, 29, 14, 6, 'Retrieval\n(MAP=0.8323)',
        color='#F1F8E9', edge='#689F38', fontsize=10)
    box(ax, 58, 21, 14, 6, 'Calibration\n(ECE=0.0378)',
        color='#F1F8E9', edge='#689F38', fontsize=10)
    box(ax, 58, 13, 14, 6, 'Grad-CAM\nExplainability',
        color='#F1F8E9', edge='#689F38', fontsize=10)

    # Stage 5: Evaluation
    box(ax, 78, 28, 18, 10,
        'Multi-Criteria\nEvaluation\n(Acc + F1 + MAP + ECE)',
        color='#FFFDE7', edge='#F9A825', fontsize=11)

    # Stage 6: External validation
    box(ax, 78, 13, 18, 10,
        'External Validation\n(NCT-CRC-HE-100K\n→ CRC-VAL-HE-7K)',
        color='#FCE4EC', edge='#C2185B', fontsize=10)

    # Arrows from input to preprocessing
    arrow(ax, 16, 39, 20, 39)
    # Preprocessing to components
    arrow(ax, 34, 39, 38, 43)
    arrow(ax, 34, 39, 38, 35)
    arrow(ax, 34, 39, 38, 27)
    arrow(ax, 34, 39, 38, 19)
    # Components to outputs
    arrow(ax, 52, 40, 58, 40)
    arrow(ax, 52, 35, 58, 32)
    arrow(ax, 52, 27, 58, 24)
    arrow(ax, 52, 19, 58, 16)
    # Outputs to evaluation
    arrow(ax, 72, 40, 78, 35)
    arrow(ax, 72, 32, 78, 32)
    arrow(ax, 72, 24, 78, 30)
    arrow(ax, 72, 16, 78, 18)

    # Stage labels
    ax.text(9, 46, 'Stage 1: Input', ha='center', fontsize=11, fontweight='bold', color='#F57C00')
    ax.text(27, 46, 'Stage 2: Preprocess', ha='center', fontsize=11, fontweight='bold', color='#388E3C')
    ax.text(45, 48, 'Stage 3: Proposed Architecture', ha='center', fontsize=11, fontweight='bold', color='#1976D2')
    ax.text(65, 46, 'Stage 4: Outputs', ha='center', fontsize=11, fontweight='bold', color='#689F38')
    ax.text(87, 40, 'Stage 5:', ha='center', fontsize=11, fontweight='bold', color='#F9A825')
    ax.text(87, 25, 'Stage 6:', ha='center', fontsize=11, fontweight='bold', color='#C2185B')

    ax.set_title('End-to-End Training and Evaluation Pipeline',
                 fontsize=14, fontweight='bold', pad=20)

    fig.savefig(os.path.join(OUT_DIR, 'training_pipeline.pdf'), bbox_inches='tight')
    plt.close()
    print("[OK] training_pipeline.pdf")


# ============================================================
# Figure 2: Results Dashboard (Professional Grid Summary)
# ============================================================
def fig_results_dashboard():
    """Comprehensive results dashboard showing all key metrics."""
    fig = plt.figure(figsize=(15, 10))
    gs = GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35,
                  top=0.93, bottom=0.08, left=0.06, right=0.97)

    # Title
    fig.suptitle('Comprehensive Performance Dashboard — Proposed System',
                 fontsize=16, fontweight='bold', y=0.98)

    # ---- Top Row ----
    # Classification Accuracy
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.bar(['Top-1', 'Top-3'], [85.03, 99.60],
            color=['#1976D2', '#64B5F6'], edgecolor='white', linewidth=1.5)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Classification Accuracy', fontweight='bold')
    for i, v in enumerate([85.03, 99.60]):
        ax1.text(i, v + 1.5, f'{v}%', ha='center', fontweight='bold', fontsize=10)
    ax1.grid(axis='y', alpha=0.3)

    # F1 Score
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.bar(['Macro F1', 'Weighted F1', 'Bal. Acc.'],
            [0.8077, 0.8503, 0.8055],
            color=['#388E3C', '#66BB6A', '#A5D6A7'], edgecolor='white', linewidth=1.5)
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel('Score')
    ax2.set_title('F1 & Balanced Accuracy', fontweight='bold')
    for i, v in enumerate([0.8077, 0.8503, 0.8055]):
        ax2.text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold', fontsize=9)
    ax2.grid(axis='y', alpha=0.3)

    # Retrieval
    ax3 = fig.add_subplot(gs[0, 2])
    metrics = ['MAP', 'MRR', 'P@5', 'R@10']
    values = [0.8323, 0.8784, 0.8412, 0.8150]
    ax3.bar(metrics, values,
            color=['#F57C00', '#FB8C00', '#FFA726', '#FFB74D'],
            edgecolor='white', linewidth=1.5)
    ax3.set_ylim(0, 1.0)
    ax3.set_ylabel('Score')
    ax3.set_title('Retrieval Performance', fontweight='bold')
    for i, v in enumerate(values):
        ax3.text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold', fontsize=9)
    ax3.grid(axis='y', alpha=0.3)

    # Calibration
    ax4 = fig.add_subplot(gs[0, 3])
    cal_metrics = ['ECE', "Cohen's κ"]
    cal_values = [0.0378, 0.7689]
    colors_cal = ['#7B1FA2', '#AB47BC']
    bars = ax4.bar(cal_metrics, cal_values, color=colors_cal,
                   edgecolor='white', linewidth=1.5)
    ax4.set_ylim(0, 1.0)
    ax4.set_ylabel('Value')
    ax4.set_title('Calibration & Agreement', fontweight='bold')
    for i, v in enumerate(cal_values):
        ax4.text(i, v + 0.02, f'{v:.4f}' if i == 0 else f'{v:.4f}',
                 ha='center', fontweight='bold', fontsize=9)
    ax4.grid(axis='y', alpha=0.3)

    # ---- Middle Row ----
    # Model Comparison: Accuracy
    ax5 = fig.add_subplot(gs[1, :2])
    models_short = ['ResNet-50', 'EffNet-B0', 'DenseNet-121', 'ConvV2', 'Ours']
    acc_in = [90.18, 91.18, 91.03, 85.28, 85.03]
    acc_ext = [95.24, 96.95, 94.97, 0, 85.79]
    x = np.arange(len(models_short))
    w = 0.35
    ax5.bar(x - w/2, acc_in, w, label='WSSS4LUAD (in-domain)',
            color='#1976D2', edgecolor='white')
    ax5.bar(x + w/2, acc_ext, w, label='NCT-CRC 7K (external)',
            color='#F57C00', edgecolor='white')
    for i, v in enumerate(acc_in):
        ax5.text(i - w/2, v + 0.5, f'{v:.1f}', ha='center', fontsize=8, fontweight='bold')
    for i, v in enumerate(acc_ext):
        if v > 0:
            ax5.text(i + w/2, v + 0.5, f'{v:.1f}', ha='center', fontsize=8, fontweight='bold')
        else:
            ax5.text(i + w/2, 2, 'N/A', ha='center', fontsize=8, color='gray')
    ax5.set_xticks(x)
    ax5.set_xticklabels(models_short, rotation=15, ha='right')
    ax5.set_ylabel('Accuracy (%)')
    ax5.set_title('Accuracy Comparison Across Datasets', fontweight='bold')
    ax5.set_ylim(0, 105)
    ax5.legend(loc='lower right')
    ax5.grid(axis='y', alpha=0.3)

    # Efficiency
    ax6 = fig.add_subplot(gs[1, 2:])
    params = [24.56, 4.67, 7.48, 8.82, 287.96]
    throughput = [66.0, 173.7, 64.8, 110.7, 68.2]
    colors_eff = ['#4C72B0', '#55A868', '#C44E52', '#8172B2', '#E8700A']
    scatter = ax6.scatter(params, throughput, s=[200]*5, c=colors_eff,
                          edgecolors='white', linewidths=2, alpha=0.8, zorder=5)
    for i, m in enumerate(models_short):
        offset_x = 5 if params[i] < 150 else -50
        offset_y = 4 if i != 4 else -10
        ax6.annotate(m, (params[i], throughput[i]),
                     xytext=(params[i] + offset_x, throughput[i] + offset_y),
                     fontsize=9, fontweight='bold')
    ax6.set_xlabel('Parameters (M)')
    ax6.set_ylabel('Throughput (img/s)')
    ax6.set_title('Efficiency Trade-off', fontweight='bold')
    ax6.set_xscale('log')
    ax6.grid(True, alpha=0.3)

    # ---- Bottom Row ----
    # Class Balancing Result
    ax7 = fig.add_subplot(gs[2, 0])
    stages = ['Baseline\nCE', 'Focal +\nSampler']
    tumor_recall = [52.17, 56.09]
    overall_acc = [85.03, 76.05]
    x_s = np.arange(len(stages))
    w = 0.35
    ax7.bar(x_s - w/2, tumor_recall, w, label='Tumor Recall',
            color='#C62828', edgecolor='white')
    ax7.bar(x_s + w/2, overall_acc, w, label='Overall Acc',
            color='#1976D2', edgecolor='white')
    for i, v in enumerate(tumor_recall):
        ax7.text(i - w/2, v + 1, f'{v:.1f}%', ha='center', fontsize=8, fontweight='bold')
    for i, v in enumerate(overall_acc):
        ax7.text(i + w/2, v + 1, f'{v:.1f}%', ha='center', fontsize=8, fontweight='bold')
    ax7.set_xticks(x_s)
    ax7.set_xticklabels(stages)
    ax7.set_ylabel('Percentage (%)')
    ax7.set_title('Class Balancing Effect', fontweight='bold', fontsize=11)
    ax7.set_ylim(0, 100)
    ax7.legend(loc='upper right', fontsize=8)
    ax7.grid(axis='y', alpha=0.3)

    # K-Fold Stability
    ax8 = fig.add_subplot(gs[2, 1])
    folds = [1, 2, 3, 4, 5]
    fold_acc = [82.65, 83.78, 83.91, 82.56, 83.85]
    ax8.plot(folds, fold_acc, 'o-', color='#E8700A',
             markersize=10, linewidth=2.5, markeredgecolor='white', markeredgewidth=2)
    ax8.axhline(y=83.35, color='#1976D2', linestyle='--', linewidth=2,
                label=f'Mean = 83.35%')
    ax8.fill_between(folds, 82.42, 84.28, alpha=0.2, color='#1976D2',
                     label='±σ = 0.93%')
    for i, v in enumerate(fold_acc):
        ax8.text(folds[i], v + 0.3, f'{v:.2f}%', ha='center', fontsize=8, fontweight='bold')
    ax8.set_xlabel('Fold')
    ax8.set_ylabel('Accuracy (%)')
    ax8.set_title('5-Fold Cross-Validation', fontweight='bold', fontsize=11)
    ax8.set_ylim(81, 85.5)
    ax8.set_xticks(folds)
    ax8.legend(loc='lower right', fontsize=8)
    ax8.grid(True, alpha=0.3)

    # Ablation Impact
    ax9 = fig.add_subplot(gs[2, 2])
    components = ['Full\nModel', '− Attn.\nBranch', '− Adaptive\nFusion', '− CBAM']
    ablation_acc = [85.03, 82.90, 83.69, 84.09]
    deltas = [0, -2.13, -1.34, -0.94]
    colors_ab = ['#E8700A', '#C62828', '#F57C00', '#FF9800']
    bars = ax9.bar(components, ablation_acc, color=colors_ab, edgecolor='white', linewidth=1.5)
    for i, (bar, v, d) in enumerate(zip(bars, ablation_acc, deltas)):
        ax9.text(bar.get_x() + bar.get_width()/2, v + 0.2, f'{v:.2f}%',
                 ha='center', fontsize=8, fontweight='bold')
        if d != 0:
            ax9.text(bar.get_x() + bar.get_width()/2, v - 1.8,
                     f'Δ {d:.2f}', ha='center', fontsize=8,
                     fontweight='bold', color='#C62828')
    ax9.set_ylabel('Accuracy (%)')
    ax9.set_title('Ablation Study', fontweight='bold', fontsize=11)
    ax9.set_ylim(80, 87)
    ax9.grid(axis='y', alpha=0.3)

    # Summary scorecard
    ax10 = fig.add_subplot(gs[2, 3])
    ax10.axis('off')
    summary_text = (
        'Key Results Summary\n'
        '─────────────────\n\n'
        'Accuracy:      85.03 %\n'
        'F1 Macro:      0.8077\n'
        '5-Fold CV:     83.35 ± 0.93\n'
        'MAP (Ret.):    0.8323\n'
        'ECE:           0.0378\n'
        'Params:        287.96 M\n'
        'FLOPs:         1.78 G\n'
        'Throughput:    68.2 img/s\n\n'
        'Capabilities: 9/9'
    )
    ax10.text(0.05, 0.95, summary_text, transform=ax10.transAxes,
              fontsize=11, verticalalignment='top', family='monospace',
              bbox=dict(boxstyle='round,pad=0.7', facecolor='#FFF3E0',
                        edgecolor='#E8700A', linewidth=2))

    fig.savefig(os.path.join(OUT_DIR, 'results_dashboard.pdf'), bbox_inches='tight')
    plt.close()
    print("[OK] results_dashboard.pdf")


# ============================================================
# Figure 3: Datasets Overview
# ============================================================
def fig_datasets_overview():
    """Visual comparison of the two datasets used."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.subplots_adjust(hspace=0.45, wspace=0.3, top=0.92, bottom=0.08)
    fig.suptitle('Datasets Used in Our Study', fontsize=15, fontweight='bold', y=0.97)

    # WSSS4LUAD class distribution
    ax = axes[0, 0]
    wsss_classes = ['Normal', 'Stroma', 'Tumor', 'Tumor+\nStroma']
    wsss_counts = [3615, 2996, 828, 2648]
    colors_wsss = ['#4CAF50', '#FF9800', '#F44336', '#9C27B0']
    bars = ax.bar(wsss_classes, wsss_counts, color=colors_wsss, edgecolor='white', linewidth=1.5)
    for bar, count in zip(bars, wsss_counts):
        pct = 100 * count / sum(wsss_counts)
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 80,
                f'{count}\n({pct:.1f}%)', ha='center', fontsize=9, fontweight='bold')
    ax.set_ylabel('Number of Patches')
    ax.set_title('(a) WSSS4LUAD — Training Distribution (Lung, 4 classes)',
                 fontweight='bold')
    ax.set_ylim(0, 4500)
    ax.grid(axis='y', alpha=0.3)

    # NCT-CRC class distribution
    ax = axes[0, 1]
    crc_classes = ['ADI', 'BACK', 'DEB', 'LYM', 'MUC', 'MUS', 'NORM', 'STR', 'TUM']
    crc_train = [10407, 10566, 11512, 11557, 8896, 13536, 8763, 10446, 14317]
    ax.bar(crc_classes, crc_train, color='#1976D2', edgecolor='white', linewidth=1.5)
    for i, count in enumerate(crc_train):
        ax.text(i, count + 200, f'{count}', ha='center', fontsize=8, fontweight='bold')
    ax.set_ylabel('Number of Patches')
    ax.set_title('(b) NCT-CRC-HE-100K — External Training (Colon, 9 classes)',
                 fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.tick_params(axis='x', rotation=0)

    # Pie chart: Dataset sizes
    ax = axes[1, 0]
    sizes = [10087, 100000, 7180]
    labels = ['WSSS4LUAD\n(In-domain train+val)\n10,087',
              'NCT-CRC-HE-100K\n(External train)\n100,000',
              'CRC-VAL-HE-7K\n(External val)\n7,180']
    colors_pie = ['#4CAF50', '#1976D2', '#F57C00']
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors_pie,
                                       autopct='%1.1f%%', startangle=90,
                                       textprops={'fontsize': 10, 'fontweight': 'bold'},
                                       pctdistance=0.75, labeldistance=1.15)
    for at in autotexts:
        at.set_color('white')
        at.set_fontsize(11)
    ax.set_title('(c) Dataset Size Distribution', fontweight='bold')

    # Summary table
    ax = axes[1, 1]
    ax.axis('off')
    table_data = [
        ['Property', 'WSSS4LUAD', 'NCT-CRC-HE'],
        ['Organ', 'Lung', 'Colon'],
        ['Classes', '4', '9'],
        ['Train Size', '7,063', '100,000'],
        ['Val Size', '3,024', '7,180'],
        ['Patch Size', '224×224', '224×224'],
        ['Staining', 'H&E', 'H&E'],
        ['Usage', 'Main', 'External'],
        ['Task', 'Classification', 'Classification'],
    ]
    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                     colWidths=[0.35, 0.3, 0.3])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)

    # Style header row
    for i in range(3):
        cell = table[(0, i)]
        cell.set_facecolor('#1976D2')
        cell.set_text_props(color='white', weight='bold')

    # Alternate row colors
    for row in range(1, len(table_data)):
        for col in range(3):
            cell = table[(row, col)]
            cell.set_facecolor('#F5F5F5' if row % 2 == 0 else 'white')
            if col == 0:
                cell.set_text_props(weight='bold')

    ax.set_title('(d) Dataset Comparison Summary', fontweight='bold', pad=5)

    fig.savefig(os.path.join(OUT_DIR, 'datasets_overview.pdf'), bbox_inches='tight')
    plt.close()
    print("[OK] datasets_overview.pdf")


# ============================================================
# Figure 4: Performance Heatmap (Multi-Method × Multi-Metric)
# ============================================================
def fig_performance_heatmap():
    """Comprehensive heatmap showing all methods across all metrics."""
    fig, ax = plt.subplots(figsize=(12, 6))

    methods = ['ResNet-50', 'EfficientNet-B0', 'DenseNet-121', 'ConvNeXt-V2', 'Ours']
    metrics = ['Accuracy\n(WSSS4LUAD)', 'F1 Macro', 'Bal. Accuracy',
               'External Acc.\n(NCT-CRC 7K)', 'Retrieval MAP',
               'ECE (lower\nis better)', 'Throughput\n(img/s)']

    # Data matrix (normalized 0-1 for visualization, with raw values for display)
    raw_values = np.array([
        [90.18, 0.8732, 0.8873, 95.24, 0.0, 0.0, 66.0],
        [91.18, 0.8924, 0.8975, 96.95, 0.0, 0.0, 173.7],
        [91.03, 0.8896, 0.8956, 94.97, 0.0, 0.0, 64.8],
        [85.28, 0.8020, 0.8035, 0.0, 0.0, 0.0, 110.7],
        [85.03, 0.8077, 0.8055, 85.79, 0.8323, 0.0378, 68.2],
    ])

    # Normalize for color mapping (higher=better, invert ECE)
    norm_matrix = np.zeros_like(raw_values)
    for col in range(raw_values.shape[1]):
        col_data = raw_values[:, col]
        valid_mask = col_data > 0
        if valid_mask.sum() < 2:
            norm_matrix[:, col] = 0
            continue
        col_min = col_data[valid_mask].min()
        col_max = col_data[valid_mask].max()
        if col_max > col_min:
            if col == 5:  # ECE: lower is better
                norm_matrix[:, col] = np.where(valid_mask, 1 - (col_data - col_min) / (col_max - col_min), 0)
            else:
                norm_matrix[:, col] = np.where(valid_mask, (col_data - col_min) / (col_max - col_min), 0)

    im = ax.imshow(norm_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(metrics, fontsize=10, fontweight='bold')
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels(methods, fontsize=11, fontweight='bold')

    # Annotate with raw values
    for i in range(len(methods)):
        for j in range(len(metrics)):
            val = raw_values[i, j]
            if val == 0:
                text = 'N/A'
                color = '#888888'
            elif j == 0 or j == 3:  # Percentages
                text = f'{val:.2f}%'
                color = 'black' if norm_matrix[i, j] > 0.3 else 'white'
            elif j == 6:  # Throughput
                text = f'{val:.1f}'
                color = 'black' if norm_matrix[i, j] > 0.3 else 'white'
            else:  # Scores
                text = f'{val:.4f}'
                color = 'black' if norm_matrix[i, j] > 0.3 else 'white'
            ax.text(j, i, text, ha='center', va='center',
                    fontsize=10, fontweight='bold', color=color)

    # Highlight "Ours" row
    rect = plt.Rectangle((-0.5, 3.5), len(metrics), 1, linewidth=3,
                          edgecolor='#E8700A', facecolor='none', zorder=10)
    ax.add_patch(rect)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Normalized Performance (1=Best)', fontsize=10, fontweight='bold')

    ax.set_title('Performance Heatmap Across All Methods and Metrics',
                 fontsize=13, fontweight='bold', pad=15)

    fig.subplots_adjust(left=0.14, right=0.95, top=0.88, bottom=0.20)
    fig.savefig(os.path.join(OUT_DIR, 'performance_heatmap.pdf'), bbox_inches='tight')
    plt.close()
    print("[OK] performance_heatmap.pdf")


if __name__ == '__main__':
    print("Generating professional academic figures...")
    fig_training_pipeline()
    fig_results_dashboard()
    fig_datasets_overview()
    fig_performance_heatmap()
    print("\nAll professional figures generated successfully!")
