from __future__ import annotations
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
TASK_MAP = {'WHU-Hi-HanChuan-2 / Cowpea': 'Cowpea', 'Pavia University-2': 'Pavia-2', 'Pavia University-8': 'Pavia-8', 'WHU-Hi-HanChuan-14 / Road': 'Road', 'Indian Pines-2': 'Indian Pines-2', 'WHU-Hi-HanChuan-1 / Strawberry': 'Strawberry', 'WHU-Hi-HanChuan-16 / Water': 'Water', 'WHU-Hi-HongHu-6 / Rape': 'Rape'}
TASK_ORDER = {'paper': ['Cowpea', 'Pavia-2', 'Pavia-8', 'Road', 'Indian Pines-2'], 'supplied': ['Road', 'Strawberry', 'Pavia-8', 'Indian Pines-2', 'Water', 'Rape']}
VARIANT_LABEL = {'full': 'Full PULSE', 'without_hard_negative_ranking': 'Hard-negative ranking', 'without_lower_tail_coverage': 'Lower-tail coverage', 'without_boundary': 'Boundary regulation', 'without_consistency': 'Teacher-student consistency', 'without_calibration': 'Prior-free calibration'}
VARIANT_ORDER = ['without_calibration', 'without_consistency', 'without_boundary', 'without_hard_negative_ranking', 'without_lower_tail_coverage']
PAPER_PAIRS = {('Cowpea', 'without_calibration'), ('Pavia-2', 'without_calibration'), ('Pavia-2', 'without_consistency'), ('Cowpea', 'without_consistency'), ('Pavia-8', 'without_boundary'), ('Pavia-2', 'without_boundary'), ('Road', 'without_hard_negative_ranking'), ('Cowpea', 'without_hard_negative_ranking'), ('Indian Pines-2', 'without_hard_negative_ranking'), ('Cowpea', 'without_lower_tail_coverage'), ('Pavia-2', 'without_lower_tail_coverage')}
SUPPLIED_PAIRS = {('Road', 'without_hard_negative_ranking'), ('Strawberry', 'without_lower_tail_coverage'), ('Pavia-8', 'without_boundary'), ('Indian Pines-2', 'without_hard_negative_ranking'), ('Water', 'without_lower_tail_coverage'), ('Rape', 'without_boundary')}
ALLOWED_MODES = {'raw', 'cal_recall', 'cal_mid', 'cal_precision'}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--detail-csv', required=True, help='Detail CSV from ablation-removal logs only.')
    p.add_argument('--full-detail-csv', default='results/hsi_comparison/pulse_hsi_uav_detail.csv', help='Main PULSE detail CSV used as the full baseline.')
    p.add_argument('--out-dir', required=True)
    p.add_argument('--metric', default='final_f1_t', choices=['final_f1_t', 'best_f1_t'])
    p.add_argument('--scope', choices=('paper', 'supplied'), default='paper')
    return p.parse_args()

def infer_variant(setting: str, save_path: str='') -> str:
    text = f'{setting} {save_path}'
    for v in VARIANT_ORDER + ['full']:
        if re.search(f'(^|[_/\\-]){re.escape(v)}($|[_/\\-])', text):
            return v
    for v in VARIANT_ORDER + ['full']:
        if v in text:
            return v
    return 'unknown'

def normalize_task_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df['task'].isin(TASK_MAP)].copy()
    df['task_label'] = df['task'].map(TASK_MAP)
    return df

def choose_rows(df: pd.DataFrame, metric: str, variant_override: str | None=None) -> pd.DataFrame:
    df = df[df['mode'].isin(ALLOWED_MODES)].copy()
    rows = []
    if variant_override is not None:
        df['variant'] = variant_override
    elif 'variant' not in df.columns:
        df['variant'] = [infer_variant(str(s), str(p)) for s, p in zip(df.get('setting', ''), df.get('save_path', ''))]
    for (task, variant), g in df.groupby(['task_label', 'variant']):
        if variant == 'unknown':
            continue
        vals = pd.to_numeric(g[metric], errors='coerce')
        if vals.notna().sum() == 0:
            continue
        idx = vals.idxmax()
        epoch_col = 'final_epoch' if metric == 'final_f1_t' else 'best_epoch'
        rows.append({'task': task, 'variant': variant, 'variant_label': VARIANT_LABEL.get(variant, variant), 'f1': float(vals.loc[idx]), 'mode': str(g.loc[idx, 'mode']), 'epoch': g.loc[idx, epoch_col] if epoch_col in g.columns else np.nan})
    return pd.DataFrame(rows)

def build_drop_summary(full_res: pd.DataFrame, abl_res: pd.DataFrame, scope: str) -> pd.DataFrame:
    rows = []
    focused_pairs = PAPER_PAIRS if scope == 'paper' else SUPPLIED_PAIRS
    for task in TASK_ORDER[scope]:
        full = full_res[full_res['task'] == task]
        if full.empty:
            continue
        full_f1 = float(full.iloc[0]['f1'])
        task_res = abl_res[abl_res['task'] == task]
        for _, r in task_res.iterrows():
            if r['variant'] == 'full':
                continue
            rows.append({'task': task, 'variant': r['variant'], 'variant_label': r['variant_label'], 'full_f1': full_f1, 'ablated_f1': float(r['f1']), 'drop_vs_full': full_f1 - float(r['f1']), 'mode': r['mode'], 'epoch': r['epoch'], 'is_focused': (task, r['variant']) in focused_pairs})
    return pd.DataFrame(rows)

def plot_focused_lollipop(summary: pd.DataFrame, out_dir: Path, scope: str):
    foc = summary[summary['is_focused']].copy()
    if foc.empty:
        return
    foc['task_order'] = foc['task'].map({task: index for index, task in enumerate(TASK_ORDER[scope])})
    foc['variant_order'] = foc['variant'].map({variant: index for index, variant in enumerate(VARIANT_ORDER)})
    foc = foc.sort_values(['variant_order', 'task_order']).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    y = np.arange(len(foc))
    x = foc['drop_vs_full'].to_numpy(float)
    ax.axvline(0, color='black', linewidth=1.0)
    for yi, xi in zip(y, x):
        ax.hlines(yi, 0, xi, linewidth=2.0, alpha=0.8)
    ax.scatter(x, y, s=78, edgecolor='black', linewidth=0.8, zorder=3)
    for yi, xi in zip(y, x):
        ha = 'left' if xi >= 0 else 'right'
        offset = 0.1 if xi >= 0 else -0.1
        ax.text(xi + offset, yi, f'{xi:+.2f}', va='center', ha=ha, fontsize=9, fontweight='bold')
    labels = [f'{VARIANT_LABEL.get(v, v)} - {t}' for t, v in zip(foc['task'], foc['variant'])]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontweight='bold')
    ax.invert_yaxis()
    ax.set_xlabel('F1 drop vs Full PULSE', fontweight='bold')
    ax.set_ylabel('Component removal', fontweight='bold')
    for lab in ax.get_xticklabels():
        lab.set_fontweight('bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / 'pulse_ablation_lollipop.png', dpi=300)
    fig.savefig(out_dir / 'pulse_ablation_lollipop.pdf')
    plt.close(fig)

def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    abl_df = normalize_task_column(pd.read_csv(args.detail_csv))
    if abl_df.empty:
        raise SystemExit('No matching ablation rows found in the ablation detail CSV.')
    abl_df['variant'] = [infer_variant(str(s), str(p)) for s, p in zip(abl_df.get('setting', ''), abl_df.get('save_path', ''))]
    abl_res = choose_rows(abl_df, args.metric)
    abl_res.to_csv(out_dir / 'component_removal_metric_summary_without_full.csv', index=False)
    full_path = Path(args.full_detail_csv)
    if not full_path.exists():
        raise FileNotFoundError(f'Main Full-PULSE detail CSV not found: {full_path}\nRun the main hsi comparison first, or pass --full-detail-csv.')
    full_df = normalize_task_column(pd.read_csv(full_path))
    if full_df.empty:
        raise SystemExit('No matching full-baseline rows found in the full detail CSV.')
    full_res = choose_rows(full_df, args.metric, variant_override='full')
    full_res.to_csv(out_dir / 'full_baseline_metric_summary_from_main_results.csv', index=False)
    summary = build_drop_summary(full_res, abl_res, args.scope)
    summary.to_csv(out_dir / 'component_removal_drop_summary_without_full_reruns.csv', index=False)
    plot_focused_lollipop(summary, out_dir, args.scope)
    print('wrote summaries and plots to', out_dir)
if __name__ == '__main__':
    main()
