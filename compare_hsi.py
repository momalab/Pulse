import argparse
import csv
import glob
import json
import os
from collections import defaultdict
ZHAO_REFERENCE = {('IndianPinesDataset', 2): ('Indian Pines-2', 93.4), ('IndianPinesDataset', 11): ('Indian Pines-11', 91.86), ('PaviaUniversityDataset', 2): ('Pavia University-2', 95.01), ('PaviaUniversityDataset', 8): ('Pavia University-8', 91.89), ('HongHuDataset', 4): ('WHU-Hi-HongHu-4 / Cotton', 98.15), ('HongHuDataset', 6): ('WHU-Hi-HongHu-6 / Rape', 97.81), ('HongHuDataset', 7): ('WHU-Hi-HongHu-7 / Chinese cabbage', 94.25), ('HongHuDataset', 9): ('WHU-Hi-HongHu-9 / Cabbage', 99.37), ('HongHuDataset', 10): ('WHU-Hi-HongHu-10 / Tuber mustard', 97.38), ('HanChuanDataset', 1): ('WHU-Hi-HanChuan-1 / Strawberry', 94.58), ('HanChuanDataset', 2): ('WHU-Hi-HanChuan-2 / Cowpea', 90.31), ('HanChuanDataset', 3): ('WHU-Hi-HanChuan-3 / Soybean', 99.13), ('HanChuanDataset', 6): ('WHU-Hi-HanChuan-6 / Watermelon', 92.99), ('HanChuanDataset', 14): ('WHU-Hi-HanChuan-14 / Road', 91.73), ('HanChuanDataset', 16): ('WHU-Hi-HanChuan-16 / Water', 98.37), ('LongKouDataset', 1): ('WHU-Hi-LongKou-1 / Corn', 99.7), ('LongKouDataset', 3): ('WHU-Hi-LongKou-3 / Sesame', 99.82), ('LongKouDataset', 4): ('WHU-Hi-LongKou-4 / Broad-leaf soybean', 92.64), ('LongKouDataset', 6): ('WHU-Hi-LongKou-6 / Rice', 99.5)}
MODES = ['raw', 'cal_adapt', 'cal_mid', 'cal_recall', 'cal_precision', 'pu_mode_gate']
MODE_LABEL = {'raw': 'raw@0.5', 'cal_adapt': 'calibrated-adaptive', 'cal_mid': 'calibrated-mid', 'cal_recall': 'calibrated-recall', 'cal_precision': 'calibrated-precision', 'pu_mode_gate': 'PU-mode-gate'}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--log-root', default=os.path.join('results', 'hsi'))
    p.add_argument('--out-dir', default=os.path.join('results', 'hsi_comparison'))
    p.add_argument('--trend-window', type=int, default=20)
    return p.parse_args()

def pct(x):
    if x is None or x == '':
        return None
    try:
        return 100.0 * float(x)
    except Exception:
        return None

def num(x):
    if x is None or x == '':
        return None
    try:
        return float(x)
    except Exception:
        return None

def fmt(x):
    return '' if x is None else f'{float(x):.3f}'

def fmt_delta(x):
    return '' if x is None else f'{float(x):+.3f}'

def mean(vals):
    vals = [float(v) for v in vals if v is not None]
    return None if not vals else sum(vals) / len(vals)

def f1_col(mode):
    if mode == 'raw':
        return 'f1_t'
    if mode == 'pu_mode_gate':
        return 'mode_gate_f1_t'
    return f'f1_t_{mode}'

def pre_col(mode):
    if mode == 'raw':
        return 'precision_t'
    if mode == 'pu_mode_gate':
        return 'mode_gate_precision_t'
    return f'precision_t_{mode}'

def rec_col(mode):
    if mode == 'raw':
        return 'recall_t'
    if mode == 'pu_mode_gate':
        return 'mode_gate_recall_t'
    return f'recall_t_{mode}'

def get_best(summary, mode):
    if mode == 'raw':
        return summary.get('best_teacher') or {}
    if mode == 'pu_mode_gate':
        return {}
    return summary.get(f'best_teacher_{mode}') or {}

def get_final(summary, mode):
    if mode == 'raw':
        return summary.get('final') or {}
    if mode == 'pu_mode_gate':
        return {}
    return summary.get(f'final_{mode}') or {}

def get_selected(summary, mode):
    if mode == 'raw':
        return summary.get('best_pu_selected') or {}
    if mode == 'pu_mode_gate':
        return summary.get('best_pu_mode_gate_selected') or {}
    return summary.get('best_cal_anchor_selected') or {}

def load_hist(summary_path):
    p = os.path.join(os.path.dirname(summary_path), 'epoch_metrics.json')
    if not os.path.exists(p):
        return []
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return []

def trend(delta):
    if delta is None:
        return ''
    if delta > 0.5:
        return 'increasing'
    if delta < -0.5:
        return 'decreasing'
    return 'flat'

def collect(args):
    rows = []
    for path in glob.glob(os.path.join(args.log_root, '**', 'summary_metrics.json'), recursive=True):
        try:
            with open(path) as f:
                summary = json.load(f)
        except Exception:
            continue
        meta = summary.get('meta', {})
        try:
            key = (meta.get('dataset_type'), int(meta.get('class_id')))
        except Exception:
            continue
        if key not in ZHAO_REFERENCE:
            continue
        task, zhao = ZHAO_REFERENCE[key]
        hist = load_hist(path)
        setting = os.path.splitext(os.path.basename(meta.get('config_name', '')))[0]
        for mode in MODES:
            col = f1_col(mode)
            if mode == 'pu_mode_gate':
                if not summary.get('best_pu_mode_gate_selected'):
                    continue
            elif mode != 'raw' and (not any((col in r for r in hist))):
                continue
            selected = get_selected(summary, mode)
            best = get_best(summary, mode)
            final = get_final(summary, mode)
            selected_f1 = pct(selected.get(col))
            best_f1 = pct(best.get(col))
            final_f1 = pct(final.get(col))
            hist_mode = [] if mode == 'pu_mode_gate' else [r for r in hist if col in r]
            last_delta = None
            if hist_mode:
                idx = max(0, len(hist_mode) - args.trend_window)
                last_delta = 100.0 * (float(hist_mode[-1].get(col, 0)) - float(hist_mode[idx].get(col, 0)))
            rows.append({'dataset_type': key[0], 'class_id': key[1], 'task': task, 'setting': setting, 'seed': meta.get('random_seed'), 'mode': mode, 'mode_label': MODE_LABEL[mode], 'selected_f1_t': None if selected_f1 is None else round(selected_f1, 4), 'selected_epoch': selected.get('epoch'), 'best_f1_t': None if best_f1 is None else round(best_f1, 4), 'best_epoch': best.get('epoch'), 'final_f1_t': None if final_f1 is None else round(final_f1, 4), 'final_epoch': final.get('epoch'), 'selected_precision_t': None if pct(selected.get(pre_col(mode))) is None else round(pct(selected.get(pre_col(mode))), 4), 'selected_recall_t': None if pct(selected.get(rec_col(mode))) is None else round(pct(selected.get(rec_col(mode))), 4), 'best_precision_t': None if pct(best.get(pre_col(mode))) is None else round(pct(best.get(pre_col(mode))), 4), 'best_recall_t': None if pct(best.get(rec_col(mode))) is None else round(pct(best.get(rec_col(mode))), 4), 'final_precision_t': None if pct(final.get(pre_col(mode))) is None else round(pct(final.get(pre_col(mode))), 4), 'final_recall_t': None if pct(final.get(rec_col(mode))) is None else round(pct(final.get(rec_col(mode))), 4), 'zhao_f1': zhao, 'delta_selected': None if selected_f1 is None else round(selected_f1 - zhao, 4), 'delta_best': None if best_f1 is None else round(best_f1 - zhao, 4), 'delta_final': None if final_f1 is None else round(final_f1 - zhao, 4), 'last_window_delta_f1': None if last_delta is None else round(last_delta, 4), 'trend': trend(last_delta), 'save_path': meta.get('save_path') or os.path.dirname(path)})
    return rows

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = collect(args)
    detail_path = os.path.join(args.out_dir, 'pulse_hsi_uav_detail.csv')
    headers = ['dataset_type', 'class_id', 'task', 'setting', 'seed', 'mode', 'mode_label', 'selected_f1_t', 'selected_epoch', 'best_f1_t', 'best_epoch', 'final_f1_t', 'final_epoch', 'selected_precision_t', 'selected_recall_t', 'best_precision_t', 'best_recall_t', 'final_precision_t', 'final_recall_t', 'zhao_f1', 'delta_selected', 'delta_best', 'delta_final', 'last_window_delta_f1', 'trend', 'save_path']
    with open(detail_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(rows)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['dataset_type'], r['class_id'], r['task'], r['setting'], r['mode']].append(r)
    summary_rows = []
    for key, rs in sorted(grouped.items()):
        dataset_type, class_id, task, setting, mode = key
        zhao = rs[0]['zhao_f1']
        summary_rows.append({'dataset_type': dataset_type, 'class_id': class_id, 'task': task, 'setting': setting, 'mode': mode, 'runs': len(rs), 'selected_mean': mean([r['selected_f1_t'] for r in rs]), 'best_mean': mean([r['best_f1_t'] for r in rs]), 'final_mean': mean([r['final_f1_t'] for r in rs]), 'zhao_f1': zhao, 'delta_selected': None if mean([r['selected_f1_t'] for r in rs]) is None else mean([r['selected_f1_t'] for r in rs]) - zhao, 'delta_best': None if mean([r['best_f1_t'] for r in rs]) is None else mean([r['best_f1_t'] for r in rs]) - zhao, 'delta_final': None if mean([r['final_f1_t'] for r in rs]) is None else mean([r['final_f1_t'] for r in rs]) - zhao})
    summary_path = os.path.join(args.out_dir, 'pulse_hsi_uav_config_summary.csv')
    sh = list(summary_rows[0].keys()) if summary_rows else ['dataset_type']
    with open(summary_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=sh)
        w.writeheader()
        w.writerows(summary_rows)
    macro = defaultdict(list)
    for r in rows:
        macro[r['mode']].append(r)
    macro_rows = []
    for mode, rs in sorted(macro.items()):
        macro_rows.append({'mode': mode, 'selected_macro': mean([r['selected_f1_t'] for r in rs]), 'best_macro': mean([r['best_f1_t'] for r in rs]), 'final_macro': mean([r['final_f1_t'] for r in rs]), 'zhao_macro': mean([r['zhao_f1'] for r in rs])})
    macro_path = os.path.join(args.out_dir, 'pulse_hsi_uav_macro_by_mode.csv')
    with open(macro_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(macro_rows[0].keys()) if macro_rows else ['mode'])
        w.writeheader()
        w.writerows(macro_rows)
    report_path = os.path.join(args.out_dir, 'pulse_hsi_uav_report.md')
    with open(report_path, 'w') as f:
        f.write('# PULSE HSI/UAV comparison against T-HOneCls\n\n')
        f.write('This report covers the 19 HSI/UAV T-HOneCls benchmark tasks.\n\n')
        f.write('Threshold variants are same-run post-training diagnostics. Test labels are used only for reporting.\n\n')
        f.write('## Macro by mode\n\n')
        if macro_rows:
            f.write('|Mode|Selected macro|Best macro|Final macro|Zhao macro|Delta selected|Delta best|Delta final|\n|---|---:|---:|---:|---:|---:|---:|---:|\n')
            for r in macro_rows:
                z = r['zhao_macro']
                f.write(f"|{r['mode']}|{fmt(r['selected_macro'])}|{fmt(r['best_macro'])}|{fmt(r['final_macro'])}|{fmt(z)}|{fmt_delta(None if r['selected_macro'] is None else r['selected_macro'] - z)}|{fmt_delta(None if r['best_macro'] is None else r['best_macro'] - z)}|{fmt_delta(None if r['final_macro'] is None else r['final_macro'] - z)}|\n")
        f.write('\n## Per-run teacher results by ablation mode\n\n')
        f.write('|Task|Setting|Seed|Mode|Selected F1 @ epoch|Best F1 @ epoch|Final F1 @ epoch|Zhao|Delta selected|Delta best|Delta final|Trend|\n|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|\n')
        for r in rows:
            sf = '' if r['selected_f1_t'] is None else f"{r['selected_f1_t']:.3f} @ {r['selected_epoch']}"
            bf = '' if r['best_f1_t'] is None else f"{r['best_f1_t']:.3f} @ {r['best_epoch']}"
            ff = '' if r['final_f1_t'] is None else f"{r['final_f1_t']:.3f} @ {r['final_epoch']}"
            f.write(f"|{r['task']}|{r['setting']}|{r['seed']}|{r['mode_label']}|{sf}|{bf}|{ff}|{r['zhao_f1']:.2f}|{fmt_delta(r['delta_selected'])}|{fmt_delta(r['delta_best'])}|{fmt_delta(r['delta_final'])}|{r['trend']}|\n")
    print('Wrote:')
    print(detail_path)
    print(summary_path)
    print(macro_path)
    print(report_path)
if __name__ == '__main__':
    main()
