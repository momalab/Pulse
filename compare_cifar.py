import argparse
import csv
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional
ZHAO_RGB_REFERENCE = {'CIFAR10': 86.76}

def find_summaries(root: str) -> List[str]:
    paths = []
    for dirpath, _, filenames in os.walk(root):
        if 'summary_metrics.json' in filenames:
            paths.append(os.path.join(dirpath, 'summary_metrics.json'))
    return sorted(paths)

def pct(v: Any) -> Optional[float]:
    try:
        return float(v) * 100.0
    except Exception:
        return None

def mode_metric(row: Dict[str, Any], mode: str, metric: str) -> Optional[float]:
    return pct(row.get(f'{metric}_t_{mode}'))

def row_from_summary(path: str) -> Dict[str, Any]:
    with open(path, 'r') as f:
        summary = json.load(f)
    meta = summary.get('meta', {})
    dataset = meta.get('dataset_name')
    zhao = ZHAO_RGB_REFERENCE.get(dataset)
    final = summary.get('final', {})
    best_teacher = summary.get('best_teacher', {})
    selected_teacher = summary.get('selected_teacher', {})
    final_mode = None
    final_mode_oa = None
    final_mode_f1 = None
    for mode, r in summary.get('final_by_mode', {}).items():
        oa = mode_metric(r, mode, 'oa')
        f1 = mode_metric(r, mode, 'f1')
        if oa is not None and (final_mode_oa is None or oa > final_mode_oa):
            final_mode = mode
            final_mode_oa = oa
            final_mode_f1 = f1
    if final_mode_oa is None:
        final_mode = final.get('selected_mode', 'raw')
        final_mode_oa = pct(final.get('oa_t'))
        final_mode_f1 = pct(final.get('f1_t'))
    oracle_mode = None
    oracle_oa = None
    oracle_f1 = None
    oracle_epoch = None
    for mode, r in summary.get('best_by_mode', {}).items():
        oa = mode_metric(r, mode, 'oa')
        f1 = mode_metric(r, mode, 'f1')
        if oa is not None and (oracle_oa is None or oa > oracle_oa):
            oracle_mode = mode
            oracle_oa = oa
            oracle_f1 = f1
            oracle_epoch = r.get('epoch')
    if oracle_oa is None:
        oracle_mode = best_teacher.get('selected_mode', 'raw')
        oracle_oa = pct(best_teacher.get('oa_t'))
        oracle_f1 = pct(best_teacher.get('f1_t'))
        oracle_epoch = best_teacher.get('epoch')
    return {'dataset': dataset, 'run_name': meta.get('run_name'), 'config_name': meta.get('config_name'), 'seed': meta.get('seed'), 'zhao_oa': zhao, 'raw_final_oa': pct(final.get('oa_t_raw', final.get('oa_t'))), 'raw_final_f1': pct(final.get('f1_t_raw', final.get('f1_t'))), 'selected_oa_diag': pct(selected_teacher.get('oa_t')), 'selected_epoch_diag': selected_teacher.get('epoch'), 'selected_mode_diag': selected_teacher.get('selected_mode'), 'pulse_finalview_oa': final_mode_oa, 'pulse_finalview_f1': final_mode_f1, 'pulse_finalview_mode': final_mode, 'pulse_finalview_epoch': final.get('epoch'), 'delta_finalview_vs_zhao': None if zhao is None or final_mode_oa is None else final_mode_oa - zhao, 'pulse_oracle_oa': oracle_oa, 'pulse_oracle_f1': oracle_f1, 'pulse_oracle_mode': oracle_mode, 'pulse_oracle_epoch': oracle_epoch, 'delta_oracle_vs_zhao': None if zhao is None or oracle_oa is None else oracle_oa - zhao, 'save_path': meta.get('save_path')}

def mean(vals: List[Optional[float]]) -> Optional[float]:
    vals = [v for v in vals if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else None

def fmt(v: Any) -> str:
    if v is None:
        return ''
    if isinstance(v, float):
        return f'{v:.3f}'
    return str(v)

def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    headers = list(rows[0].keys()) if rows else ['dataset']
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

def main() -> None:
    parser = argparse.ArgumentParser(description='Compare PULSE CIFAR-10 runs with the reported T-HOneCls reference.')
    parser.add_argument('--log-root', dest='log_root', type=str, default='results/cifar10')
    parser.add_argument('--out-dir', dest='out_dir', type=str, default='results/cifar10_comparison')
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = [row_from_summary(p) for p in find_summaries(args.log_root)]
    rows = sorted(rows, key=lambda r: (r.get('dataset') or '', r.get('run_name') or '', str(r.get('seed'))))
    detail_path = os.path.join(args.out_dir, 'pulse_cifar10_detail.csv')
    write_csv(detail_path, rows)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['dataset'], r['run_name']].append(r)
    macro_rows = []
    for (dataset, run_name), group in sorted(grouped.items()):
        zhao = ZHAO_RGB_REFERENCE.get(dataset)
        final_mean = mean([r['pulse_finalview_oa'] for r in group])
        oracle_mean = mean([r['pulse_oracle_oa'] for r in group])
        raw_final_mean = mean([r['raw_final_oa'] for r in group])
        macro_rows.append({'dataset': dataset, 'run_name': run_name, 'runs': len(group), 'zhao_oa': zhao, 'raw_final_mean_oa': raw_final_mean, 'pulse_finalview_mean_oa': final_mean, 'delta_finalview_vs_zhao': None if zhao is None or final_mean is None else final_mean - zhao, 'pulse_oracle_mean_oa': oracle_mean, 'delta_oracle_vs_zhao': None if zhao is None or oracle_mean is None else oracle_mean - zhao})
    macro_path = os.path.join(args.out_dir, 'pulse_cifar10_summary.csv')
    write_csv(macro_path, macro_rows)
    report_path = os.path.join(args.out_dir, 'pulse_cifar10_report.md')
    with open(report_path, 'w') as f:
        f.write('# PULSE CIFAR-10 comparison\n\n')
        f.write('T-HOneCls CIFAR-10 reference reported in the paper: CIFAR-10 OA 86.76.\n\n')
        f.write('`PULSE-FinalView` = best calibrated threshold variant at the fixed final epoch.\n\n')
        f.write('`PULSE-Oracle` = best checkpoint and threshold variant after evaluation; diagnostic upper bound only.\n\n')
        if macro_rows:
            headers = ['dataset', 'run_name', 'runs', 'zhao_oa', 'raw_final_mean_oa', 'pulse_finalview_mean_oa', 'delta_finalview_vs_zhao', 'pulse_oracle_mean_oa', 'delta_oracle_vs_zhao']
            f.write('## Mean OA across runs\n\n')
            f.write('|' + '|'.join(headers) + '|\n')
            f.write('|' + '|'.join(['---'] * len(headers)) + '|\n')
            for r in macro_rows:
                f.write('|' + '|'.join((fmt(r.get(h)) for h in headers)) + '|\n')
            f.write('\n')
        if rows:
            headers = ['dataset', 'run_name', 'seed', 'zhao_oa', 'raw_final_oa', 'pulse_finalview_oa', 'pulse_finalview_f1', 'pulse_finalview_mode', 'pulse_finalview_epoch', 'delta_finalview_vs_zhao', 'pulse_oracle_oa', 'pulse_oracle_f1', 'pulse_oracle_mode', 'pulse_oracle_epoch', 'delta_oracle_vs_zhao']
            f.write('## Per-run detail\n\n')
            f.write('|' + '|'.join(headers) + '|\n')
            f.write('|' + '|'.join(['---'] * len(headers)) + '|\n')
            for r in rows:
                f.write('|' + '|'.join((fmt(r.get(h)) for h in headers)) + '|\n')
        else:
            f.write('No runs found under the log root.\n')
    print('Wrote:')
    print(detail_path)
    print(macro_path)
    print(report_path)
if __name__ == '__main__':
    main()
