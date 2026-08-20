from __future__ import annotations
from pathlib import Path
import csv
from collections import defaultdict
TARGETS = {('HongHuDataset', '7'): 'HongHu / Chinese cabbage', ('HongHuDataset', '10'): 'HongHu / Tuber mustard', ('HanChuanDataset', '3'): 'HanChuan / Soybean', ('LongKouDataset', '1'): 'LongKou / Corn', ('LongKouDataset', '3'): 'LongKou / Sesame'}
OUT = Path('results/hsi_targeted_comparison')
DETAIL = OUT / 'pulse_hsi_uav_detail.csv'

def fnum(x):
    try:
        return float(x)
    except Exception:
        return None

def fmt(x):
    return '' if x is None else f'{x:.3f}'

def main():
    if not DETAIL.exists():
        print(f'Missing {DETAIL}; run python run.py hsi-targeted first.')
        return
    rows = []
    with DETAIL.open(newline='') as f:
        for r in csv.DictReader(f):
            key = (r.get('dataset_type', ''), r.get('class_id', ''))
            if key not in TARGETS:
                continue
            if r.get('mode') == 'cal_adapt':
                continue
            rows.append(r)
    by = defaultdict(list)
    for r in rows:
        by[r['task'], r['setting'], r.get('seed', '')].append(r)
    summary = []
    for key, rs in by.items():
        task, setting, seed = key
        z = fnum(rs[0].get('zhao_f1'))

        def best_by(col):
            vals = []
            for r in rs:
                v = fnum(r.get(col))
                if v is not None:
                    vals.append((v, r.get('mode'), r))
            if not vals:
                return (None, '', None)
            vals.sort(reverse=True, key=lambda x: x[0])
            return vals[0]
        b, bm, br = best_by('best_f1_t')
        f, fm, fr = best_by('final_f1_t')
        s, sm, sr = best_by('selected_f1_t')
        summary.append({'task': task, 'setting': setting, 'seed': seed, 'zhao': z, 'best_f1': b, 'best_mode': bm, 'best_delta': None if b is None or z is None else b - z, 'final_f1': f, 'final_mode': fm, 'final_delta': None if f is None or z is None else f - z, 'selected_f1': s, 'selected_mode': sm, 'selected_delta': None if s is None or z is None else s - z})
    summary.sort(key=lambda r: (r['task'], r['setting']))
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / 'targeted_underperformer_summary_best_nonadaptive_modes.csv'
    with csv_path.open('w', newline='') as f:
        headers = list(summary[0].keys()) if summary else ['task']
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(summary)
    md_path = OUT / 'targeted_underperformer_summary.md'
    with md_path.open('w') as f:
        f.write('# Targeted underperformer rerun summary\n\n')
        f.write('Rows summarize the best non-adaptive reporting mode per config. `cal_adapt` is excluded. Positive deltas beat Zhao/T-HOneCls.\n\n')
        f.write('|Task|Setting|Best F1|Best mode|Delta best|Final F1|Final mode|Delta final|Zhao|\n')
        f.write('|---|---|---:|---|---:|---:|---|---:|---:|\n')
        for r in summary:
            f.write(f"|{r['task']}|{r['setting']}|{fmt(r['best_f1'])}|{r['best_mode']}|{fmt(r['best_delta'])}|{fmt(r['final_f1'])}|{r['final_mode']}|{fmt(r['final_delta'])}|{fmt(r['zhao'])}|\n")
    print('Wrote', csv_path)
    print('Wrote', md_path)
if __name__ == '__main__':
    main()
