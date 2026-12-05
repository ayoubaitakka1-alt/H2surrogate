"""Rebuild data/train_table.csv (4410 runs) and data/verification_V01_V14.csv from the raw H2FillS result files.

Usage:  python paper_scripts/build_tables.py <folder with the unzipped T3_dlv*/T4_dlv* batches> <folder with V01..V14.xlsx>
Each batch holds result_0..244.xlsx (sheet 'Results'); the tank type is taken from the batch name, the delivery temperature from the
batch name and checked against the hose temperature, the soak temperature is the first gas temperature of the run.
"""
import sys, os, glob, re
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loader import read_results, infer_conditions, run_features, split_runs

COLS = ['tank', 'T_amb', 'T_soak', 'T_pre', 'rate', 'T_end', 'SOC_end', 'P_end', 't_end', 'T_peak', 'TL_peak', 'monotone', 'm_H2', 'Q_pre',
        'crossed', 't85', 'SOC_safe', 'P_safe']


def training(root):
    rows = []
    for d in sorted(os.listdir(root)):
        m = re.match(r'T([34])_dlv([+-]?\d+)$', d)
        if not m:
            continue
        tank, dlv = int(m.group(1)), float(m.group(2))
        for p in sorted(glob.glob(f'{root}/{d}/*/result_*.xlsx')):
            r = read_results(p)
            amb, pre, rate = infer_conditions(r)
            assert abs(pre - dlv) < 0.6, (p, pre, dlv)
            rows.append(dict(tank=tank, T_amb=amb, T_soak=round(float(r['T'].iloc[0]), 1), T_pre=dlv, rate=round(rate, 2), **run_features(r, dlv, amb)))
    return pd.DataFrame(rows)[COLS]


if __name__ == '__main__':
    tr = training(sys.argv[1]); tr.to_csv('data/train_table.csv', index=False); print(tr.shape)
