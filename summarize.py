import sys, glob, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import os
from paths import RESULTS
from base import t3, G

R = pd.read_csv(os.path.join(RESULTS, 'results_all_raw.csv'))
R = R.drop_duplicates('city', keep='last').set_index('city')
ok = R[R.get('error').isna()] if 'error' in R else R
S = {'n_ok': int(len(ok)), 'failed': R.index[R.get('error').notna()].tolist() if 'error' in R else []}


def dom(a, b): return int((ok[a].abs() > ok[b].abs()).sum())


for v in ('base', 'kB2', 'kB7'):
    for d in ('suhi', 'rhi'):
        n = ok[f'{v}_{d}_aero'].notna().sum()
        S[f'{v}_{d}_n'] = int(n)
        S[f'{v}_{d}_trm_dom'] = dom(f'{v}_{d}_aero', f'{v}_{d}_imperv')
        S[f'{v}_{d}_trm_aero_med'] = float(ok[f'{v}_{d}_aero'].median()); S[f'{v}_{d}_trm_imp_med'] = float(ok[f'{v}_{d}_imperv'].median())
        valid = ok[f'{v}_{d}_ibm_valid'] == True
        S[f'{v}_{d}_ibm_valid'] = int(valid.sum())
        S[f'{v}_{d}_ibm_dom'] = int((ok.loc[valid, f'{v}_{d}_ibm_aero'].abs() > ok.loc[valid, f'{v}_{d}_ibm_bowen'].abs()).sum())
        S[f'{v}_{d}_ibm_aero_med'] = float(ok.loc[valid, f'{v}_{d}_ibm_aero'].median()); S[f'{v}_{d}_ibm_bowen_med'] = float(ok.loc[valid, f'{v}_{d}_ibm_bowen'].median())
        S[f'{v}_{d}_ibm_gt_trm'] = int((ok.loc[valid, f'{v}_{d}_ibm_aero'] > ok.loc[valid, f'{v}_{d}_aero']).sum())
    for k in ('land', 'bg', 'centre', 'sett'):
        S[f'{v}_clos_{k}'] = float(ok[f'{v}_clos_{k}'].median())
# agreement with the paper's baseline (Supplementary Table 3)
P = t3.set_index('City-region').reindex(ok.index)
for a, b in (('base_suhi_aero', 'Aero.'), ('base_suhi_imperv', 'Imperv.'), ('base_rhi_aero', 'RHI aero.'), ('base_rhi_imperv', 'RHI imperv.')):
    m = P[b].notna() & ok[a].notna()
    rho, p = spearmanr(ok.loc[m, a], P.loc[m, b]); S[f'agree_{a}_rho'] = float(rho); S[f'agree_{a}_p'] = float(p)
S['paper_dom_suhi_same_cities'] = int((P['Aero.'].abs() > P['Imperv.'].abs()).sum())
S['agree_dom_suhi'] = int(((ok.base_suhi_aero.abs() > ok.base_suhi_imperv.abs()) == (P['Aero.'].abs() > P['Imperv.'].abs())).sum())
json.dump(S, open(os.path.join(RESULTS, 'summary.json'), 'w'), indent=1)
ok.to_csv(os.path.join(RESULTS, 'results_all.csv'))
for k, v in S.items(): print(k, round(v, 3) if isinstance(v, float) else v)
