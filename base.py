"""City-region table (Supplementary Table 1) and the paper's attribution (Supplementary Table 3), read from data/tables/*.csv."""
import os, re, numpy as np, pandas as pd
from paths import TABLES
REG = ['Africa', 'Asia', 'Europe', 'Northern America', 'Central America and the Caribbean', 'C. America & Caribbean', 'South America', 'Oceania']


def num(s):
    s = str(s).replace('−', '-').replace('–', '-').replace('%', '').replace(',', '').replace('+', '').strip()
    m = re.match(r'^(-?\d+\.?\d*)', s)
    return float(m.group(1)) if m else np.nan


def supp_table(n, raw=False):
    """Supplementary Table n as a DataFrame; region header rows become a 'region' column."""
    rows = pd.read_csv(os.path.join(TABLES, f'Supplementary_Table_{n}.csv'), header=None, dtype=str, encoding='utf-8-sig').fillna('').values.tolist()
    head, out, reg = rows[0], [], None
    for r in rows[1:]:
        if (r[0] and all(not x or x == r[0] for x in r[1:])) or r[0] in REG:
            reg = r[0]; continue
        if not r[0]: continue
        out.append([reg] + r)
    df = pd.DataFrame(out, columns=['region'] + head)
    if not raw:
        for c in head[1:]:
            v = df[c].map(num)
            if v.notna().mean() > 0.6: df[c] = v
    return df


t1 = supp_table(1, raw=True)
t3 = supp_table(3)
grp = {'A': 'Tropical', 'B': 'Arid', 'C': 'Temperate', 'D': 'Continental'}
G = dict(zip(t1['City-region'], t1['Köppen'].str[0].map(grp)))
