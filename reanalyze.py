import sys, glob, json, os
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import RESULTS, CACHE
import numpy as np, pandas as pd, phys
from base import t1
rows = []
names = {n.replace(' ', '_'): n for n in t1['City-region']}
for p in sorted(x for x in glob.glob(os.path.join(CACHE, 'city_*.npz')) if not x.endswith('_base.npz')):
    key = os.path.basename(p)[5:-4]
    r = phys.analyze(p); r['city'] = names.get(key, key)
    rows.append({k: (v.item() if hasattr(v, 'item') else v) for k, v in r.items()})
    print(r['city'], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(RESULTS, 'results_all_raw.csv'), index=False)
print(len(rows))
