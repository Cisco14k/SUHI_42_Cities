import sys, os, re, json, time, traceback
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import RESULTS, CACHE
import pandas as pd
import rr, phys
from base import t1

SH, NS = int(os.environ.get('SHARD', 0)), int(os.environ.get('NSHARD', 1))
OUT = os.path.join(RESULTS, f'results_{SH}.csv')
done = set(pd.read_csv(OUT)['city']) if os.path.exists(OUT) else set()
cat = rr.catalog()
for i, (_, row) in enumerate(t1.iterrows()):
    name = row['City-region']
    if i % NS != SH: continue
    if name in done: continue
    lat, lon = [float(v) for v in re.findall(r'-?\d+\.?\d*', row['Centre (lat, lon)'].replace('−', '-'))]
    epsg = int(re.findall(r'\d{4,5}', str(row['UTM EPSG']))[0]); months = rr.warm_months(str(row['Warm season']))
    t = time.time()
    try:
        p = rr.build_city(name.replace(' ', '_'), lat, lon, epsg, months, cat)
        r = phys.analyze(p); r.update(city=name, secs=round(time.time() - t))
    except Exception as e:
        r = dict(city=name, error=str(e)[:200]); traceback.print_exc()
        cat = rr.catalog()
    pd.DataFrame([r]).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False)
    print(name, r.get('secs'), r.get('error', ''), flush=True)
