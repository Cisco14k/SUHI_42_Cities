import sys, re
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import RESULTS, CACHE
import rr
from base import t1
row = t1[t1['City-region'] == sys.argv[1]].iloc[0]
lat, lon = [float(v) for v in re.findall(r'-?\d+\.?\d*', row['Centre (lat, lon)'].replace('−', '-'))]
epsg = int(re.findall(r'\d{4,5}', str(row['UTM EPSG']))[0])
print(rr.build_city(row['City-region'].replace(' ', '_'), lat, lon, epsg, rr.warm_months(str(row['Warm season'])), stage=sys.argv[2] if len(sys.argv) > 2 else 'all'))
