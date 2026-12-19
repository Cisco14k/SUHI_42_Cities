"""Package paths. Override with the environment variables RR_ROOT (results) and RR_CACHE (per-city fields and downloads)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = os.path.join(PKG, 'data')
TABLES = os.path.join(DATA, 'tables')
RESULTS = os.environ.get('RR_ROOT', os.path.join(DATA, 'reimplementation'))
CACHE = os.environ.get('RR_CACHE', os.path.join(DATA, 'city_fields'))
PIPELINE = os.path.join(PKG, 'code', 'pipeline')
for p in (HERE, PIPELINE):
    if p not in sys.path: sys.path.insert(0, p)
