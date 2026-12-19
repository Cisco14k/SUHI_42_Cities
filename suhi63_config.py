"""
SUHI_RHI_63 -- shared configuration.

Study: "Sealing accounts for a growing share of urban surface warming outside the tropics"
Repository: https://github.com/Cisco14k/SUHI_42_Cities

Every constant below is the value stated in the manuscript Methods; the alternative
values used in the sensitivity analyses are listed next to it.
"""
from pathlib import Path

import os
ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SUHI63_DATA", ROOT / "data"))       # inputs exported by step 1 (one folder per city-region)
OUT = Path(os.environ.get("SUHI63_OUT", ROOT / "results"))      # every table written by the pipeline
FIG = OUT / "figures"
for _p in (DATA, OUT, FIG):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 20240601                 # fixed seed for all resampling and cross-fitting

# ---------------------------------------------------------------- sample and epochs
N_CITY_REGIONS = 42
EPOCHS = {"c1986": (1982, 1990), "c2000": (1999, 2002), "c2014": (2013, 2016), "c2024": (2022, 2025)}
YEARS = (1984, 2025)
CELL_M = 120                    # analysis grid (m)
MIN_CLEAR_SCENE = 0.20          # scene kept when >= 20 % of the area is clear
MIN_CLEAR_CLASS = 0.30          # scene SUHI/RHI kept when >= 30 % of core (settlement) and background cells are clear
MIN_COVER_EPOCH = 0.50          # area-epoch kept when >= 50 % of land has a valid composite
KOPPEN_ZONES = {"A": "Tropical", "B": "Arid", "C": "Temperate", "D": "Continental"}

# ---------------------------------------------------------------- settlement masks
BG_MAX_BUILT = 0.02             # rural background: rural cells with < 2 % built-up surface
SETTLEMENT_MIN_BUILT = 0.10     # rural settlements: rural cells with >= 10 % built-up surface
CORE_MIN_CELLS = 100            # GHSL urban centre used when >= 100 cells (1.44 km2) in every epoch
CORE_FALLBACK_BUILT = 0.25      # otherwise contiguous urban cluster with >= 25 % built-up
RHI_RADIUS_M = 5000             # local background radius for the RHI

# ---------------------------------------------------------------- physics (TRM)
KAPPA = 0.40                    # von Karman constant
SIGMA_SB = 5.670374419e-8
CP = 1004.0                     # J kg-1 K-1
LV = 2.45e6                     # J kg-1
G0 = 9.81
Z_REF = 100.0                   # reference height for r_a (m); sensitivity 60 and 150 m
RS_MAX = 5000.0                 # upper bound of the diagnosed surface resistance (s m-1)
RS_MIN = 0.0
# Macdonald et al. (1998) morphometric constants
MAC_A, MAC_BETA, MAC_CD = 4.43, 1.0, 1.2
TREE_POROSITY = 0.6             # aerodynamic porosity of tree crowns (Kent et al. 2017)
BUILDING_LENGTH_M = 20.0        # mean building plan dimension used for frontal area
# excess resistance kB-1
KB_VEG = 2.0                    # vegetation; sensitivity 1 and 4
KB_BUILDING_SCALE = 1.0         # multiplier on Kanda et al. (2007); sensitivity 0.5 and 2
# storage
IMPERVIOUS_STORAGE = 0.40       # G/Rn of impervious fraction; sensitivity 0.30 and 0.50
WIND_SCALE = 1.0                # sensitivity 0.7

# ---------------------------------------------------------------- causal ML
DML_MAX_CELLS = 25_000
DML_FOLDS = 5
BLOCK_M = 2000                  # spatial cross-fitting blocks; sensitivity 1000 and 4000 m
LGBM_PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)

# ---------------------------------------------------------------- scenarios and exposure
S1_ISA_DROP = 0.10              # ten percentage points less ISA ...
S1_ISA_MIN = 0.50               # ... where ISA exceeds 0.5
S3_ROOF_ALBEDO = 0.10           # roof albedo +0.10
S4_RA_FACTOR = 0.80             # 20 % lower r_a where the aerodynamic term warms
EXPOSURE_THRESHOLDS = (1.5, 2.0, 3.0)   # degC above the rural background (2.0 is the reference)

# ---------------------------------------------------------------- statistics
N_BOOT = 4000
ALT_TRM = {                     # the seven alternative TRM parameterizations of Supplementary Table 18
    "kB_veg_1": dict(KB_VEG=1.0), "kB_veg_4": dict(KB_VEG=4.0),
    "zref_60": dict(Z_REF=60.0), "zref_150": dict(Z_REF=150.0),
    "storage_0.30": dict(IMPERVIOUS_STORAGE=0.30), "storage_0.50": dict(IMPERVIOUS_STORAGE=0.50),
    "wind_x0.7": dict(WIND_SCALE=0.7),
}
