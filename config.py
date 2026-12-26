"""Configuration for the mar_GEO geostrophic / thermal-wind baseline (W region)."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUT_DIR = PROJECT_DIR / "output"

# Raw GLORYS12V1 file that is the source of the W processed CSV.
# Only thetao/so are used for the pure geostrophic variants; uo/vo are used only
# for the optional GEO-CLIM reference velocity, and only on training days.
RAW_NC = Path(r"E:\Python_where\Python\PythonProject\mar_PINN-2\data\SouthChinaSea\raw\2023_0_150.nc")

TRAIN_CSV = DATA_DIR / "processed_data_mean_train.csv"
TEST_CSV = DATA_DIR / "processed_data_mean_test.csv"
META_JSON = DATA_DIR / "meta.json"

# W box exactly matching the W processed CSV grid (28 x 70 horizontal, 24 depths).
LAT_MIN, LAT_MAX = 8.5, 14.25
LON_MIN, LON_MAX = 109.0, 111.25

# Physical constants
G = 9.81                 # m s-2
OMEGA = 7.292115e-5      # rad s-1
RHO0 = 1025.0            # kg m-3, Boussinesq reference density
EARTH_RADIUS = 6371000.0  # m

# Variants evaluated in this project
#   GEO-130 : zero velocity at the deepest available level (130.666 m, or local bottom)
#   GEO-0   : zero velocity at the shallowest available level (~0.494 m)
#   GEO-CLIM: GEO-130 + training-period mean velocity at the reference level (hybrid)
VARIANTS = ["GEO-130", "GEO-0", "GEO-CLIM"]
PRIMARY_VARIANT = "GEO-130"

# Sanity-check only: compare GEO against raw uo/vo on training days (never test).
RUN_TRAIN_SANITY_CHECK = True
