import pandas as pd
import numpy as np
from shapely.geometry import LineString

# =========================================================================
# 🛠️ GLOBAL DESIGN PALETTE
# =========================================================================
COLOR_ROAD = "#2c3e50"
COLOR_OUTER_WALL = "#e74c3c"
COLOR_INNER_WALL = "#3498db"

# Fixed uniform width tracking back to layout image #53
TOTAL_HIGHWAY_WIDTH = 60.0      

def load_spa_track_geometry():
    try:
        df = pd.read_csv('Spa.csv')
        df.columns = [c.strip() for c in df.columns]
    except FileNotFoundError:
        raise FileNotFoundError("❌ Error: 'Spa.csv' not found.")

    raw_x = np.array(df['# x_m'].values, dtype=np.float64)
    raw_y = np.array(df['y_m'].values, dtype=np.float64)

    # 🛡️ THE ORIGIN SHIFT: Align index 0 directly onto simulation coordinate (0, 0)
    origin_x = raw_x[0]
    origin_y = raw_y[0]
    
    x = raw_x - origin_x
    y = raw_y - origin_y

    dx = np.gradient(x)
    dy = np.gradient(y)
    ds = np.sqrt(dx**2 + dy**2) + 1e-6
    nx = -dy / ds
    ny = dx / ds

    centerline = LineString(list(zip(x, y)))
    half_width = TOTAL_HIGHWAY_WIDTH / 2.0
    poly_track = centerline.buffer(half_width, cap_style=2, join_style=1)
    
    return x, y, poly_track, nx, ny, half_width