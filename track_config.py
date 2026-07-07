import os
import pandas as pd
import numpy as np
from shapely.geometry import LineString, Polygon
from functools import lru_cache

# =========================================================================
# 🛠️ GLOBAL DESIGN PALETTE
# =========================================================================
COLOR_ROAD = "#2c3e50"
COLOR_OUTER_WALL = "#e74c3c"
COLOR_INNER_WALL = "#3498db"

# FALLBACK ONLY. Spa.csv actually carries real per-point track width via
# w_tr_right_m / w_tr_left_m (measured ~7.9m-16.4m, averaging ~9.8m total --
# a real F1 track). This constant is only used if those columns are ever
# missing from the CSV; it no longer overrides real data when present.
TOTAL_HIGHWAY_WIDTH = 12.0


@lru_cache(maxsize=1)
def load_spa_track_geometry():
    # ROBUSTNESS FIX: 'Spa.csv' was only ever looked up relative to the
    # current working directory. We also check next to this file so the
    # track data is found consistently regardless of which folder a script
    # is launched from.
    candidates = ['Spa.csv', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Spa.csv')]
    csv_path = next((p for p in candidates if os.path.exists(p)), None)
    if csv_path is None:
        raise FileNotFoundError(
            "❌ Error: 'Spa.csv' not found in the current directory or "
            f"next to track_config.py ({os.path.dirname(os.path.abspath(__file__))}). "
            "Run your script from the project folder, or place Spa.csv beside track_config.py."
        )

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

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
    nx = -dy / ds     # unit normal pointing to the LEFT of the direction of travel
    ny = dx / ds

    # -----------------------------------------------------------------
    # BUGFIX (the big one): the old code always built a uniform-width
    # highway via LineString.buffer(TOTAL_HIGHWAY_WIDTH/2), completely
    # ignoring w_tr_right_m/w_tr_left_m -- real per-point track width that
    # was sitting right there in the CSV (~7.9m-16.4m depending on the
    # corner, averaging ~9.8m -- a normal F1 circuit width). Using a flat
    # 60m width did two things wrong at once:
    #   1. It made spa_crowd_env.py's out-of-bounds margin ~6x too
    #      generous everywhere (see spa_crowd_env.py's CORRIDOR_HALF_WIDTH
    #      fix), letting the car drift far off the real racing surface
    #      before being flagged.
    #   2. A round buffer join at 30m radius literally cannot represent
    #      any corner tighter than a 30m turn radius -- so hairpins like
    #      La Source get smoothed into a gentle curve in the rendered
    #      polygon, which is why the track looked like a fat, rounded
    #      "highway" blob instead of a real circuit outline.
    # Fix: build the outer/inner boundary directly by offsetting each
    # centerline point along its local normal by the REAL measured width
    # at that point, instead of a uniform buffer. This is also cheaper
    # than shapely's buffer() (no join-resolution geometry to compute).
    # -----------------------------------------------------------------
    has_variable_width = {'w_tr_right_m', 'w_tr_left_m'}.issubset(df.columns)

    if has_variable_width:
        w_right = np.array(df['w_tr_right_m'].values, dtype=np.float64)
        w_left  = np.array(df['w_tr_left_m'].values, dtype=np.float64)
        half_width = (w_right + w_left) / 2.0     # per-point array

        left_x,  left_y  = x + nx * w_left,  y + ny * w_left
        right_x, right_y = x - nx * w_right, y - ny * w_right

        left_ring  = list(zip(left_x, left_y))  + [(left_x[0], left_y[0])]
        right_ring = list(zip(right_x, right_y)) + [(right_x[0], right_y[0])]

        # We don't know a priori which measured side (left/right in the
        # CSV) matches shapely's "exterior must contain the hole" rule for
        # this particular point ordering, so build both ways and keep
        # whichever produces a valid, non-degenerate polygon.
        poly_track = Polygon(left_ring, holes=[right_ring])
        if not poly_track.is_valid or poly_track.area <= 0:
            poly_track = Polygon(right_ring, holes=[left_ring])
        if not poly_track.is_valid:
            poly_track = poly_track.buffer(0)   # shapely's standard self-heal trick
    else:
        # Fallback: no width columns in this CSV, revert to the old
        # uniform-buffer behaviour so nothing crashes, just with a
        # realistic default width instead of the old 60m one.
        half_width = np.full(len(x), TOTAL_HIGHWAY_WIDTH / 2.0)
        centerline = LineString(list(zip(x, y)))
        # PERF: resolution=4 instead of shapely's default 16 -- plenty
        # smooth for a gently-curved corridor, ~4x fewer output vertices.
        poly_track = centerline.buffer(TOTAL_HIGHWAY_WIDTH / 2.0,
                                        cap_style=2, join_style=1, resolution=4)

    return x, y, poly_track, nx, ny, half_width