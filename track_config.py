import os
import pandas as pd
import numpy as np
from functools import lru_cache

# =========================================================================
# 🛠️ GLOBAL DESIGN PALETTE
# =========================================================================
COLOR_ROAD       = "#6e6e6e"   # grey asphalt track surface
COLOR_OUTER_WALL = "#e74c3c"   # red  -- outer boundary
COLOR_INNER_WALL = "#3498db"   # blue -- inner boundary

# FALLBACK ONLY. Spa.csv actually carries real per-point track width via
# w_tr_right_m / w_tr_left_m (measured ~7.9m-16.4m, averaging ~9.8m total --
# a real F1 track). This constant is only used if those columns are ever
# missing from the CSV; it no longer overrides real data when present.
TOTAL_HIGHWAY_WIDTH = 12.0


class TrackBoundary:
    """
    Lightweight, dependency-free stand-in for a shapely Polygon.

    BUGFIX (this whole class exists to kill a class of bugs): the previous
    version built a real shapely Polygon(exterior, holes=[interior]) for
    the widened display track, and validated it with .is_valid/.area/
    .geom_type checks before trusting it. That's fragile for a real,
    complex closed loop like Spa: widening a corridor a few points at a
    time can make DIFFERENT, non-adjacent parts of the track (which pass
    close to each other in world-space, e.g. near the pit straight) start
    overlapping, even though each individual corner's local curvature
    clamp was respected. Shapely correctly flags that as an invalid
    polygon, buffer(0) sometimes over-corrects it into a near-empty
    shape, and the render silently fell back to the real (thin,
    practically invisible at full-circuit zoom) width -- which is why the
    last render still looked like "just a thick blue line".

    Fix: stop building a shapely Polygon for rendering at all. matplotlib's
    ax.fill() just rasterizes whatever closed path you give it -- it does
    not validate simplicity the way shapely does, so a rare, tiny local
    self-overlap just draws a harmless extra sliver at that one spot
    instead of the entire render silently reverting to the wrong width.
    This class just carries the two boundary rings as plain arrays.
    """
    def __init__(self, outer_x, outer_y, inner_x, inner_y):
        self.exterior_x = outer_x
        self.exterior_y = outer_y
        self.interior_x = inner_x
        self.interior_y = inner_y
        self.has_interior = len(inner_x) > 0


def _local_curvature_radius(x, y):
    """
    Rough per-point radius of curvature of the centerline, estimated from
    the heading change between the segment before and after each point.
    Straight sections -> huge radius (no curvature constraint). Sharp
    corners (La Source, Bus Stop) -> small radius (tight constraint).
    """
    dx1 = np.roll(x, -1) - x
    dy1 = np.roll(y, -1) - y
    dx0 = x - np.roll(x, 1)
    dy0 = y - np.roll(y, 1)
    h1 = np.arctan2(dy1, dx1)
    h0 = np.arctan2(dy0, dx0)
    dtheta = np.abs((h1 - h0 + np.pi) % (2 * np.pi) - np.pi)
    dtheta = np.maximum(dtheta, 1e-6)   # avoid divide-by-zero on dead-straight runs
    ds = (np.hypot(dx1, dy1) + np.hypot(dx0, dy0)) / 2.0
    return ds / dtheta


@lru_cache(maxsize=4)
def load_spa_track_geometry(render_width_scale=7.0):
    """
    render_width_scale: cosmetic-only multiplier applied to the RENDERED
    boundary (the returned TrackBoundary) so the track is visible at
    full-circuit zoom levels -- it does NOT touch the returned
    `half_width` array, which stays the real, physically accurate
    per-point width used everywhere for physics (spa_crowd_env.py's
    out-of-bounds margin, the car-width ratio, etc). TrackBoundary is
    used ONLY by the render scripts (save_simulation_gif, render_spa.py)
    and never by any physics/collision code, so scaling it purely for
    display is safe.

    WHY THIS EXISTS: at Spa's real width (~7.9m-16.4m) drawn across a full
    ~7km circuit plot (~2500 simulation units wide), the road is a couple
    of PIXELS wide -- invisible next to a 2-3px trajectory line. 7.0x
    draws the track visibly wide (average ~68m displayed) purely for
    legibility, while corners stay geometrically undistorted (see below).

    WHY THIS CANNOT DEFORM THE LAYOUT: naively multiplying every point's
    width by a large scale can make the offset distance exceed the local
    corner's actual turn radius, which folds the offset curve back on
    itself right at the corner -- a real geometric self-intersection,
    i.e. an actual deformation of the shape (this is exactly what
    happened with the old 60m uniform buffer). We compute each point's
    local curvature radius and clamp the display width to at most 80% of
    it, so even at high render_width_scale, tight corners automatically
    back off to whatever width is geometrically safe there while
    straights get the full requested width. Nothing about the true track
    shape changes -- only how much of it we're allowed to draw before two
    edges of the SAME corner would cross.
    """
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
    # BUGFIX (the big one, from earlier): the old code always built a
    # uniform-width highway via LineString.buffer(TOTAL_HIGHWAY_WIDTH/2),
    # completely ignoring w_tr_right_m/w_tr_left_m -- real per-point track
    # width that was sitting right there in the CSV (~7.9m-16.4m depending
    # on the corner, averaging ~9.8m -- a normal F1 circuit width).
    # Fix: build the outer/inner boundary directly by offsetting each
    # centerline point along its local normal by the REAL measured width
    # at that point, instead of a uniform buffer.
    # -----------------------------------------------------------------
    has_variable_width = {'w_tr_right_m', 'w_tr_left_m'}.issubset(df.columns)

    def _offset_ring(w_left_arr, w_right_arr):
        left_x,  left_y  = x + nx * w_left_arr,  y + ny * w_left_arr
        right_x, right_y = x - nx * w_right_arr, y - ny * w_right_arr
        # Close each ring by repeating the first point.
        outer_x = np.append(left_x,  left_x[0])
        outer_y = np.append(left_y,  left_y[0])
        inner_x = np.append(right_x, right_x[0])
        inner_y = np.append(right_y, right_y[0])
        return TrackBoundary(outer_x, outer_y, inner_x, inner_y)

    if has_variable_width:
        w_right = np.array(df['w_tr_right_m'].values, dtype=np.float64)
        w_left  = np.array(df['w_tr_left_m'].values, dtype=np.float64)
        half_width = (w_right + w_left) / 2.0     # per-point array -- REAL width, used for physics

        # Curvature-safe display width: scale up for visibility, but never
        # past 90% of the local corner's own turn radius. This alone
        # prevents any SINGLE corner from folding over itself. (Two
        # different, far-apart corners that happen to pass close to each
        # other in world-space could still visually touch at extreme
        # scales -- that's now a harmless rendering sliver, not a reason
        # to reject the whole track, per the TrackBoundary docstring above.)
        #
        # NOTE: Spa's single tightest corner has a real ~7.85m curvature
        # radius (the Bus Stop chicane), so even at a large scale it can
        # only safely render up to ~15m wide (0.9 x 7.85 x 2 sides) before
        # risking a visible self-cross right at that corner -- everywhere
        # else on the circuit gets the full requested scale. That's not a
        # bug: it's an accurate reflection of that corner genuinely being
        # the tightest part of the real track.
        safe_radius  = _local_curvature_radius(x, y)
        max_offset   = 0.9 * safe_radius
        w_left_disp  = np.clip(w_left  * render_width_scale, w_left,  max_offset)
        w_right_disp = np.clip(w_right * render_width_scale, w_right, max_offset)

        track_boundary = _offset_ring(w_left_disp, w_right_disp)
    else:
        # Fallback: no width columns in this CSV. Build a uniform-width
        # ring instead (still no shapely buffer/join-style distortion).
        half_width = np.full(len(x), TOTAL_HIGHWAY_WIDTH / 2.0)
        w_uniform  = np.full(len(x), TOTAL_HIGHWAY_WIDTH / 2.0 * render_width_scale)
        track_boundary = _offset_ring(w_uniform, w_uniform)

    return x, y, track_boundary, nx, ny, half_width