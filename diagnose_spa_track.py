#!/usr/bin/env python3
"""
Diagnostic script for Spa track simulation debugging
Helps identify why the track gap persists and why the car crashes immediately
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

BASE_WORKSPACE = '/home/user/crowdnav_base_stable/crowdnav_gym'
if os.path.exists(BASE_WORKSPACE) and BASE_WORKSPACE not in sys.path:
    sys.path.insert(0, BASE_WORKSPACE)

try:
    import track_config as tc
except ImportError:
    print("❌ ERROR: Cannot import track_config module")
    print("   Make sure track_config.py is in your Python path")
    sys.exit(1)

print("\n" + "="*70)
print("🔍 SPA TRACK DIAGNOSTIC TOOL")
print("="*70 + "\n")

# Load track
print("📦 Loading track geometry...")
try:
    x, y, poly_track, nx, ny, half_width = tc.load_spa_track_geometry()
    print("   ✔ Track loaded successfully")
except Exception as e:
    print(f"   ❌ Failed to load track: {e}")
    sys.exit(1)

# Analyze coordinates
raw_x = np.array(x).flatten()
raw_y = np.array(y).flatten()

print(f"\n📊 TRACK COORDINATE ANALYSIS:")
print(f"   Total points: {len(raw_x)}")
print(f"   X range: [{raw_x.min():.2f}, {raw_x.max():.2f}]")
print(f"   Y range: [{raw_y.min():.2f}, {raw_y.max():.2f}]")
print(f"   First point: ({raw_x[0]:.2f}, {raw_y[0]:.2f})")
print(f"   Last point: ({raw_x[-1]:.2f}, {raw_y[-1]:.2f})")

# Check if loop is closed
first_to_last = np.hypot(raw_x[-1] - raw_x[0], raw_y[-1] - raw_y[0])
print(f"   Distance between first and last: {first_to_last:.2f}m")
if first_to_last < 1.0:
    print(f"   ✔ Loop is properly closed (distance < 1m)")
else:
    print(f"   ⚠️  Loop not properly closed (distance >= 1m)")

# Analyze polygon
print(f"\n📐 POLYGON ANALYSIS:")
print(f"   Exterior points: {len(list(poly_track.exterior.coords))}")
print(f"   Interior holes: {len(poly_track.interiors)}")
if len(poly_track.interiors) > 0:
    print(f"   Interior points: {len(list(poly_track.interiors[0].coords))}")

try:
    exterior_array = np.array(poly_track.exterior.coords)
    print(f"   Exterior X range: [{exterior_array[:, 0].min():.2f}, {exterior_array[:, 0].max():.2f}]")
    print(f"   Exterior Y range: [{exterior_array[:, 1].min():.2f}, {exterior_array[:, 1].max():.2f}]")
    print(f"   ✔ Polygon structure is valid")
except Exception as e:
    print(f"   ❌ Polygon error: {e}")

# Track geometry
print(f"\n🏁 TRACK GEOMETRY:")
print(f"   Half-width: {half_width:.2f}m")
print(f"   Grid size: {nx} x {ny}")

# Create visualization
print(f"\n🎨 Creating diagnostic visualization...")

fig, axes = plt.subplots(2, 2, figsize=(16, 14))

# Plot 1: Full track outline
ax = axes[0, 0]
ax.set_title("Full Track Outline (Raw Waypoints)")
ax.plot(raw_x, raw_y, 'b-', linewidth=2, label='Track waypoints')
ax.plot(raw_x[0], raw_y[0], 'go', markersize=10, label='Start')
ax.plot(raw_x[-1], raw_y[-1], 'ro', markersize=10, label='End')
ax.axis('equal')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlabel('X (meters)')
ax.set_ylabel('Y (meters)')

# Plot 2: Polygon boundaries
ax = axes[0, 1]
ax.set_title("Polygon Outer Boundary")
ext_coords = np.array(poly_track.exterior.coords)
ax.plot(ext_coords[:, 0], ext_coords[:, 1], 'r-', linewidth=2, label='Exterior')
if len(poly_track.interiors) > 0:
    int_coords = np.array(poly_track.interiors[0].coords)
    ax.plot(int_coords[:, 0], int_coords[:, 1], 'b-', linewidth=2, label='Interior (hole)')
ax.axis('equal')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlabel('X (meters)')
ax.set_ylabel('Y (meters)')

# Plot 3: Zoomed start/finish area
ax = axes[1, 0]
ax.set_title("Start/Finish Line Detail (First 100 points)")
zoom_range = min(100, len(raw_x))
ax.plot(raw_x[:zoom_range], raw_y[:zoom_range], 'b-', linewidth=2, label='Track')
ax.plot(raw_x[0], raw_y[0], 'go', markersize=15, label='Start')
ax.scatter(range(0, zoom_range, 10), raw_x[:zoom_range:10], c='red', s=50, 
          label='Waypoint markers', zorder=5)
ax.axis('equal')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlabel('X (meters)')
ax.set_ylabel('Y (meters)')

# Plot 4: Gap analysis
ax = axes[1, 1]
ax.set_title("Start/Finish Closure Analysis")

# Create closed loop visualization
x_closed = np.append(raw_x, raw_x[0])
y_closed = np.append(raw_y, raw_y[0])

ax.plot(x_closed, y_closed, 'b-', linewidth=2.5, label='Closed loop (synthetic)')
ax.plot(raw_x[-100:], raw_y[-100:], 'r-', linewidth=3, alpha=0.7, label='Last 100 points')
ax.plot(raw_x[:100], raw_y[:100], 'g-', linewidth=3, alpha=0.7, label='First 100 points')
ax.plot(raw_x[-1], raw_y[-1], 'rs', markersize=12, label='Last point')
ax.plot(raw_x[0], raw_y[0], 'g^', markersize=12, label='First point')

# Draw connecting line
ax.plot([raw_x[-1], raw_x[0]], [raw_y[-1], raw_y[0]], 'k--', linewidth=2, label='Closure connection')

ax.axis('equal')
ax.grid(True, alpha=0.3)
ax.legend(loc='best')
ax.set_xlabel('X (meters)')
ax.set_ylabel('Y (meters)')

plt.tight_layout()
diag_file = 'spa_diagnostic.png'
plt.savefig(diag_file, dpi=100)
print(f"   ✔ Diagnostic image saved to '{diag_file}'")

# Generate summary report
print(f"\n" + "="*70)
print("📋 DIAGNOSTIC SUMMARY:")
print("="*70)

issues = []

# Check 1: Loop closure
if first_to_last >= 1.0:
    issues.append("❌ Track loop not properly closed")
else:
    print("✔ Track loop is properly closed")

# Check 2: Track continuity
diffs = np.sqrt((np.diff(raw_x)**2 + np.diff(raw_y)**2))
large_gaps = np.where(diffs > 10.0)[0]
if len(large_gaps) > 0:
    issues.append(f"⚠️  Found {len(large_gaps)} large gaps (>10m) between consecutive points")
    print(f"⚠️  Warning: {len(large_gaps)} large gaps detected")
else:
    print("✔ Track continuity is good (no large gaps)")

# Check 3: Polygon validity
if poly_track.is_valid:
    print("✔ Polygon structure is valid")
else:
    issues.append("❌ Polygon structure is invalid")

# Check 4: Polygon area
area = poly_track.area
if area > 0:
    print(f"✔ Polygon has positive area: {area:,.0f} sq meters")
else:
    issues.append("❌ Polygon area is zero or negative")

# Check 5: Convexity (informational)
print(f"✔ Polygon bounds: ({poly_track.bounds[0]:.0f}, {poly_track.bounds[1]:.0f}) to "
      f"({poly_track.bounds[2]:.0f}, {poly_track.bounds[3]:.0f})")

print("\n" + "="*70)
if issues:
    print("🚨 ISSUES DETECTED:")
    for issue in issues:
        print(f"   {issue}")
    print("\nRECOMMENDATIONS:")
    print("   1. Check track_config.py - verify load_spa_track_geometry() output")
    print("   2. Ensure polygon exterior and interior rings are correct")
    print("   3. Verify track coordinates are not inverted or scaled incorrectly")
else:
    print("✅ ALL CHECKS PASSED - Track geometry appears valid")

print("\n" + "="*70 + "\n")

# Collision detection test
print("🔬 TESTING COLLISION DETECTION LOGIC:\n")

CORRIDOR_HALF_WIDTH = 4.5 / 2.0
VEHICLE_RADIUS = 1.0 / 2.0

# Test point on track
test_x, test_y = raw_x[50], raw_y[50]

# Find nearest waypoint
distances = np.sqrt((raw_x - test_x)**2 + (raw_y - test_y)**2)
nearest_idx = np.argmin(distances)
nearest_dist = distances[nearest_idx]

print(f"Test point: ({test_x:.2f}, {test_y:.2f})")
print(f"Nearest waypoint: {nearest_idx} at distance {nearest_dist:.4f}m")
print(f"Corridor half-width: {CORRIDOR_HALF_WIDTH:.2f}m")
print(f"Vehicle radius: {VEHICLE_RADIUS:.2f}m")
print(f"Is out of bounds? {(nearest_dist + VEHICLE_RADIUS) > CORRIDOR_HALF_WIDTH}")

print("\n" + "="*70)
print("✔ Diagnostic complete. Check 'spa_diagnostic.png' for visualizations.\n")