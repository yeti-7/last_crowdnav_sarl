import os
import numpy as np
import matplotlib.pyplot as plt
import track_config as tc

def main():
    if not os.path.exists('trajectory.npy'):
        print("❌ ERROR: No 'trajectory.npy' found. Run your simulation script first!")
        return

    print("📊 Loading driven trajectory dataset...")
    trajectory = np.load('trajectory.npy')
    steps = np.arange(len(trajectory))

    print("🎨 Compiling academic telemetry report sheets...")
    x_center, y_center, poly_track, nx, ny, half_width = tc.load_spa_track_geometry()
    xo, yo = poly_track.exterior.xy

    # Initialize a 2-panel professional sub-plot layout grid
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), dpi=100)
    fig.suptitle("PROJECT BEAST: Spa-Francorchamps Kinematic Simulation Report", 
                 fontsize=14, fontweight='bold', y=0.98)

    # -------------------------------------------------------------------------
    # PANEL 1: GLOBAL LAYOUT TRAJECTORY MAP
    # -------------------------------------------------------------------------
    ax1.set_facecolor('#fafafa')
    # Draw asphalt road boundaries
    ax1.fill(xo, yo, color='#2c3e50', alpha=0.95, label='Asphalt Track Limits', zorder=1)
    
    if len(poly_track.interiors) > 0:
        xi, yi = poly_track.interiors[0].xy
        ax1.fill(xi, yi, color='#fafafa', zorder=2)
        ax1.plot(xi, yi, color='#e74c3c', linewidth=1.0, zorder=3)
        
    ax1.plot(xo, yo, color='#e74c3c', linewidth=1.0, zorder=3)

    # Plot the full continuous trajectory driven by the CrowdNav agent
    ax1.plot(trajectory[:, 0], trajectory[:, 1], color='#f1c40f', 
             linewidth=1.8, label='Driven Trajectory Trail', zorder=4)

    # Highlight the precise start/finish line location anchor
    ax1.scatter(trajectory[0, 0], trajectory[0, 1], color='#2ecc71', 
                s=80, edgecolors='black', label='Start Grid (Index 0)', zorder=5)

    ax1.axis('equal')
    ax1.set_title("Global Circuit Mapping & Boundary Verification", fontsize=11, fontweight='bold')
    ax1.set_xlabel("Global X Coordinates (meters)", fontsize=9)
    ax1.set_ylabel("Global Y Coordinates (meters)", fontsize=9)
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(True, linestyle=':', alpha=0.5)

    # -------------------------------------------------------------------------
    # PANEL 2: ZOOMED APEX RESOLUTION (First 1,500 steps to check steering)
    # -------------------------------------------------------------------------
    ax2.set_facecolor('#fafafa')
    ax2.fill(xo, yo, color='#34495e', alpha=0.95, zorder=1)
    if len(poly_track.interiors) > 0:
        ax2.fill(xi, yi, color='#fafafa', zorder=2)
        ax2.plot(xi, yi, color='#e74c3c', linewidth=1.0, zorder=3)
    ax2.plot(xo, yo, color='#e74c3c', linewidth=1.0, zorder=3)

    # Draw the driven track lines for a specific complex cornering sequence
    ax2.plot(trajectory[:1500, 0], trajectory[:1500, 1], color='#f1c40f', 
             linewidth=2.5, marker='o', markersize=2, markevery=5, label='Kinematic Path Evolution')

    # Focus window explicitly on the first sector layout section
    cx, cy = trajectory[500]
    VIEW_WINDOW = 400.0
    ax2.set_xlim(cx - VIEW_WINDOW, cx + VIEW_WINDOW)
    ax2.set_ylim(cy - VIEW_WINDOW, cy + VIEW_WINDOW)
    
    ax2.set_title("Micro-Apex Telemetry: Sector 1 Cornering Analysis", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Local X Coordinates (meters)", fontsize=9)
    ax2.set_ylabel("Local Y Coordinates (meters)", fontsize=9)
    ax2.legend(loc='upper right', fontsize=8)
    ax2.grid(True, linestyle=':', alpha=0.5)

    # Save directly out as a crisp vector PDF document ready for print
    output_pdf = 'Spa_Simulation_Report.pdf'
    plt.tight_layout()
    plt.savefig(output_pdf, bbox_inches='tight', format='pdf')
    plt.close(fig)
    
    print(f"\n=======================================================")
    print(f"✔ SUCCESS: Academic Report sheet generated successfully!")
    print(f"📄 Exported Document File: {output_pdf}")
    print(f"=======================================================\n")

if __name__ == "__main__":
    main()