import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
import matplotlib.gridspec as gridspec
import track_config as tc
import os

# ============================================================
# UPGRADE v2.0 — render_spa.py
#   1. Speed-colour-coded trail (green=fast → red=slow)
#   2. Richer HUD: speed in m/s + km/h, heading, lap progress
#   3. Live heading direction arrow on the car
#   4. Reward history panel (loads reward_history.npy)
#   5. Lap sector marker (S/F line annotation)
#   6. Dual export: MP4 + GIF (optional, toggle below)
#   7. Clean boundary renderer (preserves original fix)
# ============================================================

EXPORT_GIF    = False   # set True to also save a .gif alongside the .mp4
FRAME_SKIP    = 1       # increase to 2/3 to speed up long trajectories
VIEW_WINDOW   = 80.0    # camera follow window half-size (metres)


def plot_clean_boundaries(ax_canvas, x_arr, y_arr, color_stroke):
    """Split-safe polyline — kills the red closing artifact."""
    if len(x_arr) == 0:
        return
    current_x, current_y = [x_arr[0]], [y_arr[0]]
    for i in range(1, len(x_arr)):
        dist = np.hypot(x_arr[i] - x_arr[i-1], y_arr[i] - y_arr[i-1])
        if dist > 20.0:
            ax_canvas.plot(current_x, current_y, color=color_stroke,
                           linewidth=3.0, zorder=3)
            current_x, current_y = [x_arr[i]], [y_arr[i]]
        else:
            current_x.append(x_arr[i])
            current_y.append(y_arr[i])
    if len(current_x) > 1:
        ax_canvas.plot(current_x, current_y, color=color_stroke,
                       linewidth=3.0, zorder=3)


def speed_colour(ratio):
    """Map normalised speed [0,1] to a red→yellow→green hex colour."""
    ratio = float(np.clip(ratio, 0.0, 1.0))
    if ratio < 0.5:
        r = 255
        g = int(255 * ratio * 2)
    else:
        r = int(255 * (1 - ratio) * 2)
        g = 255
    return f'#{r:02x}{g:02x}00'


def main():
    # ── Load trajectory ───────────────────────────────────────
    if not os.path.exists('trajectory.npy'):
        print("❌ ERROR: No 'trajectory.npy' found. Run your training script first!")
        return

    print("🎬 Loading simulation trajectory from disk...")
    robot_trajectory = np.load('trajectory.npy')
    sampled_trajectory = robot_trajectory[::FRAME_SKIP]
    n_frames = len(sampled_trajectory)

    # UPGRADE: load reward history if available
    reward_history = None
    if os.path.exists('reward_history.npy'):
        reward_history = np.load('reward_history.npy')
        print(f"   Reward history loaded: {len(reward_history)} episodes")

    # ── Pre-compute per-frame speed ───────────────────────────
    dt_per_frame = 0.05 * FRAME_SKIP   # env time_step × skip
    speeds = np.zeros(n_frames)
    for i in range(1, n_frames):
        dx = sampled_trajectory[i][0] - sampled_trajectory[i-1][0]
        dy = sampled_trajectory[i][1] - sampled_trajectory[i-1][1]
        speeds[i] = np.hypot(dx, dy) / max(dt_per_frame, 1e-6)
    max_speed = max(speeds.max(), 1.0)
    print(f"   Peak speed : {max_speed:.1f} m/s  ({max_speed * 3.6:.0f} km/h)")

    # ── Pre-compute per-frame heading ─────────────────────────
    headings = np.zeros(n_frames)
    for i in range(1, n_frames):
        dx = sampled_trajectory[i][0] - sampled_trajectory[i-1][0]
        dy = sampled_trajectory[i][1] - sampled_trajectory[i-1][1]
        headings[i] = np.arctan2(dy, dx)

    # ── Track geometry ────────────────────────────────────────
    x_center, y_center, poly_track, nx, ny, half_width = tc.load_spa_track_geometry()
    exterior_coords = np.array(poly_track.exterior.coords)
    xo, yo = exterior_coords[:, 0], exterior_coords[:, 1]

    if len(poly_track.interiors) > 0:
        interior_coords = np.array(poly_track.interiors[0].coords)
        xi, yi = interior_coords[:, 0], interior_coords[:, 1]
    else:
        xi, yi = np.array([]), np.array([])

    # ── Figure layout ─────────────────────────────────────────
    has_reward = reward_history is not None and len(reward_history) > 0
    if has_reward:
        fig = plt.figure(figsize=(16, 9), dpi=100)
        gs  = gridspec.GridSpec(2, 2, figure=fig,
                                 width_ratios=[3, 1],
                                 height_ratios=[3, 1],
                                 hspace=0.35, wspace=0.25)
        ax        = fig.add_subplot(gs[:, 0])    # main track view
        ax_reward = fig.add_subplot(gs[0, 1])    # reward curve
        ax_speed  = fig.add_subplot(gs[1, 1])    # speed gauge
    else:
        fig, ax = plt.subplots(figsize=(12, 9), dpi=100)

    ax.set_facecolor('#fafafa')

    # ── Draw track surface ────────────────────────────────────
    ax.fill(xo, yo, color='#212932', alpha=1.0, zorder=1)
    if len(xi) > 0:
        ax.fill(xi, yi, color='#fafafa', alpha=1.0, zorder=2)

    plot_clean_boundaries(ax, xo, yo, '#ff3333')
    if len(xi) > 0:
        plot_clean_boundaries(ax, xi, yi, '#ff3333')

    # ── Start/finish chequered boxes ─────────────────────────
    start_x, start_y = x_center[0], y_center[0]
    next_x,  next_y  = x_center[2], y_center[2]
    track_heading     = np.arctan2(next_y - start_y, next_x - start_x)
    perp_heading      = track_heading + np.pi / 2.0
    track_total_width = half_width * 2.0
    box_w             = 2.0
    box_h             = track_total_width / 12.0

    for row in range(2):
        for col in range(12):
            span_dist = (col * box_h) - half_width
            row_dist  = (row * box_w) - (box_w / 2.0)
            b_x = start_x + row_dist * np.cos(track_heading) + span_dist * np.cos(perp_heading)
            b_y = start_y + row_dist * np.sin(track_heading) + span_dist * np.sin(perp_heading)
            color = '#ffffff' if (row + col) % 2 == 0 else '#111111'
            rect  = patches.Rectangle(
                (b_x, b_y), box_w, box_h,
                angle=np.degrees(track_heading),
                facecolor=color, edgecolor='none',
                zorder=4, alpha=1.0
            )
            ax.add_patch(rect)

    # UPGRADE: S/F sector label
    ax.text(start_x + 8, start_y + 8, 'S/F', color='white',
            fontsize=8, fontweight='bold', zorder=6, alpha=0.8)

    # ── Speed-coloured trail (pre-built line objects, revealed per frame) ──
    trail_lines = []
    seg_size    = 3   # points per segment (overlap for smooth appearance)
    for i in range(1, n_frames):
        ratio = speeds[i] / max_speed
        color = speed_colour(ratio)
        seg_x = sampled_trajectory[max(0, i - seg_size):i + 1, 0]
        seg_y = sampled_trajectory[max(0, i - seg_size):i + 1, 1]
        line, = ax.plot(seg_x, seg_y, color=color, linewidth=2.0,
                         alpha=0.0, zorder=5)
        trail_lines.append(line)

    # ── Robot body + heading arrow ─────────────────────────────
    init_x = sampled_trajectory[0][0] if n_frames > 0 else x_center[0]
    init_y = sampled_trajectory[0][1] if n_frames > 0 else y_center[0]

    robot_body = patches.Circle(
        (init_x, init_y), radius=2.5,
        facecolor='#007eff', edgecolor='black', linewidth=1.5, zorder=7
    )
    ax.add_patch(robot_body)

    # UPGRADE: heading arrow (white arrow showing car direction)
    heading_dx = 6.0 * np.cos(headings[0])
    heading_dy = 6.0 * np.sin(headings[0])
    heading_arrow = ax.annotate(
        '', xy=(init_x + heading_dx, init_y + heading_dy),
        xytext=(init_x, init_y),
        arrowprops=dict(arrowstyle='->', color='white', lw=2.0),
        zorder=8
    )

    # ── HUD text ───────────────────────────────────────────────
    telemetry_text = ax.text(
        0.02, 0.98, '',
        transform=ax.transAxes, fontsize=10, fontweight='bold',
        verticalalignment='top',
        bbox=dict(facecolor='#111111', alpha=0.85,
                  edgecolor='#444444', boxstyle='round,pad=0.5'),
        color='white'
    )

    # UPGRADE: speed colour legend
    legend_x, legend_y = 0.02, 0.28
    for i, (label, ratio) in enumerate([('fast', 1.0), ('mid', 0.5), ('slow', 0.0)]):
        ax.add_patch(patches.Rectangle(
            (legend_x, legend_y - i * 0.045), 0.025, 0.03,
            transform=ax.transAxes,
            facecolor=speed_colour(ratio),
            edgecolor='none', zorder=9
        ))
        ax.text(
            legend_x + 0.032, legend_y - i * 0.045 + 0.012,
            label, transform=ax.transAxes,
            fontsize=8, color='#333333', va='center'
        )

    ax.axis('equal')
    ax.set_title(
        "Spa-Francorchamps — Gym Kinematic Simulation v2.0",
        fontsize=11, fontweight='bold'
    )

    # ── Reward history panel ──────────────────────────────────
    if has_reward:
        ax_reward.plot(reward_history, color='#007eff', linewidth=1.0, alpha=0.8)
        ax_reward.axhline(y=0, color='#999999', linewidth=0.5, linestyle='--')
        ax_reward.set_title("Reward history", fontsize=9, fontweight='bold')
        ax_reward.set_xlabel("Episode", fontsize=8)
        ax_reward.set_ylabel("Total reward", fontsize=8)
        ax_reward.set_facecolor('#fafafa')
        ax_reward.grid(True, alpha=0.25)
        reward_vline = ax_reward.axvline(x=0, color='#ff6600', linewidth=1.5, alpha=0.8)

        # speed gauge
        ax_speed.set_xlim(0, max_speed * 3.6 + 5)
        ax_speed.set_ylim(0, 1)
        ax_speed.set_facecolor('#111111')
        ax_speed.set_title("Speed", fontsize=9, fontweight='bold', color='white')
        ax_speed.tick_params(colors='white', labelsize=7)
        ax_speed.spines[:].set_color('#444444')
        speed_bar = ax_speed.barh(
            [0.5], [0], height=0.5,
            color='#00ff00', align='center'
        )[0]
        speed_label = ax_speed.text(
            0.5, 0.5, '0 km/h',
            transform=ax_speed.transAxes,
            ha='center', va='center',
            fontsize=10, fontweight='bold', color='white'
        )

    # ── Animation update ──────────────────────────────────────
    def update(frame_idx):
        if n_frames == 0:
            return

        cx, cy = sampled_trajectory[frame_idx]
        spd    = speeds[frame_idx]
        hdg    = headings[frame_idx]

        # Reveal trail segments up to this frame
        for i in range(min(frame_idx, len(trail_lines))):
            trail_lines[i].set_alpha(0.9)

        # Move robot body
        robot_body.center = (cx, cy)

        # UPGRADE: update heading arrow
        arrow_len = 7.0
        heading_arrow.set_position((cx, cy))
        heading_arrow.xy = (cx + arrow_len * np.cos(hdg),
                            cy + arrow_len * np.sin(hdg))

        # Camera follow
        ax.set_xlim(cx - VIEW_WINDOW, cx + VIEW_WINDOW)
        ax.set_ylim(cy - VIEW_WINDOW, cy + VIEW_WINDOW)

        # UPGRADE: richer HUD
        progress_pct = frame_idx / max(n_frames - 1, 1) * 100.0
        heading_deg  = np.degrees(hdg)
        telemetry_text.set_text(
            f"FRAME    : {frame_idx:05d}\n"
            f"POS      : X:{cx:.1f}  Y:{cy:.1f}\n"
            f"SPEED    : {spd:.1f} m/s  ({spd * 3.6:.0f} km/h)\n"
            f"HEADING  : {heading_deg:.1f}°\n"
            f"PROGRESS : {progress_pct:.1f}%\n"
            f"STATUS   : Race Active"
        )

        # UPGRADE: reward + speed panels
        if has_reward and len(reward_history) > 0:
            ep_idx = int(progress_pct / 100.0 * (len(reward_history) - 1))
            reward_vline.set_xdata([ep_idx])

            spd_kmh = spd * 3.6
            speed_bar.set_width(spd_kmh)
            color = speed_colour(spd / max_speed)
            speed_bar.set_color(color)
            speed_label.set_text(f'{spd_kmh:.0f} km/h')

    # ── Output file naming ────────────────────────────────────
    counter = 1
    while os.path.exists(f"spa_simulation_{counter}.mp4"):
        counter += 1
    output_mp4 = f"spa_simulation_{counter}.mp4"

    # ── Render MP4 ────────────────────────────────────────────
    writer = animation.FFMpegWriter(
        fps=25,
        metadata=dict(artist='Bishal Shrestha', title='Spa RL Simulation v2.0'),
        bitrate=3500,                    # UPGRADE: higher bitrate for sharper video
        extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p']
    )
    ani = animation.FuncAnimation(
        fig, update,
        frames=max(1, n_frames),
        blit=False
    )

    print(f"🎬 Rendering MP4 → {output_mp4} ...")
    ani.save(output_mp4, writer=writer)
    plt.clf()
    plt.close(fig)
    print(f"✔ MP4 saved  : {os.path.abspath(output_mp4)}")

    # UPGRADE: optional GIF export
    if EXPORT_GIF:
        output_gif = output_mp4.replace('.mp4', '.gif')
        print(f"🎬 Also saving GIF → {output_gif} ...")
        # Re-run with pillow writer (separate fig to avoid state issues)
        fig2, ax2 = plt.subplots(figsize=(10, 8), dpi=80)
        ax2.set_facecolor('#fafafa')
        ax2.fill(xo, yo, color='#212932', alpha=1.0)
        if len(xi) > 0:
            ax2.fill(xi, yi, color='#fafafa', alpha=1.0)
        plot_clean_boundaries(ax2, xo, yo, '#ff3333')
        gif_line, = ax2.plot([], [], color='#00ff00', linewidth=1.5)
        gif_dot   = patches.Circle((init_x, init_y), radius=2.5,
                                    facecolor='#007eff', edgecolor='black', zorder=7)
        ax2.add_patch(gif_dot)
        ax2.axis('equal')
        ax2.set_title("Spa-Francorchamps v2.0", fontsize=9, fontweight='bold')

        def update_gif(fi):
            cx, cy = sampled_trajectory[fi]
            gif_line.set_data(sampled_trajectory[:fi+1, 0], sampled_trajectory[:fi+1, 1])
            gif_dot.center = (cx, cy)
            ax2.set_xlim(cx - VIEW_WINDOW, cx + VIEW_WINDOW)
            ax2.set_ylim(cy - VIEW_WINDOW, cy + VIEW_WINDOW)

        ani2 = animation.FuncAnimation(fig2, update_gif, frames=n_frames, blit=False)
        ani2.save(output_gif, writer='pillow', fps=20)
        plt.close(fig2)
        print(f"✔ GIF saved  : {os.path.abspath(output_gif)}")


if __name__ == "__main__":
    main()