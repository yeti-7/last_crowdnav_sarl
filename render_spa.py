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
# PERF FIX: was 1 (renders every single 0.05s sim step -> for a 5000-step
# episode that's 5000 output frames, each triggering a full-canvas redraw
# because the camera follows the car and ax.set_xlim/ylim is called every
# frame). FRAME_SKIP=3 cuts that to ~1667 frames with barely any visible
# difference in playback smoothness (still >8fps of underlying motion at
# 25fps output), and is one of the biggest single wins for render time.
FRAME_SKIP    = 3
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
    # BUGFIX: track_config.py's load_spa_track_geometry() now returns a
    # plain TrackBoundary object (.exterior_x/_y, .interior_x/_y,
    # .has_interior), not a shapely Polygon -- this file was still using
    # the old .exterior.coords/.interiors API, which no longer exists.
    x_center, y_center, track_boundary, nx, ny, half_width = tc.load_spa_track_geometry()
    xo, yo = track_boundary.exterior_x, track_boundary.exterior_y

    if track_boundary.has_interior:
        xi, yi = track_boundary.interior_x, track_boundary.interior_y
    else:
        xi, yi = np.array([]), np.array([])

    # ── Figure layout ─────────────────────────────────────────
    # PERF FIX: dpi 100 -> 85 and slightly smaller canvas. Rendering/encoding
    # cost scales with total pixel count, so this is a meaningful, mostly-
    # invisible speedup, especially with FFMpegWriter's higher 3500 bitrate.
    has_reward = reward_history is not None and len(reward_history) > 0
    if has_reward:
        fig = plt.figure(figsize=(13, 7.3), dpi=85)
        gs  = gridspec.GridSpec(2, 2, figure=fig,
                                 width_ratios=[3, 1],
                                 height_ratios=[3, 1],
                                 hspace=0.35, wspace=0.25)
        ax        = fig.add_subplot(gs[:, 0])    # main track view
        ax_reward = fig.add_subplot(gs[0, 1])    # reward curve
        ax_speed  = fig.add_subplot(gs[1, 1])    # speed gauge
    else:
        fig, ax = plt.subplots(figsize=(10, 7.3), dpi=85)

    ax.set_facecolor('#fafafa')

    # ── Draw track surface ────────────────────────────────────
    ax.fill(xo, yo, color=tc.COLOR_ROAD, alpha=1.0, zorder=1)
    if len(xi) > 0:
        ax.fill(xi, yi, color='#fafafa', alpha=1.0, zorder=2)

    plot_clean_boundaries(ax, xo, yo, tc.COLOR_OUTER_WALL)
    if len(xi) > 0:
        plot_clean_boundaries(ax, xi, yi, tc.COLOR_INNER_WALL)

    # ── Start/finish chequered boxes ─────────────────────────
    # half_width is now a real per-point array (Spa.csv width varies by
    # corner), so use the width AT the start/finish line, not a track-wide
    # scalar, for how wide the chequered pattern should span.
    start_half_width  = float(half_width[0]) if hasattr(half_width, '__len__') else float(half_width)
    start_x, start_y = x_center[0], y_center[0]
    next_x,  next_y  = x_center[2], y_center[2]
    track_heading     = np.arctan2(next_y - start_y, next_x - start_x)
    perp_heading      = track_heading + np.pi / 2.0
    track_total_width = start_half_width * 2.0
    box_w             = 2.0
    box_h             = track_total_width / 12.0

    for row in range(2):
        for col in range(12):
            span_dist = (col * box_h) - start_half_width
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

    # ── Speed-coloured trail ─────────────────────────────────────────────
    # PERF FIX (this was the #1 cause of slow/laggy MP4 rendering): the old
    # code created ONE separate matplotlib Line2D artist PER FRAME (for a
    # 5000-frame trajectory that's 5000 live artists on the same Axes).
    # With blit=False, matplotlib redraws every artist on the canvas on
    # every single frame, so revealing them one at a time made total render
    # cost grow roughly with n_frames^2 -- and each artist also costs real
    # Python/matplotlib memory, which matters a lot on an 8GB machine.
    # A single matplotlib.collections.LineCollection holding every segment
    # (colours baked in up front) is ONE artist. We grow how much of it is
    # visible each frame with .set_segments()/.set_colors(), which is a
    # cheap array operation instead of hundreds/thousands of artist redraws.
    from matplotlib.collections import LineCollection
    all_segments = []
    seg_colors   = []
    for i in range(1, n_frames):
        ratio = speeds[i] / max_speed
        all_segments.append([sampled_trajectory[i - 1], sampled_trajectory[i]])
        seg_colors.append(speed_colour(ratio))
    speed_trail = LineCollection([], linewidths=2.0, zorder=5)
    ax.add_collection(speed_trail)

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

        # Reveal trail segments up to this frame (one cheap array update,
        # not N individual artist updates)
        upto = min(frame_idx, len(all_segments))
        speed_trail.set_segments(all_segments[:upto])
        speed_trail.set_colors(seg_colors[:upto])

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