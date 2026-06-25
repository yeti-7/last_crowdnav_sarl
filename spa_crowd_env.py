import sys
import os

BASE_WORKSPACE = '/home/user/crowdnav_base_stable/crowdnav_gym'
if os.path.exists(BASE_WORKSPACE) and BASE_WORKSPACE not in sys.path:
    sys.path.insert(0, BASE_WORKSPACE)

import gym
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from crowd_sim.envs.crowd_sim import CrowdSim
import track_config as tc

# ============================================================
# UPGRADE v2.0 — SpaCircuitEnv
#   1. Real observation vector (normalized, 8-dim)
#   2. Quadratic + smoothness reward shaping
#   3. Velocity acceleration constraint (no instant top-speed)
#   4. Heading-history buffer for smoothness penalty
#   5. Richer GIF: speed HUD, heading arrow, lap counter
# ============================================================

class MockPolicy:
    def __init__(self):
        self.multiagent_training = False


class SpaCircuitEnv(CrowdSim):
    def __init__(self):
        super().__init__()
        x, y, self.poly_track, self._nx, self._ny, self._half_width = tc.load_spa_track_geometry()

        raw_x = np.array(x).flatten()
        raw_y = np.array(y).flatten()
        if len(raw_x) > 2 and np.hypot(raw_x[-1] - raw_x[0], raw_y[-1] - raw_y[0]) < 1.0:
            self._track_x = raw_x[:-1]
            self._track_y = raw_y[:-1]
        else:
            self._track_x = raw_x
            self._track_y = raw_y

        start_x, start_y = self._track_x[0], self._track_y[0]
        end_x, end_y     = self._track_x[-1], self._track_y[-1]
        gap_distance     = np.hypot(end_x - start_x, end_y - start_y)

        if gap_distance > 1.0:
            num_transition_points = int(gap_distance * 2)
            for i in range(1, num_transition_points + 1):
                t        = i / (num_transition_points + 1)
                smooth_t = t * t * (3 - 2 * t)
                interp_x = (1 - smooth_t) * end_x + smooth_t * start_x
                interp_y = (1 - smooth_t) * end_y + smooth_t * start_y
                self._track_x = np.append(self._track_x, interp_x)
                self._track_y = np.append(self._track_y, interp_y)

        self._track_x = np.append(self._track_x, self._track_x[0])
        self._track_y = np.append(self._track_y, self._track_y[0])

        self.time_step           = 0.05
        self.CORRIDOR_HALF_WIDTH = 10.0
        self.VEHICLE_RADIUS      = 0.25

        # UPGRADE: acceleration model
        self._max_accel   = 5.0    # m/s² per step
        self._current_speed = 15.0

        # UPGRADE: heading history for smoothness penalty
        self._prev_omega = 0.0

        if hasattr(self, 'config') and hasattr(self.config, 'sim'):
            self.config.sim.human_num = 0

    # ----------------------------------------------------------
    # UPGRADE: observation_space property for gym compliance
    # ----------------------------------------------------------
    @property
    def observation_space(self):
        return gym.spaces.Box(
            low  = np.array([-1, -1, 0, -1, -1, -1, -1, 0], dtype=np.float32),
            high = np.array([ 1,  1, 1,  1,  1,  1,  1, 1], dtype=np.float32),
        )

    @property
    def action_space(self):
        return gym.spaces.Box(
            low  = np.array([ 5.0, -1.5], dtype=np.float32),
            high = np.array([25.0,  1.5], dtype=np.float32),
        )

    def reset(self, phase='test', test_case=None, number=None):
        if not hasattr(self, 'robot') or self.robot is None:
            from crowd_sim.envs.utils.robot import Robot
            if hasattr(self, 'config'):
                self.robot = Robot(self.config, 'robot')

        if hasattr(self, 'robot') and self.robot is not None:
            if not hasattr(self.robot, 'policy') or self.robot.policy is None:
                self.robot.policy = MockPolicy()

        self.humans  = []
        self.states  = []

        num_waypoints = len(self._track_x)
        if phase == 'train':
            spawn_idx = np.random.randint(0, num_waypoints)
        else:
            spawn_idx = num_waypoints - 20

        self.closest_idx      = spawn_idx
        self.env_step_counter = 0

        # UPGRADE: reset internal speed state
        self._current_speed = 15.0
        self._prev_omega    = 0.0

        if hasattr(self, 'robot') and self.robot is not None:
            self.robot.px     = self._track_x[spawn_idx]
            self.robot.py     = self._track_y[spawn_idx]
            target_heading_idx = (spawn_idx + 10) % num_waypoints
            initial_heading    = np.arctan2(
                self._track_y[target_heading_idx] - self._track_y[spawn_idx],
                self._track_x[target_heading_idx] - self._track_x[spawn_idx]
            )
            self.robot.vx     = self._current_speed * np.cos(initial_heading)
            self.robot.vy     = self._current_speed * np.sin(initial_heading)
            self.robot.radius = self.VEHICLE_RADIUS
            self.robot.v_pref = 25.0
            self.robot.theta  = initial_heading
            self.robot.policy.multiagent_training = False

        return self._build_obs(0.0, 0.0, 0.0)

    # ----------------------------------------------------------
    # UPGRADE: build_obs — real 8-dim normalized observation
    #   [0] deviation from centerline (normalized)
    #   [1] heading error (normalized)
    #   [2] current speed (normalized)
    #   [3] cos(heading_error)  — alignment quality
    #   [4] sin(heading_error)  — turn direction hint
    #   [5] curvature lookahead — how bent the track is ahead
    #   [6] omega jerk          — smoothness signal
    #   [7] track progress      — fraction of lap completed
    # ----------------------------------------------------------
    def _build_obs(self, deviation, heading_error, nn_omega):
        num_waypoints = len(self._track_x)

        # curvature: angle change over next 20 waypoints
        idx_a    = (self.closest_idx + 5)  % num_waypoints
        idx_b    = (self.closest_idx + 20) % num_waypoints
        idx_c    = (self.closest_idx + 35) % num_waypoints
        h_near   = np.arctan2(self._track_y[idx_b] - self._track_y[idx_a],
                               self._track_x[idx_b] - self._track_x[idx_a])
        h_far    = np.arctan2(self._track_y[idx_c] - self._track_y[idx_b],
                               self._track_x[idx_c] - self._track_x[idx_b])
        curvature = ((h_far - h_near + np.pi) % (2 * np.pi) - np.pi) / np.pi

        omega_jerk = np.clip((nn_omega - self._prev_omega) / 0.1, -1.0, 1.0)

        obs = np.array([
            np.clip(deviation / self.CORRIDOR_HALF_WIDTH, -1.0, 1.0),
            np.clip(heading_error / np.pi, -1.0, 1.0),
            np.clip(self._current_speed / 25.0, 0.0, 1.0),
            np.cos(heading_error),
            np.sin(heading_error),
            curvature,
            omega_jerk,
            self.closest_idx / max(1, num_waypoints - 1),
        ], dtype=np.float32)
        return obs

    def step(self, action):
        dt                    = self.time_step
        self.env_step_counter += 1

        if hasattr(action, 'v') and hasattr(action, 'r'):
            v_input = action.v
            w_input = action.r
        elif isinstance(action, (list, np.ndarray)) and len(action) >= 2:
            v_input = action[0]
            w_input = action[1]
        else:
            v_input = getattr(action, 'vx', 15.0)
            w_input = getattr(action, 'r', 0.0)

        # UPGRADE: acceleration-limited speed (no instant top-speed from spawn)
        target_v     = np.clip(np.abs(float(v_input)), 5.0, 25.0)
        delta_v      = np.clip(target_v - self._current_speed,
                                -self._max_accel * dt,
                                 self._max_accel * dt)
        self._current_speed += delta_v
        nn_v   = self._current_speed
        nn_omega = np.clip(float(w_input), -1.5, 1.5)

        self.robot.theta += nn_omega * dt
        self.robot.theta  = (self.robot.theta + np.pi) % (2 * np.pi) - np.pi

        self.robot.px += nn_v * np.cos(self.robot.theta) * dt
        self.robot.py += nn_v * np.sin(self.robot.theta) * dt
        self.robot.vx  = nn_v * np.cos(self.robot.theta)
        self.robot.vy  = nn_v * np.sin(self.robot.theta)

        num_waypoints  = len(self._track_x)
        search_window  = np.arange(self.closest_idx - 10,
                                    self.closest_idx + 40) % num_waypoints
        distances      = np.hypot(
            self._track_x[search_window] - self.robot.px,
            self._track_y[search_window] - self.robot.py
        )
        min_dist_local_idx = np.argmin(distances)
        self.closest_idx   = search_window[min_dist_local_idx]
        deviation          = distances[min_dist_local_idx]

        idx_next      = (self.closest_idx + 5) % num_waypoints
        track_heading = np.arctan2(
            self._track_y[idx_next] - self._track_y[self.closest_idx],
            self._track_x[idx_next] - self._track_x[self.closest_idx]
        )
        heading_error = (self.robot.theta - track_heading + np.pi) % (2 * np.pi) - np.pi
        progress_v    = nn_v * np.cos(heading_error)

        margin         = self.CORRIDOR_HALF_WIDTH
        is_out_of_bounds = bool((deviation + self.VEHICLE_RADIUS) > margin)
        is_wrong_way     = bool(np.cos(heading_error) < 0.0)

        if self.env_step_counter < 5:
            is_out_of_bounds = False
            is_wrong_way     = False

        if is_out_of_bounds:
            r_boundary = -100.0
            done       = True
        elif is_wrong_way:
            r_boundary = -50.0
            done       = True
        else:
            r_boundary = 0.0
            done       = False

        # UPGRADE: quadratic centering penalty + steering smoothness
        r_speed      =  5.0 * (progress_v / 15.0)
        r_center     = -0.4 * (deviation / self.CORRIDOR_HALF_WIDTH) ** 2
        r_smoothness = -0.08 * abs(nn_omega - self._prev_omega)   # penalize jerk
        r_speed_bonus = 0.5 * (nn_v / 25.0)                       # reward pushing speed

        reward = r_speed + r_center + r_smoothness + r_speed_bonus + r_boundary

        self._prev_omega = nn_omega

        info = {
            'closest_idx'    : self.closest_idx,
            'is_out_of_bounds': is_out_of_bounds,
            'deviation'      : deviation,
            'speed'          : nn_v,
            'heading_error'  : heading_error,
        }
        obs = self._build_obs(deviation, heading_error, nn_omega)
        return obs, reward, done, info

    # ----------------------------------------------------------
    # UPGRADE: save_simulation_gif — speed HUD, heading arrow,
    #          lap boundary marker, colour-coded speed trail
    # ----------------------------------------------------------
    def save_simulation_gif(self, trajectory_coords, reward_history=None):
        COLOR_TRACK_SURFACE = '#212932'
        COLOR_BOUNDARY      = '#ff3333'
        COLOR_TRAIL_FAST    = '#00ff00'
        COLOR_TRAIL_SLOW    = '#ffaa00'

        print("🎬 Generating upgraded simulation visualization...")
        fig, axes = plt.subplots(
            1, 2, figsize=(18, 11),
            gridspec_kw={'width_ratios': [3, 1]},
            dpi=100
        )
        ax   = axes[0]
        ax_r = axes[1]
        ax.set_facecolor('#fafafa')

        exterior_coords = np.array(self.poly_track.exterior.coords)
        xo, yo = exterior_coords[:, 0], exterior_coords[:, 1]
        ax.fill(xo, yo, color=COLOR_TRACK_SURFACE, alpha=1.0, zorder=1)

        if len(self.poly_track.interiors) > 0:
            interior_coords = np.array(self.poly_track.interiors[0].coords)
            xi, yi = interior_coords[:, 0], interior_coords[:, 1]
            ax.fill(xi, yi, color='#fafafa', alpha=1.0, zorder=2)
        else:
            xi, yi = [], []

        def plot_clean_boundaries(ax_canvas, x_arr, y_arr, color_stroke):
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

        plot_clean_boundaries(ax, xo, yo, COLOR_BOUNDARY)
        if len(self.poly_track.interiors) > 0:
            plot_clean_boundaries(ax, xi, yi, COLOR_BOUNDARY)

        traj_coords = np.array(trajectory_coords)

        # UPGRADE: pre-compute per-frame speed for colour trail
        speeds = np.zeros(len(traj_coords))
        for i in range(1, len(traj_coords)):
            dx = traj_coords[i][0] - traj_coords[i-1][0]
            dy = traj_coords[i][1] - traj_coords[i-1][1]
            speeds[i] = np.hypot(dx, dy) / self.time_step
        max_speed = max(speeds.max(), 1.0)

        path_line, = ax.plot([], [], color=COLOR_TRAIL_FAST,
                              linewidth=2.5, label='Trajectory', zorder=5)

        if len(traj_coords) > 0:
            init_x, init_y = traj_coords[0][0], traj_coords[0][1]
            robot_body = patches.Circle(
                (init_x, init_y), radius=3.5,
                facecolor='#007eff', edgecolor='black', linewidth=2, zorder=7
            )
            ax.add_patch(robot_body)

            # UPGRADE: heading direction arrow
            heading_arrow = ax.annotate(
                '', xy=(init_x + 6, init_y), xytext=(init_x, init_y),
                arrowprops=dict(arrowstyle='->', color='white', lw=2.0),
                zorder=8
            )

        # UPGRADE: speed-coloured trail segments (pre-render as lines)
        speed_segments = []
        for i in range(1, len(traj_coords)):
            ratio = speeds[i] / max_speed
            r = int(255 * (1 - ratio))
            g = int(255 * ratio)
            color = f'#{r:02x}{g:02x}00'
            seg, = ax.plot(
                traj_coords[max(0, i-2):i+1, 0],
                traj_coords[max(0, i-2):i+1, 1],
                color=color, linewidth=2.0, alpha=0.0, zorder=5
            )
            speed_segments.append(seg)

        # UPGRADE: HUD text box
        hud = ax.text(
            0.02, 0.97, '', transform=ax.transAxes, fontsize=10,
            fontweight='bold', verticalalignment='top',
            bbox=dict(facecolor='#111111', alpha=0.85, boxstyle='round,pad=0.5'),
            color='white'
        )

        ax.axis('equal')
        ax.legend(loc='upper right', fontsize=11)
        ax.set_title("Spa-Francorchamps — Upgraded Physics v2.0",
                     fontsize=13, fontweight='bold')

        # UPGRADE: reward history side panel
        if reward_history is not None and len(reward_history) > 0:
            ax_r.plot(reward_history, color='#007eff', linewidth=1.2)
            ax_r.set_title("Reward curve", fontsize=10, fontweight='bold')
            ax_r.set_xlabel("Episode")
            ax_r.set_ylabel("Total reward")
            ax_r.set_facecolor('#fafafa')
            ax_r.grid(True, alpha=0.3)
            reward_marker, = ax_r.plot([], [], 'ro', markersize=6)
        else:
            ax_r.set_visible(False)

        def init():
            return path_line,

        def update(frame_idx):
            if len(traj_coords) <= frame_idx:
                return path_line,

            current_trail = traj_coords[:frame_idx + 1]
            path_line.set_data(current_trail[:, 0], current_trail[:, 1])

            cx, cy = traj_coords[frame_idx]
            robot_body.center = (cx, cy)

            # UPGRADE: update heading arrow
            if frame_idx > 0:
                dx = traj_coords[frame_idx][0] - traj_coords[frame_idx - 1][0]
                dy = traj_coords[frame_idx][1] - traj_coords[frame_idx - 1][1]
                norm = max(np.hypot(dx, dy), 0.001)
                heading_arrow.set_position((cx, cy))
                heading_arrow.xy = (cx + 7 * dx / norm, cy + 7 * dy / norm)

            # UPGRADE: reveal speed-coloured trail up to current frame
            for i, seg in enumerate(speed_segments[:frame_idx]):
                seg.set_alpha(0.85)

            spd = speeds[frame_idx]
            # UPGRADE: richer HUD
            hud.set_text(
                f"FRAME   : {frame_idx:05d}\n"
                f"POS     : X:{cx:.1f}  Y:{cy:.1f}\n"
                f"SPEED   : {spd:.1f} m/s  ({spd * 3.6:.0f} km/h)\n"
                f"PROGRESS: {frame_idx / max(len(traj_coords), 1) * 100:.1f}%\n"
                f"STATUS  : Race Active"
            )

            if reward_history is not None and len(reward_history) > 0:
                ep_progress = int(frame_idx / max(len(traj_coords), 1) * len(reward_history))
                reward_marker.set_data([ep_progress], [reward_history[min(ep_progress, len(reward_history) - 1)]])

            return path_line, robot_body

        ani = animation.FuncAnimation(
            fig, update,
            frames=len(traj_coords),
            init_func=init,
            blit=False,
            interval=50
        )

        counter = 1
        while os.path.exists(f"spa_sim_{counter}.gif"):
            counter += 1
        output_filename = f"spa_sim_{counter}.gif"

        print(f"💾 Saving upgraded GIF to: {output_filename}")
        ani.save(output_filename, writer='pillow')
        plt.close(fig)
        print(f"✔ GIF saved: {os.path.abspath(output_filename)}")