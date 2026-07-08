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
# UPGRADE v3.0 — SpaCircuitEnv (physics stripped for fast convergence)
#   1. Real observation vector (normalized, 8-dim)
#   2. Quadratic + smoothness reward shaping
#   3. PHYSICS STRIPPED: action's v is applied as instantaneous
#      speed (no acceleration ramp). This is NOT a departure from
#      CrowdSim — CrowdSim's holonomic/unicycle kinematics already
#      assume direct velocity control. We're only removing the
#      *extra* realism layer (gradual accel) that was added on top
#      and that was slowing down early RL convergence.
#   4. Heading-history buffer for smoothness penalty (kept)
#   5. Richer GIF: speed HUD, heading arrow, lap counter
# ============================================================

class MockPolicy:
    def __init__(self):
        self.multiagent_training = False


class SpaCircuitEnv(CrowdSim):
    def __init__(self):
        super().__init__()
        x, y, self.poly_track, self._nx, self._ny, hw = tc.load_spa_track_geometry()

        raw_x  = np.array(x).flatten()
        raw_y  = np.array(y).flatten()
        # hw is now a real PER-POINT array (from Spa.csv's w_tr_right_m /
        # w_tr_left_m), not a single scalar -- track width genuinely varies
        # by corner (~7.9m-16.4m). Broadcast defensively in case an older
        # track_config.py or a CSV without width columns ever returns a
        # scalar instead, so this line can't crash either way.
        raw_hw = np.broadcast_to(np.atleast_1d(hw), raw_x.shape).astype(np.float64).copy()

        if len(raw_x) > 2 and np.hypot(raw_x[-1] - raw_x[0], raw_y[-1] - raw_y[0]) < 1.0:
            self._track_x = raw_x[:-1]
            self._track_y = raw_y[:-1]
            self._half_width = raw_hw[:-1]
        else:
            self._track_x = raw_x
            self._track_y = raw_y
            self._half_width = raw_hw

        start_x, start_y = self._track_x[0], self._track_y[0]
        end_x, end_y     = self._track_x[-1], self._track_y[-1]
        gap_distance     = np.hypot(end_x - start_x, end_y - start_y)

        if gap_distance > 1.0:
            num_transition_points = int(gap_distance * 2)
            end_hw, start_hw = self._half_width[-1], self._half_width[0]
            for i in range(1, num_transition_points + 1):
                t        = i / (num_transition_points + 1)
                smooth_t = t * t * (3 - 2 * t)
                interp_x  = (1 - smooth_t) * end_x + smooth_t * start_x
                interp_y  = (1 - smooth_t) * end_y + smooth_t * start_y
                interp_hw = (1 - smooth_t) * end_hw + smooth_t * start_hw
                self._track_x = np.append(self._track_x, interp_x)
                self._track_y = np.append(self._track_y, interp_y)
                self._half_width = np.append(self._half_width, interp_hw)

        self._track_x = np.append(self._track_x, self._track_x[0])
        self._track_y = np.append(self._track_y, self._track_y[0])
        self._half_width = np.append(self._half_width, self._half_width[0])

        self.time_step           = 0.05
        # BUGFIX (CRITICAL, chain of two): this used to be hardcoded to
        # 10.0, then in the previous pass we linked it to a single 30.0m
        # scalar from track_config.py -- but that scalar itself was wrong:
        # track_config.py was ignoring Spa.csv's real w_tr_right_m/
        # w_tr_left_m columns and using a flat, made-up 60m width. The real
        # track is ~7.9m-16.4m wide depending on the corner (avg ~9.8m),
        # nothing like a constant. A single scalar margin can't represent
        # that, so CORRIDOR_HALF_WIDTH is retired as the source of truth;
        # self._half_width (built above, index-aligned with self._track_x)
        # now holds the REAL margin at every point on track, and step()/
        # _build_obs() index into it directly via self.closest_idx. This
        # attribute is kept only as a rough scalar summary for any other
        # code (e.g. the LiDAR width in train_spa_beast.py) that still
        # wants a single "roughly how wide is this track" number.
        self.CORRIDOR_HALF_WIDTH = float(np.mean(self._half_width))
        # CAR WIDTH FIX: was 0.25 (a 0.5m-diameter car -- far smaller than
        # any real racing car, and too small to size a "3 cars side by
        # side" requirement against). Set to match a real F1 car (2.0m
        # wide -> 1.0m radius). Sized against the REAL per-point Spa.csv
        # track width: with a 2.0m car and a realistic ~0.3m lateral
        # safety gap between cars/walls, 3 cars need
        #   3*2.0 + 4*0.3 = 7.2m
        # of total track width. Spa's real narrowest point (from Spa.csv)
        # is 7.87m, and 99.9% of the lap is wider than 8.0m -- so 3 cars
        # this size fit side by side almost everywhere on the real track,
        # matching a genuine F1 circuit (only the tightest chicane apex is
        # close to the limit, same as in reality). If you need 3-wide
        # guaranteed with more margin at literally every point, drop this
        # to ~0.9 (1.8m cars) instead.
        self.VEHICLE_RADIUS      = 1.0

        # PHYSICS STRIPPED: no acceleration model. _current_speed now
        # simply mirrors whatever speed the action requested last step.
        # Kept as an attribute (not a local var) because the trainer
        # script and observation builder both read env._current_speed.
        self._current_speed = 15.0

        # UPGRADE: heading history for smoothness penalty
        self._prev_omega = 0.0

        if hasattr(self, 'config') and hasattr(self.config, 'sim'):
            self.config.sim.human_num = 0

    # ----------------------------------------------------------
    # PERF FIX: this is the actual source of the "Second if" / "970"
    # console output. SpaCircuitEnv never defined its own configure(),
    # so calls to env.configure(env_config) were silently falling through
    # to the base CrowdSim.configure() -- which, among other things, runs
    # a full grid-based A* search (AStar(s_start, s_goal).searching()) from
    # (15,-15) to (-15,15) against a completely different, hardcoded
    # obstacle map (circles/boxes at ~±20 units) that has nothing to do
    # with Spa-Francorchamps. We checked: NONE of the attributes that base
    # configure() sets (collision_penalty, discomfort_dist, time_limit,
    # success_reward, self.short_path, etc.) are ever read anywhere in
    # this file -- it's pure wasted setup time, on top of a genuinely
    # unrelated computation, run once per script launch.
    #
    # This override replaces it with only the two things this environment
    # actually needs from the passed-in config object, and skips the A*
    # search and fake obstacle map entirely. If you ever add code that
    # relies on other base CrowdSim attributes (e.g. self.time_limit),
    # add just that line here rather than restoring the full base method.
    # ----------------------------------------------------------
    def configure(self, config):
        # NOTE: deliberately NOT reading time_step from config here.
        # env.config's [env] time_step is 0.25 (tuned for the original
        # pedestrian-crossing scenario this codebase came from) -- pulling
        # that in would silently 5x the Spa simulation's dt against what
        # every speed/turn-rate constant, and every render script's frame
        # timing, was tuned for at 0.05. self.time_step stays whatever was
        # set in __init__ (0.05) regardless of what's on disk here.
        self.config = config

        # BUGFIX (regression from the previous configure() strip-down):
        # CrowdNav's own MultiHumanRL.predict() (used by sarl/lstm_rl, and
        # would-be cadrl) internally scores each candidate action with its
        # OWN generic pedestrian-avoidance heuristic -- separate from this
        # environment's real reward returned by step() -- and that
        # heuristic reads self.env.collision_penalty, .discomfort_dist,
        # and .discomfort_penalty_factor directly off the env object. I
        # removed these when I dropped the wasteful base configure() call
        # earlier, since spa_crowd_env.py's OWN reward code never reads
        # them -- but the library's policy classes do, unconditionally,
        # every time predict() runs with query_env=False. Without them
        # these are None, and multi_human_rl.py/sarl.py crash on
        # `dmin < self.env.discomfort_dist` the moment a candidate action
        # scores below infinity. Set to values on the same scale as this
        # project's own reward (see step()'s r_boundary): treat a lidar
        # "wall" point closer than ~1.0m as uncomfortable, and mirror the
        # -100 out-of-bounds penalty for an outright collision.
        self.collision_penalty         = -100.0
        self.discomfort_dist           = 1.0
        self.discomfort_penalty_factor = 0.5
        # Cheap defensive extras: harmless if unused, but a couple of other
        # base-library code paths (mostly dead/unused ones, like sarl.py's
        # compute_reward_dg) reference these too.
        self.time_limit    = 1e9
        self.success_reward = 10.0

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

        # LAP TRACKING (new): closest_idx alone can't tell you whether the
        # car has driven a full circuit vs. just sitting near one waypoint
        # and jittering across the wraparound seam. _lap_progress accumulates
        # signed waypoint advancement every step (see step()), so it only
        # grows when the car is actually moving forward around the track,
        # and a full lap is unambiguously "_lap_progress >= num_waypoints".
        self._lap_start_idx      = spawn_idx
        self._lap_progress       = 0.0
        self._max_progress_ever  = 0.0   # furthest the car got before ending, for logging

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
            np.clip(deviation / self._half_width[self.closest_idx], -1.0, 1.0),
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

        # PHYSICS STRIPPED: action's requested speed is applied directly,
        # no acceleration ramp. CrowdSim's own kinematics already assume
        # direct velocity control (this just removes the extra realism
        # layer that was added on top of it).
        nn_v     = np.clip(np.abs(float(v_input)), 5.0, 25.0)
        self._current_speed = nn_v
        nn_omega = np.clip(float(w_input), -1.5, 1.5)

        self.robot.theta += nn_omega * dt
        self.robot.theta  = (self.robot.theta + np.pi) % (2 * np.pi) - np.pi

        self.robot.px += nn_v * np.cos(self.robot.theta) * dt
        self.robot.py += nn_v * np.sin(self.robot.theta) * dt
        self.robot.vx  = nn_v * np.cos(self.robot.theta)
        self.robot.vy  = nn_v * np.sin(self.robot.theta)

        num_waypoints  = len(self._track_x)
        prev_idx       = self.closest_idx   # BEFORE this step's update -- needed for lap progress delta
        search_window  = np.arange(self.closest_idx - 10,
                                    self.closest_idx + 40) % num_waypoints
        distances      = np.hypot(
            self._track_x[search_window] - self.robot.px,
            self._track_y[search_window] - self.robot.py
        )
        min_dist_local_idx = np.argmin(distances)
        self.closest_idx   = search_window[min_dist_local_idx]
        deviation          = distances[min_dist_local_idx]

        # LAP TRACKING (new): shortest signed distance from prev_idx to the
        # new closest_idx, wraparound-aware. Because the search window above
        # only looks from -10 to +40 waypoints around the previous position,
        # a single step's true movement can never be more than half the
        # track away -- so this is safe from misinterpreting a legitimate
        # wraparound (finishing the lap) as a huge backwards jump.
        half_track  = num_waypoints / 2.0
        raw_delta   = self.closest_idx - prev_idx
        idx_delta   = ((raw_delta + half_track) % num_waypoints) - half_track
        self._lap_progress      += idx_delta
        self._max_progress_ever = max(self._max_progress_ever, self._lap_progress)

        # A lap counts as complete once accumulated forward progress covers
        # the full circuit. Using accumulated progress (not "closest_idx is
        # near lap_start_idx") means a car that stalls/reverses near the
        # start line and drifts back across the seam can't falsely trigger
        # this -- it has to have actually driven all the way around.
        lap_completed = bool(self._lap_progress >= num_waypoints)

        idx_next      = (self.closest_idx + 5) % num_waypoints
        track_heading = np.arctan2(
            self._track_y[idx_next] - self._track_y[self.closest_idx],
            self._track_x[idx_next] - self._track_x[self.closest_idx]
        )
        heading_error = (self.robot.theta - track_heading + np.pi) % (2 * np.pi) - np.pi
        progress_v    = nn_v * np.cos(heading_error)

        margin         = self._half_width[self.closest_idx]
        is_out_of_bounds = bool((deviation + self.VEHICLE_RADIUS) > margin)

        # BUGFIX ("car keeps failing the same corner" / "not taking proper
        # turns"): heading_error is measured against the track tangent only
        # 5 waypoints ahead of closest_idx. Through a sharp corner (hairpin,
        # chicane) that tangent can legitimately swing more than 90 degrees
        # from the car's current heading for a few consecutive steps while
        # the car is still turning into the apex -- even though the car is
        # doing exactly the right thing. The old check (cos(heading_error) <
        # 0) treated ANY heading_error past 90 degrees as "driving
        # backwards" and instantly ended the episode with a -50 penalty, so
        # every episode reliably died at the track's sharpest corner. We now
        # only flag wrong-way for a much larger, genuinely-backwards error
        # (>150 degrees) instead of >90 degrees.
        is_wrong_way = bool(np.cos(heading_error) < -0.85)

        if self.env_step_counter < 5:
            is_out_of_bounds = False
            is_wrong_way     = False

        if is_out_of_bounds:
            r_boundary = -100.0
            done       = True
        elif is_wrong_way:
            r_boundary = -50.0
            done       = True
        elif lap_completed:
            # LAP TRACKING (new): this is the reward signal that was
            # completely missing before -- previously the only way an
            # episode ended was a crash, so the policy had no terminal
            # signal for "you did the actual goal". +200 is deliberately
            # large relative to the per-step shaping rewards below (which
            # top out around ~5-6/step) so finishing reliably outweighs
            # any amount of corner-cutting the agent could have farmed
            # along the way.
            r_boundary = 200.0
            done       = True
        else:
            r_boundary = 0.0
            done       = False

        # UPGRADE: quadratic centering penalty + steering smoothness
        r_speed      =  5.0 * (progress_v / 15.0)
        r_center     = -0.4 * (deviation / margin) ** 2
        r_smoothness = -0.08 * abs(nn_omega - self._prev_omega)   # penalize jerk

        # BUGFIX (reward imbalance -> corner-cutting): the flat speed bonus
        # below rewarded raw speed with no regard for how sharp the track is
        # right here, so the policy was incentivized to floor it straight
        # into corners it couldn't physically turn through at that speed
        # (see run_spa_sim.py fix for the matching controller-side issue).
        # We reuse the curvature lookahead (idx+5 -> idx+35) already
        # computed for the observation vector and shrink the speed bonus,
        # and even flip it into a mild penalty, when the track ahead is
        # bending sharply -- so going fast is only "good" on straights.
        idx_cA  = (self.closest_idx + 5)  % num_waypoints
        idx_cB  = (self.closest_idx + 20) % num_waypoints
        idx_cC  = (self.closest_idx + 35) % num_waypoints
        h_cN    = np.arctan2(self._track_y[idx_cB] - self._track_y[idx_cA],
                              self._track_x[idx_cB] - self._track_x[idx_cA])
        h_cF    = np.arctan2(self._track_y[idx_cC] - self._track_y[idx_cB],
                              self._track_x[idx_cC] - self._track_x[idx_cB])
        turn_ahead = abs((h_cF - h_cN + np.pi) % (2 * np.pi) - np.pi)   # 0 = straight, up to pi = hairpin

        r_speed_bonus = 0.5 * (nn_v / 25.0) * max(0.0, 1.0 - 1.6 * turn_ahead)

        reward = r_speed + r_center + r_smoothness + r_speed_bonus + r_boundary

        self._prev_omega = nn_omega

        info = {
            'closest_idx'    : self.closest_idx,
            'is_out_of_bounds': is_out_of_bounds,
            'is_wrong_way'   : is_wrong_way,
            'lap_completed'  : lap_completed,
            'lap_progress_frac': float(self._lap_progress / num_waypoints),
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
    def save_simulation_gif(self, trajectory_coords, reward_history=None, frame_skip=3):
        # PERF NOTE: `frame_skip` downsamples the trajectory before it's
        # ever handed to matplotlib. A full 1000-5000 step episode at
        # frame_skip=1 means 1000-5000 GIF frames through the (slow) pillow
        # writer -- easily minutes on an 8GB laptop. frame_skip=3 keeps the
        # GIF visually smooth (still ~7-17 fps of motion) while cutting
        # render time and RAM roughly 3x. Raise it further (5-10) if you
        # only want a quick preview.
        trajectory_coords = trajectory_coords[::max(1, frame_skip)]

        # BUGFIX: this file was still calling the OLD shapely-style API
        # (.exterior.coords, .interiors) on self.poly_track, but
        # track_config.py's load_spa_track_geometry() now returns a plain
        # TrackBoundary object (.exterior_x/_y, .interior_x/_y,
        # .has_interior) -- no shapely dependency at all anymore. Using
        # grey fill + distinct red outer / blue inner boundary colors from
        # track_config's shared palette, as requested.
        COLOR_TRACK_SURFACE = tc.COLOR_ROAD         # grey asphalt
        COLOR_OUTER         = tc.COLOR_OUTER_WALL   # red
        COLOR_INNER         = tc.COLOR_INNER_WALL   # blue
        COLOR_TRAIL_FAST    = "#086108"
        COLOR_TRAIL_SLOW    = '#ffaa00'

        print("🎬 Generating upgraded simulation visualization...")
        # PERF FIX: figsize/dpi dropped from (18,11)@100dpi (1800x1100px)
        # to (12,7.3)@85dpi (~1020x620px). Encoding cost roughly scales with
        # pixel count, so this alone is a large chunk of the render-time win
        # on a modest CPU/RAM machine, with only a modest quality tradeoff.
        fig, axes = plt.subplots(
            1, 2, figsize=(12, 7.3),
            gridspec_kw={'width_ratios': [3, 1]},
            dpi=85
        )
        ax   = axes[0]
        ax_r = axes[1]
        ax.set_facecolor('#fafafa')

        tb = self.poly_track   # a TrackBoundary, not a shapely Polygon (see above)
        xo, yo = tb.exterior_x, tb.exterior_y
        ax.fill(xo, yo, color=COLOR_TRACK_SURFACE, alpha=1.0, zorder=1)

        if tb.has_interior:
            xi, yi = tb.interior_x, tb.interior_y
            ax.fill(xi, yi, color='#fafafa', alpha=1.0, zorder=2)
        else:
            xi, yi = np.array([]), np.array([])

        def plot_clean_boundaries(ax_canvas, x_arr, y_arr, color_stroke):
            if len(x_arr) == 0:
                return
            current_x, current_y = [x_arr[0]], [y_arr[0]]
            for i in range(1, len(x_arr)):
                dist = np.hypot(x_arr[i] - x_arr[i-1], y_arr[i] - y_arr[i-1])
                if dist > 20.0:
                    ax_canvas.plot(current_x, current_y, color=color_stroke,
                                   linewidth=2.0, zorder=3)
                    current_x, current_y = [x_arr[i]], [y_arr[i]]
                else:
                    current_x.append(x_arr[i])
                    current_y.append(y_arr[i])
            if len(current_x) > 1:
                ax_canvas.plot(current_x, current_y, color=color_stroke,
                               linewidth=2.0, zorder=3)

        # Distinct outer (red) / inner (blue) boundary colors, as requested,
        # instead of both edges sharing one color.
        plot_clean_boundaries(ax, xo, yo, COLOR_OUTER)
        if tb.has_interior:
            plot_clean_boundaries(ax, xi, yi, COLOR_INNER)

        # SAFETY NET (this is what actually broke last time): everything
        # above relied entirely on matplotlib's autoscale picking up the
        # track polygon's coordinates. If poly_track is ever degenerate
        # for any reason (a future bug, a bad Spa.csv edit, etc.), fill()
        # silently draws nothing, and autoscale falls back to whatever
        # else has real coordinates on the canvas -- which was the robot
        # marker, hence the giant blue circle with no track at all. Set
        # the view explicitly from self._track_x/_track_y, which are
        # always valid (they're raw centerline data, not a derived
        # polygon), so the view is correct regardless of what happens to
        # poly_track.
        margin = 60.0
        ax.set_xlim(self._track_x.min() - margin, self._track_x.max() + margin)
        ax.set_ylim(self._track_y.min() - margin, self._track_y.max() + margin)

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

        # PERF FIX (slow/RAM-heavy GIF rendering): the old code created one
        # separate matplotlib Line2D artist PER FRAME (up to thousands for a
        # long episode) and revealed them by flipping .set_alpha() on each
        # one every frame. With blit=False, matplotlib redraws every artist
        # on the canvas on every frame, so this was effectively O(n^2) work
        # for an n-frame trajectory, and every one of those artists also
        # eats Python/matplotlib object memory (bad on an 8GB machine).
        # A single matplotlib.collections.LineCollection holding all
        # segments (with per-segment colours baked in) is ONE artist; we
        # just grow how much of it is visible each frame via set_segments,
        # which is dramatically faster and uses a fraction of the memory.
        from matplotlib.collections import LineCollection
        n_traj = len(traj_coords)
        if n_traj > 1:
            seg_colors = []
            all_segments = []
            for i in range(1, n_traj):
                ratio = speeds[i] / max_speed
                r = int(255 * (1 - ratio))
                g = int(255 * ratio)
                seg_colors.append(f'#{r:02x}{g:02x}00')
                all_segments.append([traj_coords[i - 1], traj_coords[i]])
            speed_trail = LineCollection([], colors=[], linewidths=2.0, zorder=5)
            ax.add_collection(speed_trail)
        else:
            speed_trail = None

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
            # (single LineCollection update instead of N artist updates)
            if speed_trail is not None and frame_idx > 0:
                upto = min(frame_idx, len(all_segments))
                speed_trail.set_segments(all_segments[:upto])
                speed_trail.set_colors(seg_colors[:upto])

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