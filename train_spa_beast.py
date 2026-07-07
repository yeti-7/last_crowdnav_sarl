import os
import sys
import csv
import time
import numpy as np
import configparser
import torch
import gym
from gym.envs.registration import register

BASE_WORKSPACE = '/home/user/crowdnav_base_stable/crowdnav_gym'
if BASE_WORKSPACE not in sys.path:
    sys.path.insert(0, '/home/user/crowdnav_base_stable')
    sys.path.insert(0, BASE_WORKSPACE)
    sys.path.insert(0, os.path.join(BASE_WORKSPACE, 'crowd_nav'))
    sys.path.insert(0, os.path.join(BASE_WORKSPACE, 'crowd_sim'))

from crowd_nav.policy.policy_factory import policy_factory
from crowd_nav.utils.trainer import Trainer
from crowd_nav.utils.memory import ReplayMemory
from crowd_sim.envs.utils.state import JointState, ObservableState, FullState

try:
    register(id='SpaRobotTrain-v0', entry_point='spa_crowd_env:SpaCircuitEnv')
except gym.error.Error:
    pass

# PERF FIX: on a CPU-only, 8GB-RAM machine, PyTorch's default thread pool
# (often one thread per logical core -- 20 on a 12th-gen i7 with its P+E
# core layout) causes heavy context-switching overhead for these small
# MLP forward passes, which are individually tiny. Capping threads keeps
# each optimizer/predict call from fighting itself for cache and RAM
# bandwidth. 4 is a reasonable default; raise it if you have more headroom.
torch.set_num_threads(4)

# ============================================================
# UPGRADE v3.0 — train_spa_beast.py
#   1. Richer LiDAR: 7 offsets (includes behind + far ahead)
#   2. Prioritized Experience Replay (PER) — TD-error weighted
#      BUGFIX: float32 overflow in IS-weights caused NaN loss
#      from episode 1 onward. Now computed in float64, clipped,
#      and guarded against non-finite results (see optimize_model).
#   3. Staged curriculum: easy → medium → full-random spawns
#   4. CSV training log: reward, steps, epsilon, loss, time
#   5. Periodic checkpoints every 100 episodes
#   6. Best-lap tracking (fastest clean full-episode)
#   7. reward_history.npy export for render_spa.py overlay
#   8. Gradient norm + loss tracked per optimize call
#   9. BUGFIX: epsilon schedule now decays over EPS_DECAY_FRACTION
#      of num_episodes (default 70%) instead of the full span, so
#      a launch with a larger num_episodes than you intend to watch
#      doesn't leave epsilon stuck near its peak.
#  10. num_episodes is now printed loudly at startup, along with the
#      episode at which epsilon will reach its floor.
# ============================================================


# ----------------------------------------------------------
# UPGRADE: Richer LiDAR — 7 offsets, both walls = 14 points
#   Offsets cover: behind (-5), current (0), near-ahead (4,8),
#   mid-ahead (12,20), far-ahead (35)
# ----------------------------------------------------------
def get_lidar_point_cloud(env, track_x, track_y, num_waypoints, closest_idx):
    lidar_hits = []
    offsets = [-5, 0, 4, 8, 12, 20, 35]
    for offset in offsets:
        idx      = (closest_idx + offset) % num_waypoints
        idx_next = (idx + 1) % num_waypoints
        cx, cy   = track_x[idx], track_y[idx]
        nx, ny   = track_x[idx_next], track_y[idx_next]
        heading  = np.arctan2(ny - cy, nx - cx)
        perp     = heading + np.pi / 2.0
        # PERF/ACCURACY FIX: was env.CORRIDOR_HALF_WIDTH, a single flat
        # scalar. Track width is now real per-point data from Spa.csv
        # (varies ~7.9m-16.4m by corner), so look up the width AT THIS
        # LIDAR OFFSET specifically -- a lidar ray cast 35 waypoints ahead
        # into a narrow chicane should report a narrow wall, not the track
        # average.
        w = env._half_width[idx]

        for side in [+1.0, -1.0]:
            wx = cx + side * w * np.cos(perp)
            wy = cy + side * w * np.sin(perp)
            lidar_hits.append(ObservableState(wx, wy, 0.0, 0.0, 0.2))

    return lidar_hits  # 14 points total


# ----------------------------------------------------------
# UPGRADE: Prioritized Experience Replay sampling
#   Uses |reward| + ε as a simple proxy for TD-error priority.
#   Importance-sampling weights are applied to correct bias.
#
# BUGFIX (NaN loss): (n * probs[indices]) ** (-beta) was computed
# in float32 and could overflow toward inf for low-probability
# samples, especially once beta anneals away from 0. inf / inf.max()
# produces NaN, which poisons loss.backward() permanently from that
# point on (NaN gradients -> NaN weights -> NaN forever). Fix:
# do the IS-weight math in float64, clip the exponent's base away
# from zero, and guard the normalizer against zero/NaN/inf before
# ever touching torch.
# ----------------------------------------------------------
_per_cache = {'probs': None, 'len': 0, 'calls_since_refresh': 0}
PER_REFRESH_EVERY = 20   # rebuild the priority distribution every N optimizer calls


def optimize_model(memory, policy, trainer, batch_size, step_global):
    if len(memory) < batch_size:
        return None

    # PERF FIX: rebuilding `priorities`/`probs` over the ENTIRE replay
    # buffer (up to capacity=100000) on every single optimizer call was
    # pure overhead unrelated to learning — a fresh O(n) numpy pass every
    # ~32 env steps. The reward distribution shifts slowly relative to
    # how often optimize_model() runs, so we refresh this every
    # PER_REFRESH_EVERY calls instead of every call. Sampling itself
    # (np.random.choice) still happens fresh every call — only the
    # probability distribution it samples from is cached/refreshed.
    need_refresh = (
        _per_cache['probs'] is None
        or _per_cache['len'] != len(memory)
        or _per_cache['calls_since_refresh'] >= PER_REFRESH_EVERY
    )
    if need_refresh:
        rewards_all = np.array([e[2] for e in memory.memory], dtype=np.float64)
        priorities  = np.abs(rewards_all) + 0.01          # ε = 0.01 floor
        probs       = priorities / priorities.sum()
        _per_cache['probs'] = probs
        _per_cache['len']   = len(memory)
        _per_cache['calls_since_refresh'] = 0
    else:
        probs = _per_cache['probs']
        _per_cache['calls_since_refresh'] += 1

    indices = np.random.choice(len(memory), batch_size, replace=False, p=probs)

    # Importance-sampling weights to correct PER bias
    n       = len(memory)
    beta    = min(1.0, 0.4 + step_global * 6e-7)      # anneal β → 1 over ~1M steps

    # BUGFIX: float64 throughout, clip the base so **(-beta) can't blow up,
    # and guard the normalizer so a degenerate batch can't produce NaN/inf.
    sampled_probs = np.clip(probs[indices], 1e-8, 1.0)
    is_weights    = (n * sampled_probs) ** (-beta)
    max_w         = np.max(is_weights)
    if not np.isfinite(max_w) or max_w <= 0:
        is_weights = np.ones_like(is_weights)
    else:
        is_weights = is_weights / max_w
    is_weights = np.nan_to_num(is_weights, nan=1.0, posinf=1.0, neginf=0.0)
    is_weights_t = torch.tensor(is_weights, dtype=torch.float32, device='cpu')

    experiences_batch = [memory.memory[i] for i in indices]
    rewards_tensor    = torch.Tensor([e[2] for e in experiences_batch]).to('cpu')
    dones_tensor      = torch.Tensor([int(e[4]) for e in experiences_batch]).to('cpu')

    current_values = []
    for s_tup in [e[0] for e in experiences_batch]:
        j_s = JointState(s_tup[0], s_tup[1])
        current_values.append(policy.transform(j_s))
    # PERF FIX: stack the per-sample transformed tensors into ONE batch
    # and run policy.model() once, instead of once per sample.
    # VERIFIED against the actual SARL source (ValueNetwork.forward in
    # sarl.py): it slices state[:, 0, :self_state_dim] and reshapes via
    # size[0]/size[1]/size[2], confirming every batch row is processed
    # independently with no cross-row mixing — so stacking N single-sample
    # transform() outputs and calling model() once is mathematically
    # identical to calling model() N times, just faster.
    # NOT verified the same way for --policy cadrl or --policy lstm_rl —
    # CADRL's ValueNetwork.forward() is a flat MLP with no batch-shape
    # slicing logic, so this should be fine too, but if you hit a shape
    # error switching policies, that's the first place to look.
    current_values = policy.model(torch.stack(current_values)).squeeze(-1)

    next_values = []
    for ns_tup in [e[3] for e in experiences_batch]:
        n_j_s = JointState(ns_tup[0], ns_tup[1])
        next_values.append(policy.transform(n_j_s))
    next_values = policy.model(torch.stack(next_values)).squeeze(-1)

    if current_values.numel() == rewards_tensor.numel():
        targets  = rewards_tensor + (1.0 - dones_tensor) * 0.95 * next_values.detach()
        td_error = (current_values - targets) ** 2
        # UPGRADE: weight loss by IS weights
        loss     = (is_weights_t * td_error).mean()

        # BUGFIX: refuse to step the optimizer on a NaN/inf loss instead of
        # silently corrupting the weights forever. Returning None here means
        # the CSV will show 0.0 for that step (mean of an empty list) rather
        # than NaN, and training continues on the next clean batch.
        if not torch.isfinite(loss):
            return None

        trainer.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.model.parameters(), max_norm=1.0)
        trainer.optimizer.step()
        return loss.item(), grad_norm.item()

    return None


# ----------------------------------------------------------
# UPGRADE: Staged curriculum spawn
#   Phase 0 (0–20%):   always near start/finish — easiest
#   Phase 1 (20–50%):  3 fixed sectors — medium difficulty
#   Phase 2 (50–100%): full random spawn — hardest
# ----------------------------------------------------------
# ----------------------------------------------------------
# BUGFIX (epsilon stuck high at episode ~2000+): the cosine schedule
# previously decayed across the FULL num_episodes span. If you launch
# with a large num_episodes (e.g. intending a long run) but only watch
# the first ~2000, epsilon is still near its peak because the schedule
# thinks training is only ~10% done. EPS_DECAY_FRACTION lets epsilon
# reach its floor well before num_episodes finishes, independent of
# exactly how long the run turns out to be.
# ----------------------------------------------------------
EPS_DECAY_FRACTION = 0.70   # epsilon reaches floor by 70% through num_episodes


def curriculum_spawn_idx(episode, num_episodes, num_waypoints):
    frac = episode / float(num_episodes)
    if frac < 0.20:
        return num_waypoints - 20                           # near S/F line
    elif frac < 0.50:
        sectors = [
            num_waypoints // 4,      # Eau Rouge
            num_waypoints // 2,      # Kemmel Straight
            3 * num_waypoints // 4,  # Bus Stop
        ]
        return sectors[np.random.randint(0, 3)]
    else:
        return np.random.randint(0, num_waypoints)          # full random


def train():
    import argparse
    parser = argparse.ArgumentParser(description='Train SARL/CADRL/LSTM-RL on the Spa track (CrowdSim-based)')
    parser.add_argument('num_episodes', type=int, nargs='?', default=2000,
                         help='Number of episodes for this run (positional, unchanged from before)')
    # BUGFIX (this replaces the previous perf-only reasoning, which was
    # WRONG): `cadrl`'s own transform() -- crowd_nav/policy/cadrl.py line
    # ~231 -- hard-codes `assert len(state.human_states) == 1`. It is
    # built for exactly one nearby agent. This project's lidar feeds the
    # policy 14 human_states per step (7 track-boundary offsets x both
    # walls), so `cadrl` was never actually compatible with this
    # environment's observation design -- it crashes with an
    # AssertionError the first time predict() tries to record a training
    # experience, no matter how fast the machine is. `sarl` and `lstm_rl`
    # both subclass MultiHumanRL, whose transform() loops over however
    # many human_states it's given with no such restriction, so either
    # works correctly here. `lstm_rl` is the right lighter-than-sarl
    # default: no pairwise attention mechanism (uses an LSTM over the 14
    # points instead), noticeably cheaper per step than sarl's attention +
    # wider MLP stack, while still actually running on this project's data.
    parser.add_argument('--policy', type=str, default='lstm_rl', choices=['sarl', 'cadrl', 'lstm_rl'],
                         help="Which native CrowdNav policy to use. lstm_rl (default) has no "
                              "attention mechanism and is noticeably cheaper per step than sarl; "
                              "sarl is the heaviest (pairwise attention) but most expressive; cadrl "
                              "is NOT usable in this project as-is -- its transform() asserts "
                              "exactly 1 human_state, but this env's lidar always supplies 14, so "
                              "it will crash with an AssertionError during training regardless of "
                              "machine speed.")
    parser.add_argument('--speed-samples', type=int, default=5,
                         help='Number of discrete speed choices in the action space (default 5). '
                              'predict() runs one forward pass per (speed,rotation) combo when not '
                              'exploring, so this directly controls per-step cost: '
                              'speed_samples * rotation_samples forward passes per non-random step.')
    parser.add_argument('--rotation-samples', type=int, default=8,
                         help='Number of discrete rotation choices in the action space (default 8, '
                              'was 16). Same cost relationship as --speed-samples above -- halving '
                              'this halves predict() cost with only a modest loss of steering '
                              'resolution. Raise back to 16 if you have CPU headroom to spare.')
    args = parser.parse_args()

    num_episodes = args.num_episodes

    # BUGFIX (epsilon stuck high): this is not an epsilon-schedule bug —
    # it's a launch-parameter mismatch. The cosine schedule decays correctly
    # over num_episodes, but if you launch with a num_episodes much larger
    # than the run you actually intend to watch finish, epsilon will still
    # be high at episode ~2000 because the schedule thinks it's only ~10%
    # done. Printing this loudly so the mismatch is visible at a glance.
    print("\n🏁 VERSION 12.0 TRAINER — PER (NaN-safe) + Batched Optimize + Curriculum + CSV Logging 🏁")
    print(f"   num_episodes for THIS run = {num_episodes}")
    print(f"   policy                    = {args.policy}")
    print(f"   action space              = {args.speed_samples} speeds x {args.rotation_samples} rotations "
          f"= {args.speed_samples * args.rotation_samples} forward passes per non-random predict() call")
    print(f"   (epsilon will reach its floor at ~{int(EPS_DECAY_FRACTION * num_episodes)} episodes "
          f"— pass a different number as the first CLI arg if this isn't what you intended)\n")

    config_path = os.path.join(BASE_WORKSPACE, 'crowd_nav/configs/env.config')
    env_config  = configparser.RawConfigParser()
    env_config.read(config_path)

    sections_and_options = [
        ('sim',    [('human_num', '14')]),
        ('action_space', [
            ('kinematics',      'unicycle'),
            ('speed_samples',   str(args.speed_samples)),
            ('rotation_samples',str(args.rotation_samples)),
            ('sampling',        'exponential'),
            ('query_env',       'false'),
        ]),
        ('rl',     [('gamma', '0.95'), ('lr', '0.001')]),
        ('om',     [('cell_num', '10'), ('cell_size', '0.25'), ('om_channel_size', '3')]),
      ('sarl', [
    ('global_state_dim',        '50'),
    ('with_om',                 'false'),
    ('with_interaction_module', 'false'),
    ('with_global_state',       'false'),
    ('mlp1_dims',               '150, 100, 100, 1'),
    ('mlp2_dims',               '150, 100, 50'),   # wider to handle 14 agents
    ('mlp3_dims',               '150, 100, 100, 1'),
    ('attention_dims',          '100, 100, 1'),
    ('multiagent_training',     'false'),
]),
        # BUGFIX: only '[sarl]' was ever injected here, because sarl used
        # to be the only default. When --policy cadrl became the new
        # default, policy.configure(env_config) had no '[cadrl]' section
        # to read mlp_dims from and crashed with NoSectionError. Adding
        # both missing native-policy sections now so switching --policy
        # between cadrl / sarl / lstm_rl always has a matching config,
        # regardless of which one is selected on the command line.
        ('cadrl', [
            ('mlp_dims',            '150, 100, 100, 1'),
            ('multiagent_training', 'false'),
        ]),
        ('lstm_rl', [
            ('global_state_dim',    '50'),
            ('mlp1_dims',           '150, 100, 100, 1'),
            ('mlp2_dims',           '150, 100, 100'),
            ('with_om',             'false'),
            ('with_interaction_module', 'false'),
            ('multiagent_training', 'false'),
        ]),
        ('env',     [('time_step', '0.05')]),
        ('trainer', [('lr', '0.001')]),
    ]
    for section, options in sections_and_options:
        if not env_config.has_section(section):
            env_config.add_section(section)
        for option, value in options:
            if not env_config.has_option(section, option):
                env_config.set(section, option, value)

    # The two action-space size knobs are explicit CLI choices, so force-set
    # them even if env.config on disk already defines them — otherwise
    # --speed-samples/--rotation-samples would silently do nothing on a
    # machine where env.config already has these options.
    env_config.set('action_space', 'speed_samples', str(args.speed_samples))
    env_config.set('action_space', 'rotation_samples', str(args.rotation_samples))

    # DIAGNOSTIC: this exact line would have caught the recurring
    # "NoSectionError: No section: 'cadrl'" crash immediately, instead of
    # needing a full traceback round-trip to diagnose. If this ever prints
    # False, you are running a stale copy of this file that predates the
    # policy-config-section fix -- replace train_spa_beast.py with the
    # current version rather than debugging further from here.
    print(f"   policy config section '[{args.policy}]' present = "
          f"{env_config.has_section(args.policy)} "
          f"(if this is False, this file is out of date)")
    if not env_config.has_section(args.policy):
        raise RuntimeError(
            f"env_config has no '[{args.policy}]' section -- this copy of "
            "train_spa_beast.py is missing the policy-config injection block. "
            "Replace this file with the current version before continuing."
        )

    # THE DESYNC FIX: unwrap immediately
    env          = gym.make('SpaRobotTrain-v0')
    env.configure(env_config)
    unwrapped_env = env.unwrapped

    track_x, track_y = unwrapped_env._track_x, unwrapped_env._track_y
    num_waypoints     = len(track_x)

    if args.policy == 'cadrl':
        raise RuntimeError(
            "--policy cadrl is not usable in this project: crowd_nav/policy/cadrl.py's "
            "transform() asserts len(state.human_states) == 1, but this environment's "
            "lidar always supplies 14 human_states (7 track-boundary offsets x both walls). "
            "It will crash with an AssertionError the first time predict() records a "
            "training experience -- this isn't a config or performance issue, it's a hard "
            "incompatibility. Use --policy lstm_rl (default, lighter) or --policy sarl "
            "(heaviest, most expressive) instead."
        )

    policy = policy_factory[args.policy]()
    policy.configure(env_config)
    policy.set_device('cpu')
    policy.phase     = 'train'
    policy.time_step = 0.05
    policy.env       = env

    trainer          = Trainer(policy, env_config, 'cpu', 128)
    trainer.optimizer = torch.optim.Adam(policy.model.parameters(), lr=0.001)

    # UPGRADE: lr scheduler — decay by 0.5 every 500 episodes
    scheduler = torch.optim.lr_scheduler.StepLR(
        trainer.optimizer, step_size=500, gamma=0.5
    )

    # PERF FIX: each stored experience holds TWO JointState snapshots
    # (current + next), each carrying 14 ObservableState objects for the
    # lidar points plus a FullState for the robot -- capacity=100000 means
    # ~2.8M small Python objects alive in memory at once, on top of
    # PyTorch and matplotlib. That's tight on 8GB total system RAM,
    # especially if anything else is running. 30000 keeps several hours of
    # experience (30000 steps ~= 25 min of sim time at dt=0.05s * 32-step
    # optimize cadence) while cutting peak RAM well below the old default.
    # Raise this back up if you confirm you have RAM to spare.
    memory           = ReplayMemory(capacity=30000)

    MAX_STEPS_PER_EPISODE = 1000
    BATCH_SIZE            = 128
    best_reward           = -float('inf')
    best_lap_steps        = float('inf')
    last_episode_trajectory = []
    all_episode_rewards   = []
    lap_counter           = 0
    global_step           = 0

    # UPGRADE: CSV training log setup
    output_dir = './trained_f1_beast'
    os.makedirs(output_dir, exist_ok=True)
    log_path   = os.path.join(output_dir, 'training_log.csv')
    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow([
            'episode', 'reward', 'steps', 'epsilon',
            'best_reward', 'best_lap_steps', 'lap_counter',
            'mean_loss', 'mean_grad_norm', 'lr', 'wall_time_s',
            'max_clean_streak',
            't_predict_s', 't_envstep_s', 't_optimize_s',
        ])

    t_start = time.time()

    for episode in range(num_episodes):

        # UPGRADE: staged curriculum spawn
        if episode == num_episodes - 1:
            env.reset(phase='test')
            policy.epsilon = 0.0
        else:
            spawn_idx = curriculum_spawn_idx(episode, num_episodes, num_waypoints)
            env.reset(phase='train')
            # Override the random spawn to our curriculum choice
            unwrapped_env.closest_idx   = spawn_idx
            unwrapped_env.robot.px      = track_x[spawn_idx]
            unwrapped_env.robot.py      = track_y[spawn_idx]
            th_idx                       = (spawn_idx + 10) % num_waypoints
            heading = np.arctan2(
                track_y[th_idx] - track_y[spawn_idx],
                track_x[th_idx] - track_x[spawn_idx]
            )
            unwrapped_env.robot.theta   = heading
            unwrapped_env.robot.vx      = 15.0 * np.cos(heading)
            unwrapped_env.robot.vy      = 15.0 * np.sin(heading)
            unwrapped_env._current_speed = 15.0

            # BUGFIX (epsilon stuck high): decay over EPS_DECAY_FRACTION of
            # num_episodes, not the full span, then hold at the floor.
            # This way epsilon reaches 0.05 reliably regardless of exactly
            # how many episodes the run ends up being.
            decay_span = max(1, EPS_DECAY_FRACTION * num_episodes)
            frac       = min(1.0, episode / decay_span)
            policy.epsilon = max(0.05, 0.5 * (1 + np.cos(np.pi * frac)))

        episode_reward          = 0.0
        step_count              = 0
        current_episode_trajectory = []
        episode_losses          = []
        episode_grad_norms      = []
        had_clean_lap           = True

        # DIAGNOSTIC: time spent in each phase of the step loop, so we can
        # see exactly where wall-clock time is going (acting vs. env physics
        # vs. optimizer). Printed once per episode below.
        t_predict_total  = 0.0
        t_envstep_total  = 0.0
        t_optimize_total = 0.0

        # New metric: longest streak of consecutive steps without a boundary
        # violation this episode. Gives a finer-grained progress signal than
        # the binary "full clean lap or nothing" Laps counter.
        consecutive_clean_steps = 0
        max_consecutive_clean_steps = 0

        while step_count < MAX_STEPS_PER_EPISODE:
            car_px    = unwrapped_env.robot.px
            car_py    = unwrapped_env.robot.py
            car_theta = unwrapped_env.robot.theta
            current_episode_trajectory.append([car_px, car_py])

            lookahead  = 15
            target_idx = (unwrapped_env.closest_idx + lookahead) % num_waypoints
            gx, gy     = track_x[target_idx], track_y[target_idx]

            self_s = FullState(
                car_px, car_py,
                unwrapped_env.robot.vx, unwrapped_env.robot.vy,
                unwrapped_env.robot.radius,
                gx, gy,
                unwrapped_env.robot.v_pref,
                car_theta, 15.0
            )
            # UPGRADE: richer LiDAR (14 points)
            lidar_point_cloud = get_lidar_point_cloud(
                unwrapped_env, track_x, track_y,
                num_waypoints, unwrapped_env.closest_idx
            )
            joint_state  = JointState(self_s, lidar_point_cloud)
            state_tuple  = (joint_state.self_state, joint_state.human_states)

            t0 = time.time()
            action = policy.predict(joint_state)
            t_predict_total += time.time() - t0

            t0 = time.time()
            obs, step_reward, done, info = env.step(action)
            t_envstep_total += time.time() - t0

            episode_reward += step_reward
            global_step    += 1

            next_car_px    = unwrapped_env.robot.px
            next_car_py    = unwrapped_env.robot.py
            next_car_theta = unwrapped_env.robot.theta
            next_target_idx = (unwrapped_env.closest_idx + lookahead) % num_waypoints
            next_gx, next_gy = track_x[next_target_idx], track_y[next_target_idx]

            next_self_s = FullState(
                next_car_px, next_car_py,
                unwrapped_env.robot.vx, unwrapped_env.robot.vy,
                unwrapped_env.robot.radius,
                next_gx, next_gy,
                unwrapped_env.robot.v_pref,
                next_car_theta, 15.0
            )
            next_lidar = get_lidar_point_cloud(
                unwrapped_env, track_x, track_y,
                num_waypoints, unwrapped_env.closest_idx
            )
            next_joint_state  = JointState(next_self_s, next_lidar)
            next_state_tuple  = (next_joint_state.self_state, next_joint_state.human_states)

            memory.push((state_tuple, action, step_reward, next_state_tuple, done))

            # UPGRADE: optimize every 32 steps with PER
            if len(memory) > BATCH_SIZE and step_count % 32 == 0:
                t0 = time.time()
                result = optimize_model(memory, policy, trainer, BATCH_SIZE, global_step)
                t_optimize_total += time.time() - t0
                if result is not None:
                    loss, grad_norm = result
                    episode_losses.append(loss)
                    episode_grad_norms.append(grad_norm)

            if done:
                had_clean_lap = False
                consecutive_clean_steps = 0
                # Resurrection fix: teleport + realign
                unwrapped_env.robot.px  = track_x[unwrapped_env.closest_idx]
                unwrapped_env.robot.py  = track_y[unwrapped_env.closest_idx]
                idx_next                = (unwrapped_env.closest_idx + 10) % num_waypoints
                new_heading             = np.arctan2(
                    track_y[idx_next] - unwrapped_env.robot.py,
                    track_x[idx_next] - unwrapped_env.robot.px
                )
                unwrapped_env.robot.theta = new_heading
                unwrapped_env.robot.vx    = 15.0 * np.cos(new_heading)
                unwrapped_env.robot.vy    = 15.0 * np.sin(new_heading)
                unwrapped_env._current_speed  = 15.0
                unwrapped_env.env_step_counter = 0
            else:
                consecutive_clean_steps += 1
                if consecutive_clean_steps > max_consecutive_clean_steps:
                    max_consecutive_clean_steps = consecutive_clean_steps

            step_count += 1

        # UPGRADE: best-lap tracking
        if had_clean_lap and step_count == MAX_STEPS_PER_EPISODE:
            lap_counter += 1
            if step_count < best_lap_steps:
                best_lap_steps = step_count
                torch.save(
                    policy.model.state_dict(),
                    os.path.join(output_dir, 'rl_model_bestlap.pth')
                )

        last_episode_trajectory = current_episode_trajectory
        all_episode_rewards.append(episode_reward)

        # Save best-reward model
        if episode_reward > best_reward:
            best_reward = episode_reward
            torch.save(
                policy.model.state_dict(),
                os.path.join(output_dir, 'rl_model_best.pth')
            )

        # UPGRADE: periodic checkpoint every 100 episodes
        if episode % 100 == 0 and episode > 0:
            torch.save(
                policy.model.state_dict(),
                os.path.join(output_dir, f'rl_model_ep{episode:04d}.pth')
            )

        # UPGRADE: lr scheduler step
        scheduler.step()

        # UPGRADE: CSV log row
        mean_loss      = float(np.mean(episode_losses))      if episode_losses      else 0.0
        mean_grad_norm = float(np.mean(episode_grad_norms))  if episode_grad_norms  else 0.0
        wall_time      = time.time() - t_start
        current_lr     = trainer.optimizer.param_groups[0]['lr']

        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([
                episode, f'{episode_reward:.2f}', step_count,
                f'{policy.epsilon:.4f}', f'{best_reward:.2f}',
                best_lap_steps, lap_counter,
                f'{mean_loss:.4f}', f'{mean_grad_norm:.4f}',
                f'{current_lr:.6f}', f'{wall_time:.1f}',
                max_consecutive_clean_steps,
                f'{t_predict_total:.2f}', f'{t_envstep_total:.2f}', f'{t_optimize_total:.2f}',
            ])

        if episode % 10 == 0:
            curriculum_phase = (
                "EASY"   if episode / num_episodes < 0.20 else
                "MEDIUM" if episode / num_episodes < 0.50 else
                "HARD"
            )
            episode_wall_time = t_predict_total + t_envstep_total + t_optimize_total
            print(
                f"[EP {episode:04d}/{num_episodes}] "
                f"R:{episode_reward:8.2f} | "
                f"Steps:{step_count:4d} | "
                f"ε:{policy.epsilon:.3f} | "
                f"Best:{best_reward:.2f} | "
                f"Laps:{lap_counter} | "
                f"CleanStreak:{max_consecutive_clean_steps:4d} | "
                f"Phase:{curriculum_phase} | "
                f"Loss:{mean_loss:.3f} | "
                f"t[predict/env/opt]:{t_predict_total:.1f}/{t_envstep_total:.1f}/{t_optimize_total:.1f}s "
                f"(ep_total:{episode_wall_time:.1f}s)"
            )

    print("\n✔ Training run finished completely.")
    print(f"   Best reward      : {best_reward:.2f}")
    print(f"   Best lap steps   : {best_lap_steps}")
    print(f"   Total laps       : {lap_counter}")
    print(f"   Log saved to     : {log_path}")

    # Save trajectory and full reward history for renderer
    np.save('trajectory.npy',     np.array(last_episode_trajectory))
    np.save('reward_history.npy', np.array(all_episode_rewards))
    print("   trajectory.npy   : saved")
    print("   reward_history.npy: saved")

    if len(last_episode_trajectory) > 0:
        env.save_simulation_gif(last_episode_trajectory, all_episode_rewards)

    env.close()


if __name__ == '__main__':
    train()