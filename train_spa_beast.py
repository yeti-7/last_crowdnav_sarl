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
    sys.path.insert(0, BASE_WORKSPACE)

try:
    register(id='SpaRobotTrain-v0', entry_point='spa_crowd_env:SpaCircuitEnv')
except gym.error.Error:
    pass

torch.set_num_threads(4)

def get_lidar_point_cloud(env, track_x, track_y, num_waypoints, closest_idx):
    lidar_hits = []
    offsets = [-5, 0, 4, 8, 12, 20, 35]
    for offset in offsets:
        idx = (closest_idx + offset) % num_waypoints
        cx, cy = track_x[idx], track_y[idx]
        idx_next = (idx + 1) % num_waypoints
        heading = np.arctan2(track_y[idx_next] - cy, track_x[idx_next] - cx)
        perp = heading + np.pi / 2.0
        w = env._half_width[idx]
        from crowd_sim.envs.utils.state import ObservableState
        for side in [+1.0, -1.0]:
            lidar_hits.append(ObservableState(cx + side * w * np.cos(perp), cy + side * w * np.sin(perp), 0.0, 0.0, 0.2))
    return lidar_hits

def train():
    env_config = configparser.RawConfigParser()
    config_path = os.path.join(BASE_WORKSPACE, 'crowd_nav/configs/env.config')
    if os.path.exists(config_path):
        env_config.read(config_path)

    # 🛡️ RUNTIME PARAMETER INJECTION: Restored missing elements to completely eliminate NoSectionError bugs
    sections_and_options = [
        ('sim',    [('human_num', '14')]),
        ('action_space', [
            ('kinematics',      'unicycle'),
            ('speed_samples',   '5'),
            ('rotation_samples','8'),
            ('sampling',        'exponential'),
            ('query_env',       'false'),
        ]),
        ('rl',     [('gamma', '0.95'), ('lr', '0.001')]),
        ('om',     [('cell_num', '10'), ('cell_size', '0.25'), ('om_channel_size', '3')]),
        ('lstm_rl', [
            ('global_state_dim',    '50'),
            ('mlp1_dims',           '150, 100, 100, 1'),
            ('mlp2_dims',           '150, 100, 100, 1'),
            ('with_om',             'false'),
            ('with_interaction_module', 'false'),
            ('multiagent_training', 'false'),
        ]),
        ('env',     [('time_step', '0.05')]),
        ('trainer', [('lr', '0.001')]),
        ('robot',   [('visible', 'true'), ('v_pref', '25.0'), ('radius', '1.0')]), # Fixed visible attribute bug
    ]
    for section, options in sections_and_options:
        if not env_config.has_section(section):
            env_config.add_section(section)
        for option, value in options:
            if not env_config.has_option(section, option):
                env_config.set(section, option, value)

    env = gym.make('SpaRobotTrain-v0')
    env.configure(env_config)
    unwrapped_env = env.unwrapped

    from crowd_nav.policy.policy_factory import policy_factory
    from crowd_nav.utils.trainer import Trainer
    from crowd_nav.utils.memory import ReplayMemory
    from crowd_sim.envs.utils.state import JointState, FullState

    policy = policy_factory['lstm_rl']()
    policy.configure(env_config)
    policy.set_device('cpu')
    policy.phase = 'train'

    # BUGFIX (crash): cadrl.py's propagate() -- called from multi_human_rl.py's
    # predict() on every NON-random (exploit) action selection -- reads
    # self.time_step directly, but nothing was ever setting it on the policy
    # object itself (env.time_step and robot.time_step are separate
    # attributes on different objects). This stayed invisible early in
    # training because epsilon starts near 1.0, so almost every action comes
    # from the random-explore branch, which skips propagate() entirely --
    # it only surfaces once a rare exploit roll actually happens.
    policy.time_step = unwrapped_env.time_step

    # BUGFIX (crash, same root cause as time_step above): multi_human_rl.py's
    # compute_reward() -- used on predict()'s exploit branch since query_env
    # is False -- reads self.env.discomfort_dist / .collision_penalty /
    # .discomfort_penalty_factor directly off the policy's own `env`
    # attribute. A standard CrowdNav train.py wires this with
    # robot.set_policy(policy) + policy.set_env(env) + env.set_robot(robot)
    # as a matched trio; this script never did any of the three, so
    # policy.env stayed None. spa_crowd_env.py's configure() already sets
    # exactly the attributes compute_reward() needs (collision_penalty,
    # discomfort_dist, discomfort_penalty_factor, time_limit, success_reward)
    # for this exact purpose -- they just weren't reachable from the policy.
    policy.env = unwrapped_env
    memory = ReplayMemory(capacity=30000)

    # LEARNING LOOP FIX (critical): this was previously
    #   trainer = Trainer(policy, env_config, 'cpu', 128)
    # which is wrong on both arguments against your actual trainer.py:
    #   - Trainer.__init__(self, model, memory, device, batch_size) expects
    #     the raw nn.Module in `model` -- optimize_epoch() calls
    #     self.model(inputs) directly, which only works on the ValueNetwork
    #     itself (policy.model), not the policy wrapper object.
    #   - the 2nd argument must be the ReplayMemory instance so
    #     DataLoader(self.memory, ...) has something Dataset-shaped to draw
    #     batches from -- env_config (a RawConfigParser) was being passed
    #     there instead, so no training data could ever have been loaded.
    trainer = Trainer(policy.model, memory, 'cpu', 128)
    trainer.optimizer = torch.optim.Adam(policy.model.parameters(), lr=0.001)

    track_x, track_y = unwrapped_env._track_x, unwrapped_env._track_y
    num_waypoints = len(track_x)

    # EPISODE BUDGET FIX: this used to be a flat 6000-step cap regardless of
    # actual track length. At dt=0.05 that's only 300 simulated seconds --
    # under a real Spa lap (~7,004m) even at a generous constant 20 m/s
    # (6000m covered), and well under it at the lower end of the action
    # space or while a still-learning policy is slow through corners. Every
    # episode was hitting the step cap before the car could ever reach the
    # second half of the track, regardless of how well it was driving.
    # Compute the real centerline arc length instead of guessing, and size
    # the budget off a conservative (not optimal) average speed so a
    # still-learning policy has enough steps to actually attempt a lap.
    track_length_m = float(np.sum(np.hypot(np.diff(track_x), np.diff(track_y))))
    CONSERVATIVE_AVG_SPEED = 8.0   # m/s -- well below the 5-25 m/s action range,
                                    # deliberately pessimistic since an early
                                    # policy will be slow and imprecise through corners
    SAFETY_FACTOR = 1.5            # headroom for a non-optimal racing line
    MAX_STEPS_PER_EPISODE = int(track_length_m / CONSERVATIVE_AVG_SPEED / 0.05 * SAFETY_FACTOR)

    num_episodes = 2000   # was 10 -- that was a pipeline smoke test, not training
    all_episode_rewards = []
    lap_completions = 0

    print(f"Track length: {track_length_m:.0f}m | Episode budget: {MAX_STEPS_PER_EPISODE} steps "
          f"(~{MAX_STEPS_PER_EPISODE * 0.05:.0f}s simulated)")

    print("\n🚀 LAUNCHING PROTECTED TRAINING SESSION (BUGEXPLOIT PROFECTION ON) 🚀\n")

    CHECKPOINT_EVERY = 50
    MIN_MEMORY_BEFORE_TRAINING = 128   # == batch_size; optimize_epoch's DataLoader needs at least this many samples
    os.makedirs('checkpoints', exist_ok=True)

    for episode in range(num_episodes):
        env.reset(phase='train')
        policy.epsilon = max(0.05, 0.5 * (1 + np.cos(np.pi * (episode / num_episodes))))

        episode_reward = 0.0
        step_count = 0
        current_episode_trajectory = []

        # LEARNING LOOP FIX: these two lists are the piece that was missing
        # entirely -- per-step training data. episode_states holds the
        # transformed input tensor the value network actually sees
        # (policy.last_state, set inside predict() during train phase,
        # exactly like cadrl.py/sarl.py's `self.last_state = self.transform(state)`).
        # episode_rewards holds the matching per-step reward, which gets
        # converted into a discounted-return regression target below once
        # the episode ends.
        episode_states  = []
        episode_rewards = []

        # QUALITY FIX: min_dist (FullState's last field) is a real input
        # feature to the value network -- cadrl.py's rotate() concatenates
        # it directly into every state tensor the network sees. It was
        # previously hardcoded to a constant 15.0 on every step for every
        # position on track, giving the network zero wall-proximity signal
        # through this channel. spa_crowd_env.py's step() already computes
        # the real remaining margin (track half-width minus deviation from
        # centerline) and returns it as info['deviation']; track it here
        # and feed the real value in one step later (unavoidable one-step
        # lag: this step's action needs a value before this step's env.step()
        # has run, so we use the most recent margin we actually know).
        last_margin = float(unwrapped_env._half_width[unwrapped_env.closest_idx])

        while step_count < MAX_STEPS_PER_EPISODE:
            car_px, car_py, car_theta = unwrapped_env.robot.px, unwrapped_env.robot.py, unwrapped_env.robot.theta
            current_episode_trajectory.append([car_px, car_py])

            target_idx = (unwrapped_env.closest_idx + 15) % num_waypoints
            self_s = FullState(car_px, car_py, unwrapped_env.robot.vx, unwrapped_env.robot.vy, unwrapped_env.robot.radius, track_x[target_idx], track_y[target_idx], unwrapped_env.robot.v_pref, car_theta, last_margin)
            joint_state = JointState(self_s, get_lidar_point_cloud(unwrapped_env, track_x, track_y, num_waypoints, unwrapped_env.closest_idx))

            action = policy.predict(joint_state)
            obs, step_reward, done, info = env.step(action)
            episode_reward += step_reward
            step_count += 1

            # QUALITY FIX: remaining margin = local track half-width minus how
            # far off centerline the car actually is right now -- this is
            # what gets fed as min_dist on the NEXT step's FullState above.
            local_half_width = float(unwrapped_env._half_width[unwrapped_env.closest_idx])
            last_margin = max(local_half_width - float(info.get('deviation', 0.0)), 0.0)

            if hasattr(policy, 'last_state') and policy.last_state is not None:
                episode_states.append(policy.last_state.detach())
                episode_rewards.append(step_reward)

            # 🛡️ ANTI-EXPLOIT SWITCH: Stops the loop immediately on done to eliminate the infinite loop reward glitch
            if done:
                break

        # LEARNING LOOP FIX: convert this episode's (state, reward) pairs
        # into (state, discounted-return) training pairs and push them into
        # memory. gamma_bar mirrors the standard CrowdNav discounting
        # convention (discount scaled by real elapsed time * v_pref, not
        # raw step count) using policy.gamma, set inside policy.configure()
        # from env_config's [rl] gamma. Computed backwards from the last
        # step so each state's target is "reward here + discounted future
        # reward", i.e. a Monte-Carlo return -- simple and correct, though a
        # bootstrapped target network (separate from policy.model) is the
        # standard next refinement once this baseline is confirmed learning.
        if len(episode_rewards) > 0:
            gamma_bar = policy.gamma ** (unwrapped_env.time_step * unwrapped_env.robot.v_pref)
            returns = [0.0] * len(episode_rewards)
            returns[-1] = episode_rewards[-1]
            for i in range(len(episode_rewards) - 2, -1, -1):
                returns[i] = episode_rewards[i] + gamma_bar * returns[i + 1]
            for state_tensor, value in zip(episode_states, returns):
                memory.push((state_tensor, torch.Tensor([value])))

        # LEARNING LOOP FIX: this is the call that was missing entirely --
        # without it, memory just accumulates and policy.model's weights
        # never move regardless of how much data is pushed above.
        if len(memory) >= MIN_MEMORY_BEFORE_TRAINING:
            trainer.optimize_epoch(1)

        all_episode_rewards.append(episode_reward)
        lap_completed = bool(info.get('lap_completed', False))
        lap_completions += int(lap_completed)
        progress_pct = info.get('lap_progress_frac', 0.0) * 100.0

        status = "🏁 LAP COMPLETE" if lap_completed else ("💥 OOB" if info.get('is_out_of_bounds') else
                  ("↩️ WRONG WAY" if info.get('is_wrong_way') else "⏱️ STEP CAP"))
        print(f"[EP {episode:04d}/{num_episodes}] Reward: {episode_reward:8.1f} | Steps: {step_count:5d} | "
              f"Progress: {progress_pct:5.1f}% | {status} | Laps completed so far: {lap_completions} | "
              f"Memory: {len(memory)}")

        if (episode + 1) % CHECKPOINT_EVERY == 0:
            ckpt_path = f'checkpoints/policy_ep{episode + 1}.pth'
            torch.save(policy.model.state_dict(), ckpt_path)
            print(f"   💾 Checkpoint saved: {ckpt_path}")

    torch.save(policy.model.state_dict(), 'checkpoints/policy_final.pth')
    print(f"\n✅ Training complete. {lap_completions}/{num_episodes} episodes finished a full lap.")

    np.save('trajectory.npy', np.array(current_episode_trajectory))
    np.save('reward_history.npy', np.array(all_episode_rewards))
    env.save_simulation_gif(current_episode_trajectory, all_episode_rewards)
    env.close()

if __name__ == '__main__':
    train()