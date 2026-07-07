import sys
import os
import gym
import configparser
import numpy as np
from gym.envs.registration import register

BASE_WORKSPACE = '/home/user/crowdnav_base_stable/crowdnav_gym'
if os.path.exists(BASE_WORKSPACE):
    if BASE_WORKSPACE not in sys.path:
        sys.path.insert(0, BASE_WORKSPACE)
    nested_nav = os.path.join(BASE_WORKSPACE, 'crowd_nav')
    if nested_nav not in sys.path:
        sys.path.insert(0, nested_nav)

try:
    register(id='SpaRobotSim-v0', entry_point='spa_crowd_env:SpaCircuitEnv')
except gym.error.Error:
    pass

def main():
    print("\n🚀 Launching Safe Terminal Telemetry Core...")
    config_path = './crowd_nav/configs/env.config'
    if not os.path.exists(config_path):
        config_path = '/home/user/crowdnav_base_stable/crowdnav_gym/crowd_nav/configs/env.config'
        
    env_config = configparser.RawConfigParser()
    env_config.read(config_path)

    try:
        env = gym.make('SpaRobotSim-v0')
        env.configure(env_config)
        env.reset(phase='test', test_case=0, number=0)
        
        track_x = env._track_x
        track_y = env._track_y
        num_waypoints = len(track_x)
        DT = env.time_step 

        trajectory_history = []
        step_count = 0
        MAX_STEPS = 5000 

        print("🟢 Running curvature-adaptive pure-pursuit steering tracking alignment...\n")

        # --- Pure-pursuit / speed tuning constants -------------------------
        # BUGFIX (was: "not taking proper turns"): the old controller used a
        # FIXED 15-waypoint lookahead and commanded rotation_rate =
        # angle_diff / DT. That formula asks the car to close the ENTIRE
        # heading error in a single 0.05s tick -- it isn't a real steering
        # law, it just saturates the [-1.5, 1.5] rad/s action limit almost
        # every step (bang-bang steering), and it never slows down for tight
        # corners. At a constant 22 m/s with omega capped at 1.5 rad/s, the
        # achievable turn radius is v/omega ~= 14.7 m, which is wider than
        # sharp corners like La Source or the Bus Stop chicane -- so the car
        # physically cannot make the turn and runs off track.
        #
        # Fix: (1) a real pure-pursuit curvature law
        #          omega = v * 2*sin(alpha) / L_d
        #      which is proportional/self-limiting instead of bang-bang, and
        #      (2) slow down before/through corners based on how sharp the
        #      curvature is, instead of holding a constant 22 m/s everywhere.
        LOOKAHEAD_DIST   = 12.0   # metres, not waypoint-count (robust to waypoint spacing)
        MAX_SEARCH_STEPS = 60     # safety cap so the lookahead search can't run away
        MAX_SPEED        = 22.0
        MIN_CORNER_SPEED = 8.0
        CURVATURE_GAIN   = 9.0    # higher = brakes harder for sharp corners

        while step_count < MAX_STEPS:
            car_px = env.robot.px
            car_py = env.robot.py
            car_theta = env.robot.theta
            trajectory_history.append([car_px, car_py])

            # --- distance-based lookahead target (not a fixed step count) --
            target_idx = env.closest_idx
            for i in range(1, MAX_SEARCH_STEPS + 1):
                idx = (env.closest_idx + i) % num_waypoints
                d = np.hypot(track_x[idx] - car_px, track_y[idx] - car_py)
                target_idx = idx
                if d >= LOOKAHEAD_DIST:
                    break
            target_x = track_x[target_idx]
            target_y = track_y[target_idx]

            dx = target_x - car_px
            dy = target_y - car_py
            L_d = max(np.hypot(dx, dy), 0.5)
            target_theta = np.arctan2(dy, dx)
            alpha = (target_theta - car_theta + np.pi) % (2 * np.pi) - np.pi

            # --- curvature estimate a bit further ahead, to brake EARLY ---
            near_idx = (env.closest_idx + 5) % num_waypoints
            far_idx  = (env.closest_idx + 25) % num_waypoints
            h_near = np.arctan2(track_y[(near_idx + 5) % num_waypoints] - track_y[near_idx],
                                 track_x[(near_idx + 5) % num_waypoints] - track_x[near_idx])
            h_far  = np.arctan2(track_y[(far_idx + 5) % num_waypoints] - track_y[far_idx],
                                 track_x[(far_idx + 5) % num_waypoints] - track_x[far_idx])
            turn_ahead = abs((h_far - h_near + np.pi) % (2 * np.pi) - np.pi)

            # Real pure-pursuit curvature law (proportional, self-limiting)
            curvature    = 2.0 * np.sin(alpha) / L_d
            target_speed = max(MIN_CORNER_SPEED, MAX_SPEED - CURVATURE_GAIN * turn_ahead)
            target_rotation_rate = curvature * target_speed

            # Step the environment with exact velocity configurations
            obs, reward, done, info = env.step([target_speed, target_rotation_rate])
            
            if step_count % 100 == 0:
                print(f"[STEP {step_count:05d}] | Pos: ({car_px:7.1f}, {car_py:7.1f}) | Waypoint: {env.closest_idx:4d}/{num_waypoints}")

            if done:
                print("❌ Out of bounds tracking error registered.")
                break

            # Complete Lap condition criteria check
            if env.closest_idx >= (num_waypoints - 5) and step_count > 500:
                print(f"\n🏁 LAP OVERVIEW: Crossed the grid finish line cleanly at step {step_count}!")
                break
                
            step_count += 1
            
        # Export visual logs
        if len(trajectory_history) > 0:
            env.save_simulation_gif(trajectory_history)
                
    except Exception as e:
        print(f"❌ Error logged in math loop pipeline: {e}")
    finally:
        if 'env' in locals():
            env.close()

if __name__ == "__main__":
    main()