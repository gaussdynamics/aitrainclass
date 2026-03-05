"""
Manual driving mode for TrainStopEnv.
LEFT=brake, RIGHT=throttle, no key=coast. R=reset, ESC=quit, SPACE=toggle slow-motion.
Shows timer + score; prints best stop error and final time at end.
"""

import sys
import time

# Add project root so we can import trainstop_env
if __name__ == "__main__":
    import os
    _root = os.path.dirname(os.path.abspath(__file__))
    if _root not in sys.path:
        sys.path.insert(0, _root)

from trainstop_env import TrainStopEnv, ACTION_BRAKE, ACTION_COAST, ACTION_THROTTLE


def run_manual_drive() -> None:
    # Unlimited time for manual driving (no step limit)
    env = TrainStopEnv(render_mode="human", max_steps=999_999)
    env.display_mode = "MANUAL"

    try:
        import pygame
    except ImportError:
        print("pygame is required for manual_drive. Install with: pip install pygame")
        env.close()
        return

    obs, _ = env.reset()
    total_reward = 0.0
    step_count = 0
    best_stop_error: float | None = None  # min |x - x_target| when speed was small
    v_stop_threshold = env.v_stop_threshold
    x_target = env.x_target

    slow_motion = False
    running = True

    print("Controls: LEFT=brake, RIGHT=throttle, no key=coast. R=reset, ESC=quit, SPACE=slow-motion")
    print("Goal: Stop inside the green station zone and hold for a moment.")

    # Initialize pygame window (env only inits pygame on first render())
    env.render()

    while running:
        # Poll keyboard
        action = ACTION_COAST
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                    break
                if event.key == pygame.K_r:
                    obs, _ = env.reset()
                    total_reward = 0.0
                    step_count = 0
                    best_stop_error = None
                    continue
                if event.key == pygame.K_SPACE:
                    slow_motion = not slow_motion
                    print("Slow motion:", "ON" if slow_motion else "OFF")

        if not running:
            break

        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]:
            action = ACTION_BRAKE
        elif keys[pygame.K_RIGHT]:
            action = ACTION_THROTTLE

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step_count += 1

        # Track best stop: when speed is small, record error
        x, v = obs[0], obs[1]
        if abs(v) <= v_stop_threshold:
            err = abs(x - x_target)
            if best_stop_error is None or err < best_stop_error:
                best_stop_error = err

        env.render()

        if terminated:
            print("\n*** SUCCESS! Train stopped at the station. ***")
            break
        if truncated:
            print("\n*** Episode ended (time limit or overshoot). ***")
            break

        if slow_motion:
            time.sleep(0.15)

    # Summary
    elapsed = step_count * env.dt
    print("\n--- Summary ---")
    print(f"Total time: {elapsed:.2f} s")
    print(f"Total reward: {total_reward:.2f}")
    if best_stop_error is not None:
        print(f"Best stop error (min |x - target| when slow): {best_stop_error:.3f} m")
    else:
        print("Best stop error: N/A (train never came to rest)")
    env.close()


if __name__ == "__main__":
    run_manual_drive()
