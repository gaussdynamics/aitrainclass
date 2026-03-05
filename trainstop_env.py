"""
TrainStopEnv — Gymnasium environment for train stopping at a station.
Discrete actions: 0=brake, 1=coast, 2=throttle.
Observations: [x, v, d] where d = x_target - x.
Windows-friendly; supports render_mode "human" (pygame) and "rgb_array" (matplotlib).
"""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

# Optional rendering backends
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use("Agg")  # No display for rgb_array
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False


# Action constants
ACTION_BRAKE = 0
ACTION_COAST = 1
ACTION_THROTTLE = 2


class TrainStopEnv(gym.Env[np.ndarray, int]):
    """
    Train stopping at a station. Simple 1D physics with traction, brake, and resistance.
    Success: within platform_half_width of x_target and near-rest for stop_hold_steps.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        *,
        dt: float = 0.1,
        track_length: float = 200.0,
        x_start: float = 20.0,
        x_target: float = 160.0,
        v_max: float = 20.0,
        m: float = 80000.0,
        F_trac: float = 50000.0,
        F_brake: float = 90000.0,
        c0: float = 2000.0,
        c1: float = 800.0,
        c2: float = 50.0,
        platform_half_width: float = 2.0,
        v_stop_threshold: float = 0.2,
        stop_hold_steps: int = 10,
        max_steps: int = 400,
        overshoot_margin: float = 30.0,
        render_mode: str | None = None,
        # Reward shaping
        k1: float = 1.0,
        sigma: float = 20.0,
        k2: float = 0.02,
        k3: float = 0.05,
    ) -> None:
        super().__init__()
        self.dt = dt
        self.track_length = track_length
        self.x_start = x_start
        self.x_target = x_target
        self.v_max = v_max
        self.m = m
        self.F_trac = F_trac
        self.F_brake = F_brake
        self.c0, self.c1, self.c2 = c0, c1, c2
        self.platform_half_width = platform_half_width
        self.v_stop_threshold = v_stop_threshold
        self.stop_hold_steps = stop_hold_steps
        self.max_steps = max_steps
        self.overshoot_margin = overshoot_margin
        self.render_mode = render_mode
        self.k1, self.sigma, self.k2, self.k3 = k1, sigma, k2, k3

        # Observation: x, v, d (d = x_target - x)
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, -track_length], dtype=np.float32),
            high=np.array([track_length, v_max, track_length], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(3)  # 0=brake, 1=coast, 2=throttle

        # State (updated each step)
        self._x: float = 0.0
        self._v: float = 0.0
        self._step_count: int = 0
        self._stop_hold_count: int = 0
        self._prev_d: float = 0.0
        self._prev_action: int = ACTION_COAST
        self._last_action: int = ACTION_COAST
        self._last_accel: float = 0.0

        # Pygame for human render
        self._screen: Any = None
        self._clock: Any = None
        self._font: Any = None
        # Matplotlib for rgb_array
        self._fig: Any = None
        self._ax: Any = None

        # Display mode label (set by manual_drive or eval code)
        self._display_mode: str = "TRAINING"

    def _F_resist(self, v: float) -> float:
        """Resistance opposes motion; zero when v==0."""
        if v == 0:
            return 0.0
        return self.c0 + self.c1 * abs(v) + self.c2 * v * v

    def _F_action(self, action: int) -> float:
        if action == ACTION_THROTTLE:
            return self.F_trac
        if action == ACTION_BRAKE:
            return -self.F_brake
        return 0.0

    def _step_physics(self, action: int) -> None:
        F = self._F_action(action) - (np.sign(self._v) if self._v != 0 else 0) * self._F_resist(self._v)
        a = F / self.m
        self._last_accel = a
        self._v = np.clip(self._v + a * self.dt, 0.0, self.v_max)
        self._x = np.clip(self._x + self._v * self.dt, 0.0, self.track_length)
        self._last_action = action

    def _get_obs(self) -> np.ndarray:
        d = self.x_target - self._x
        return np.array([self._x, self._v, d], dtype=np.float32)

    def _reward_step(self, action: int, terminated: bool) -> float:
        d = self.x_target - self._x
        prev_d = self._prev_d

        r_progress = self.k1 * (abs(prev_d) - abs(d))
        near = math.exp(-((d / self.sigma) ** 2))
        r_speed = -self.k2 * (self._v * self._v) * near
        r_switch = -self.k3 if action != self._prev_action else 0.0
        r_time = -0.01

        r = r_progress + r_speed + r_switch + r_time
        if terminated:
            r += 100.0
        return r

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._x = self.x_start
        self._v = 0.0
        self._step_count = 0
        self._stop_hold_count = 0
        self._prev_d = self.x_target - self._x
        self._prev_action = ACTION_COAST
        self._last_action = ACTION_COAST
        self._last_accel = 0.0
        obs = self._get_obs()
        info: dict[str, Any] = {}
        return obs, info

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._step_count += 1
        self._step_physics(action)

        d = self.x_target - self._x
        in_platform = abs(self._x - self.x_target) <= self.platform_half_width
        near_rest = abs(self._v) <= self.v_stop_threshold

        if in_platform and near_rest:
            self._stop_hold_count += 1
        else:
            self._stop_hold_count = 0

        terminated = self._stop_hold_count >= self.stop_hold_steps
        truncated = (
            self._step_count >= self.max_steps
            or self._x > self.x_target + self.overshoot_margin
            or self._x >= self.track_length
        )

        reward = self._reward_step(action, terminated)
        self._prev_d = self.x_target - self._x
        self._prev_action = action

        obs = self._get_obs()
        info = {
            "x": self._x,
            "v": self._v,
            "d": d,
            "success": terminated,
            "step": self._step_count,
        }
        return obs, reward, terminated, truncated, info

    @property
    def x(self) -> float:
        return self._x

    @property
    def v(self) -> float:
        return self._v

    @property
    def last_action(self) -> int:
        return self._last_action

    @property
    def last_accel(self) -> float:
        return self._last_accel

    @property
    def display_mode(self) -> str:
        return self._display_mode

    @display_mode.setter
    def display_mode(self, value: str) -> None:
        self._display_mode = value

    def render(self) -> np.ndarray | None:
        if self.render_mode == "human":
            return self._render_pygame()
        if self.render_mode == "rgb_array":
            return self._render_rgb_array()
        return None

    def _render_pygame(self) -> None:
        if not PYGAME_AVAILABLE:
            return None
        if self._screen is None:
            pygame.init()
            self._screen = pygame.display.set_mode((900, 300), pygame.RESIZABLE)
            pygame.display.set_caption("Train Stop Environment")
            self._clock = pygame.time.Clock()
            # Retro readout: monospace for values, default for labels
            try:
                self._font = pygame.font.SysFont("consolas", 16)
                self._font_label = pygame.font.SysFont("consolas", 14)
            except Exception:
                self._font = pygame.font.SysFont("arial", 16)
                self._font_label = pygame.font.SysFont("arial", 14)

        pygame.event.pump()
        self._clock.tick(self.metadata["render_fps"])

        # Cassette futurism palette (HUD + scene)
        _bg = (22, 20, 18)
        _border = (70, 55, 35)
        _grid = (38, 34, 28)
        _label = (140, 120, 80)
        _value = (255, 200, 100)
        _value_dim = (200, 160, 70)
        _meter_bg = (40, 35, 28)
        _meter_fill = (255, 180, 60)
        _meter_brake = (255, 90, 60)
        _meter_thrust = (100, 255, 120)
        _rail = (85, 70, 45)
        _station_fill = (45, 65, 40)
        _station_border = (75, 95, 55)
        _train_fill = (200, 110, 50)
        _train_border = (255, 180, 100)
        _wheel = (35, 30, 22)
        _wheel_rim = (65, 55, 38)
        _headlight = (255, 220, 120)

        w, h = self._screen.get_size()
        self._screen.fill(_bg)
        hud_width = 200
        for i in range(hud_width, w, 40):
            pygame.draw.line(self._screen, _grid, (i, 0), (i, h), 1)
        x0 = hud_width + 20
        scale = (w - x0 - 20) / self.track_length

        # Track at bottom of scene: rail runs under the wheels
        y_rail = h - 50
        wheel_radius = 6
        wheel_center_y = y_rail - wheel_radius

        # Track line (at base of wheels)
        pygame.draw.line(self._screen, _rail, (x0, y_rail), (w - 20, y_rail), 3)

        # Station zone
        sx = x0 + (self.x_target - self.platform_half_width) * scale
        sw = max(4, 2 * self.platform_half_width * scale)
        station_rect = pygame.Rect(int(sx), wheel_center_y - 25, int(sw), 50)
        pygame.draw.rect(self._screen, _station_fill, station_rect, 0)
        pygame.draw.rect(self._screen, _station_border, station_rect, 2)

        # Train: body above wheels, wheels on the rail
        tx = x0 + self._x * scale
        body_h = 36
        train_rect = pygame.Rect(int(tx) - 20, wheel_center_y - body_h, 40, body_h)
        pygame.draw.rect(self._screen, _train_fill, train_rect, 0)
        pygame.draw.rect(self._screen, _train_border, train_rect, 2)
        for wx in [int(tx) - 12, int(tx) + 12]:
            pygame.draw.circle(self._screen, _wheel, (wx, wheel_center_y), wheel_radius)
            pygame.draw.circle(self._screen, _wheel_rim, (wx, wheel_center_y), wheel_radius - 2)
        pts = [(int(tx) + 22, wheel_center_y - 5), (int(tx) + 22, wheel_center_y + 5), (int(tx) + 28, wheel_center_y)]
        pygame.draw.polygon(self._screen, _headlight, pts)

        # HUD panel
        hud_rect = pygame.Rect(0, 0, hud_width, h)
        pygame.draw.rect(self._screen, _bg, hud_rect, 0)
        pygame.draw.rect(self._screen, _border, hud_rect, 2)
        pygame.draw.line(self._screen, _border, (hud_width - 1, 0), (hud_width - 1, h), 1)

        px, py = 14, 16
        line_h = 20
        block_gap = 18

        # ——— MODE (taller box so label and value aren’t crowded) ———
        mode_rect = pygame.Rect(px, py, hud_width - 2 * px, 38)
        pygame.draw.rect(self._screen, _meter_bg, mode_rect, 0)
        pygame.draw.rect(self._screen, _border, mode_rect, 1)
        mode_text = self._font_label.render("MODE", True, _label)
        self._screen.blit(mode_text, (px + 6, py + 6))
        val_text = self._font.render(self._display_mode, True, _value)
        self._screen.blit(val_text, (px + 6, py + 22))
        py += mode_rect.h + block_gap

        # ——— SPEED (label + value + segmented bar) ———
        self._screen.blit(self._font_label.render("SPEED", True, _label), (px, py))
        py += line_h
        speed_str = f"{self._v:.1f} m/s"
        mph_str = f"{self._v * 2.237:.0f} mph"
        self._screen.blit(self._font.render(speed_str, True, _value), (px, py))
        self._screen.blit(self._font_label.render(mph_str, True, _value_dim), (px + 72, py + 2))
        py += line_h + 6
        bar_w = hud_width - 2 * px
        bar_h = 14
        segs = 12
        seg_w = max(2, (bar_w - (segs - 1) * 2) // segs)
        meter_rect = pygame.Rect(px, py, bar_w, bar_h)
        pygame.draw.rect(self._screen, _meter_bg, meter_rect, 0)
        pygame.draw.rect(self._screen, _border, meter_rect, 1)
        n_fill = int(segs * (self._v / self.v_max)) if self.v_max > 0 else 0
        for i in range(segs):
            sx = px + 2 + i * (seg_w + 2)
            if i < n_fill:
                pygame.draw.rect(self._screen, _meter_fill, (sx, py + 2, seg_w, bar_h - 4), 0)
        py += bar_h + block_gap

        # ——— ACCEL (label + value + centered segmented bar) ———
        self._screen.blit(self._font_label.render("ACCEL", True, _label), (px, py))
        py += line_h
        accel_str = f"{self._last_accel:.2f} m/s^2"
        self._screen.blit(self._font.render(accel_str, True, _value), (px, py))
        py += line_h + 6
        amax = max(self.F_trac, self.F_brake) / self.m
        norm = (self._last_accel / amax) if amax > 0 else 0
        norm = np.clip(norm, -1, 1)
        half_segs = segs // 2
        pygame.draw.rect(self._screen, _meter_bg, (px, py, bar_w, bar_h), 0)
        pygame.draw.rect(self._screen, _border, (px, py, bar_w, bar_h), 1)
        mid = px + bar_w // 2
        if norm >= 0:
            n_fill_acc = int(half_segs * norm)
            for i in range(n_fill_acc):
                sx = mid + 2 + i * (seg_w + 2)
                pygame.draw.rect(self._screen, _meter_thrust, (sx, py + 2, seg_w, bar_h - 4), 0)
        else:
            n_fill_acc = int(half_segs * (-norm))
            for i in range(n_fill_acc):
                sx = mid - 2 - (i + 1) * (seg_w + 2)
                pygame.draw.rect(self._screen, _meter_brake, (sx, py + 2, seg_w, bar_h - 4), 0)
        py += bar_h + block_gap

        # ——— STATUS (dist, time, action) ———
        status_rect = pygame.Rect(px, py, bar_w, 3 * line_h + 12)
        pygame.draw.rect(self._screen, _meter_bg, status_rect, 0)
        pygame.draw.rect(self._screen, _border, status_rect, 1)
        sy = py + 6
        self._screen.blit(self._font_label.render("DIST", True, _label), (px + 6, sy))
        self._screen.blit(self._font.render(f"{self.x_target - self._x:.1f} m", True, _value), (px + 52, sy))
        sy += line_h
        self._screen.blit(self._font_label.render("TIME", True, _label), (px + 6, sy))
        self._screen.blit(self._font.render(f"{self._step_count * self.dt:.1f} s", True, _value), (px + 52, sy))
        sy += line_h
        self._screen.blit(self._font_label.render("ACTN", True, _label), (px + 6, sy))
        action_names = ["BRAKE", "COAST", "THRTL"]
        act_color = _meter_brake if self._last_action == 0 else (_meter_thrust if self._last_action == 2 else _value)
        self._screen.blit(self._font.render(action_names[self._last_action], True, act_color), (px + 52, sy))
        py += status_rect.h

        pygame.display.flip()
        return None

    def _render_rgb_array(self) -> np.ndarray:
        if not MPL_AVAILABLE:
            return np.zeros((300, 900, 3), dtype=np.uint8)
        if self._fig is None:
            self._fig, self._ax = plt.subplots(1, 1, figsize=(9, 3), dpi=100)
            self._fig.patch.set_facecolor("#1e1e28")

        self._ax.clear()
        self._ax.set_facecolor("#1e1e28")
        self._ax.set_xlim(0, self.track_length)
        self._ax.set_ylim(-1, 1)
        self._ax.axhline(0, color="gray", linewidth=2)
        # Station zone
        self._ax.axvspan(
            self.x_target - self.platform_half_width,
            self.x_target + self.platform_half_width,
            color="green", alpha=0.3
        )
        self._ax.axvline(self.x_target, color="lime", linestyle="--", alpha=0.8)
        # Train
        self._ax.plot(self._x, 0, "s", markersize=14, color="crimson", markeredgecolor="white")
        self._ax.set_xlabel("Position (m)")
        self._fig.canvas.draw()
        buf = np.frombuffer(self._fig.canvas.tostring_rgb(), dtype=np.uint8)
        buf = buf.reshape(self._fig.canvas.get_width_height()[::-1] + (3,))
        return buf.copy()

    def close(self) -> None:
        if self._screen is not None and PYGAME_AVAILABLE:
            pygame.quit()
            self._screen = None
            self._clock = None
        if self._fig is not None and MPL_AVAILABLE:
            plt.close(self._fig)
            self._fig = None
            self._ax = None
