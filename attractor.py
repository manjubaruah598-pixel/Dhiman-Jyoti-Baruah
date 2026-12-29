#!/usr/bin/env python3
"""Real-time 3D strange-attractor particle renderer for the terminal."""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import random
import shutil
import sys
import time
from typing import Callable

if os.name == "nt":
    import msvcrt
else:
    import select
    import termios
    import tty

Vec3 = tuple[float, float, float]
Deriv = Callable[[float, float, float], Vec3]
BRAILLE = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)
RAMP = " .:-=+*#%@"


def lorenz(x: float, y: float, z: float) -> Vec3:
    return 10 * (y - x), x * (28 - z) - y, x * y - (8 / 3) * z


def aizawa(x: float, y: float, z: float) -> Vec3:
    a, b, c, d, e, f = 0.95, 0.7, 0.6, 3.5, 0.25, 0.1
    return (
        (z - b) * x - d * y,
        d * x + (z - b) * y,
        c + a * z - z**3 / 3 - (x * x + y * y) * (1 + e * z) + f * z * x**3,
    )


def thomas(x: float, y: float, z: float) -> Vec3:
    b = 0.19
    return math.sin(y) - b * x, math.sin(z) - b * y, math.sin(x) - b * z


def halvorsen(x: float, y: float, z: float) -> Vec3:
    a = 1.4
    return (
        -a * x - 4 * y - 4 * z - y * y,
        -a * y - 4 * z - 4 * x - z * z,
        -a * z - 4 * x - 4 * y - x * x,
    )


ATTRACTORS: dict[str, tuple[Deriv, Vec3, float, float, int, float]] = {
    "lorenz": (lorenz, (0, 0, 25), 1 / 26, 0.007, 1, 120),
    "aizawa": (aizawa, (0, 0, 0.65), 1 / 1.85, 0.014, 2, 10),
    "thomas": (thomas, (0, 0, 0), 1 / 4.2, 0.11, 1, 20),
    "halvorsen": (halvorsen, (-2, -2, -2), 1 / 12.5, 0.005, 2, 60),
}
PALETTE = (
    (32, 84, 255),
    (0, 224, 255),
    (168, 72, 255),
    (255, 68, 178),
    (255, 214, 92),
)


def rk4(f: Deriv, p: Vec3, dt: float) -> tuple[Vec3, float]:
    x, y, z = p
    a = f(x, y, z)
    b = f(x + dt * a[0] / 2, y + dt * a[1] / 2, z + dt * a[2] / 2)
    c = f(x + dt * b[0] / 2, y + dt * b[1] / 2, z + dt * b[2] / 2)
    d = f(x + dt * c[0], y + dt * c[1], z + dt * c[2])
    q = tuple(
        p[i] + dt * (a[i] + 2 * b[i] + 2 * c[i] + d[i]) / 6
        for i in range(3)
    )
    return q, math.sqrt(sum(v * v for v in a))


class Simulation:
    def __init__(self, name: str, count: int, trail: int, seed: int) -> None:
        self.name = name
        self.f, self.center, self.scale, self.dt, self.substeps, self.bound = ATTRACTORS[name]
        self.count, self.trail = count, trail
        self.rng = random.Random(seed)
        self.head = trail - 1
        self.points: list[list[Vec3]] = []
        self.reset()

    def spawn(self) -> Vec3:
        spread = {"lorenz": 6, "aizawa": .35, "thomas": 2.8, "halvorsen": 2.2}[self.name]
        center = {"lorenz": (.1, 0, 25), "aizawa": (.1, 0, 0),
                  "thomas": (0, 0, 0), "halvorsen": (-1.48, -1.51, 2.04)}[self.name]
        p = tuple(center[i] + self.rng.uniform(-spread, spread) for i in range(3))
        warmup = {"lorenz": 120, "aizawa": 260, "thomas": 160, "halvorsen": 180}[self.name]
        for _ in range(warmup + self.rng.randrange(61)):
            p, _ = rk4(self.f, p, self.dt)
            if not all(math.isfinite(v) for v in p) or sum(v * v for v in p) > self.bound**2:
                p = center
        return p

    def reset(self) -> None:
        self.points = []
        for _ in range(self.count):
            p = self.spawn()
            ring = [p]
            for _ in range(self.trail - 1):
                for _ in range(self.substeps):
                    p, _ = rk4(self.f, p, self.dt)
                ring.append(p)
            self.points.append(ring)
        self.head = self.trail - 1

    def step(self) -> None:
        nxt = (self.head + 1) % self.trail
        for ring in self.points:
            p = ring[self.head]
            for _ in range(self.substeps):
                p, _ = rk4(self.f, p, self.dt)
            if not all(math.isfinite(v) for v in p) or sum(v * v for v in p) > self.bound**2:
                p = self.spawn()
                ring[:] = [p] * self.trail
            else:
                ring[nxt] = p
        self.head = nxt


def color_at(t: float) -> tuple[int, int, int]:
    pos = min(len(PALETTE) - 2, int(t * (len(PALETTE) - 1)))
    frac = t * (len(PALETTE) - 1) - pos
    return tuple(int(PALETTE[pos][i] * (1 - frac) + PALETTE[pos + 1][i] * frac) for i in range(3))


def render(sim: Simulation, cols: int, rows: int, yaw: float, pitch: float,
           zoom: float, mode: str) -> str:
    canvas_rows = max(1, rows - 1)
    braille = mode == "braille"
    width, height = (cols * 2, canvas_rows * 4) if braille else (cols, canvas_rows)
    aspect = 1 if braille else 2
    masks = [0] * (cols * canvas_rows)
    density = [0.0] * len(masks)
    colors = [0] * len(masks)
    depths = [float("inf")] * len(masks)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    cx, cy0, cz = sim.center
    scale = zoom * min(width, height)

    for age in range(sim.trail - 1, -1, -1):
        idx = (sim.head - age) % sim.trail
        fade = 1 - .65 * age / max(1, sim.trail)
        for ring in sim.points:
            wx, wy, wz = ring[idx]
            x, y, z = (wx - cx) * sim.scale, (wy - cy0) * sim.scale, (wz - cz) * sim.scale
            x1, z1 = x * cy + z * sy, -x * sy + z * cy
            y2, z2 = y * cp - z1 * sp, y * sp + z1 * cp
            w = 3.2 + z2
            if w <= .25:
                continue
            sx, sy_px = int(width / 2 + x1 * scale / w * aspect), int(height / 2 - y2 * scale / w)
            if not (0 <= sx < width and 0 <= sy_px < height):
                continue
            cell = (sy_px // 4) * cols + sx // 2 if braille else sy_px * cols + sx
            if braille:
                masks[cell] |= BRAILLE[sy_px % 4][sx % 2]
            else:
                density[cell] += .9 if age == 0 else .55 * fade
            if z2 < depths[cell]:
                depths[cell] = z2
                rgb = color_at(min(1, max(0, fade)))
                brightness = max(.35, min(1, 1 - (z2 + 1.4) * .22))
                colors[cell] = sum((int(channel * brightness) >> 3) << (shift + 3)
                                   for channel, shift in zip(rgb, (16, 8, 0)))

    out = ["\x1b[H"]
    for row in range(canvas_rows):
        last_color = -1
        for col in range(cols):
            cell = row * cols + col
            value = masks[cell] if braille else density[cell]
            if not value:
                out.append(" ")
                continue
            rgb = colors[cell]
            if rgb != last_color:
                last_color = rgb
                out.append(f"\x1b[38;2;{rgb >> 16 & 255};{rgb >> 8 & 255};{rgb & 255}m")
            out.append(chr(0x2800 + value) if braille else RAMP[min(9, max(1, int(value * 3)))])
        if last_color != -1:
            out.append("\x1b[0m")
        out.append("\x1b[K\r\n")
    out.append(f"\x1b[48;2;20;24;34m\x1b[38;2;214;224;242m"
               f" {sim.name.title()} | {sim.count} particles x{sim.trail} | {mode.upper()} "
               " WASD: camera +/-: zoom Space: pause O: orbit M: mode Q: quit".ljust(cols)[:cols]
               + "\x1b[0m")
    return "".join(out)


def poll_keys(fd: int) -> list[str]:
    keys: list[str] = []
    if os.name == "nt":
        while msvcrt.kbhit():
            key = msvcrt.getwch()
            if key in ("\x00", "\xe0") and msvcrt.kbhit():
                keys.append({"H": "UP", "P": "DOWN", "K": "LEFT", "M": "RIGHT"}.get(msvcrt.getwch(), ""))
            else:
                keys.append("CTRL_C" if key == "\x03" else key.lower())
        return [key for key in keys if key]

    while select.select([fd], [], [], 0)[0]:
        data = os.read(fd, 16)
        i = 0
        while i < len(data):
            if data[i:i + 2] == b"\x1b[" and i + 2 < len(data):
                keys.append({ord("A"): "UP", ord("B"): "DOWN", ord("C"): "RIGHT",
                             ord("D"): "LEFT"}.get(data[i + 2], ""))
                i += 3
            elif data[i] == 0x03:
                keys.append("CTRL_C")
                i += 1
            else:
                keys.append(chr(data[i]).lower())
                i += 1
    return [key for key in keys if key]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attractor", choices=ATTRACTORS, default="lorenz")
    parser.add_argument("--mode", choices=("braille", "ascii"), default="braille")
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--particles", type=int, default=240)
    parser.add_argument("--trail", type=int, default=10)
    parser.add_argument("--frames", type=int, default=0, help="Stop after this many frames; 0 runs until quit")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not sys.stdout.isatty() or not sys.stdin.isatty():
        parser.error("run this program in a terminal")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args.fps = min(120, max(1, args.fps))
    sim = Simulation(args.attractor, min(2000, max(16, args.particles)),
                     min(32, max(1, args.trail)), args.seed)
    yaw, pitch, zoom = .55, .22, 1.45
    paused, orbit = False, True
    frame = 0
    old_termios = None
    fd = sys.stdin.fileno()
    try:
        if os.name == "nt":
            handle = ctypes.windll.kernel32.GetStdHandle(-11)
            mode = ctypes.c_uint32()
            if ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                ctypes.windll.kernel32.SetConsoleMode(handle, mode.value | 0x0004)
        else:
            old_termios = termios.tcgetattr(fd)
            tty.setcbreak(fd)
        sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J")
        while args.frames <= 0 or frame < args.frames:
            start = time.perf_counter()
            for key in poll_keys(fd):
                if key in ("q", "ESC", "CTRL_C"):
                    return 0
                if key == " ":
                    paused = not paused
                elif key == "o":
                    orbit = not orbit
                elif key == "m":
                    args.mode = "ascii" if args.mode == "braille" else "braille"
                elif key == "r":
                    sim.reset()
                elif key in ("a", "LEFT"):
                    yaw -= .12
                elif key in ("d", "RIGHT"):
                    yaw += .12
                elif key in ("w", "UP"):
                    pitch = max(-1.45, pitch - .1)
                elif key in ("s", "DOWN"):
                    pitch = min(1.45, pitch + .1)
                elif key in ("+", "="):
                    zoom = min(3.8, zoom * 1.12)
                elif key == "-":
                    zoom = max(.45, zoom / 1.12)
            if orbit:
                yaw += .35 / args.fps
            if not paused:
                sim.step()
            size = shutil.get_terminal_size((80, 24))
            sys.stdout.write(render(sim, size.columns, size.lines, yaw, pitch, zoom, args.mode))
            sys.stdout.flush()
            frame += 1
            time.sleep(max(0, 1 / args.fps - (time.perf_counter() - start)))
    except KeyboardInterrupt:
        return 0
    finally:
        if old_termios is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_termios)
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
