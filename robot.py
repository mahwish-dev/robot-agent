# Robot functions backed by the IR-SIM 2D simulator.
import math
import os
from concurrent.futures import ThreadPoolExecutor
import irsim
import matplotlib.pyplot as plt
import numpy as np

SECONDS_TO_CM = 100     # speed 1.0 = 1.0 m/s
RADIUS = 0.2           # metres, same as world.yaml
SHOW = os.environ.get("HEADLESS") != "1"

env = irsim.make(os.path.join(os.path.dirname(os.path.abspath(__file__)), "world.yaml"), display=SHOW)

def position():
    x, y, heading = env.robot.state[:3].ravel()
    return f"x = {x:.2f} m, y = {y:.2f} m, heading = {math.degrees(heading):.0f} deg"

_label = None
_pool = ThreadPoolExecutor(max_workers=1)

def _show_label():
    """Write the exact position next to the robot, inside the room."""
    global _label
    x, y, _ = env.robot.state[:3].ravel()
    if _label is None:
        _label = plt.gca().text(x, y, "", ha="center", fontsize=9,
                                bbox=dict(fc="white", alpha=0.8), zorder=10)
    _label.set_position((x, y + 0.35))
    _label.set_text(f"({x:.2f}, {y:.2f})")

def wait_for(job, *args, **kwargs):
    """Run a slow job in the background while the window stays responsive."""
    future = _pool.submit(job, *args, **kwargs)
    while not future.done():
        if SHOW:
            plt.pause(0.1)
        else:
            future.result()
    return future.result()

def _step(v, w):
    env.step(np.array([[v], [w]], dtype=float))
    if SHOW:
        env.set_title(position())
        _show_label()
        env.render(0.05)

def _front_cm():
    """Gap between the robot's edge and the nearest object in its path."""
    scan = env.get_lidar_scan()
    nearest = scan["range_max"]
    for i, r in enumerate(scan["ranges"]):
        a = scan["angle_min"] + i * scan["angle_increment"]
        if math.cos(a) > 0 and abs(r * math.sin(a)) <= RADIUS + 0.05:
            nearest = min(nearest, r * math.cos(a))
    return round((nearest - RADIUS) * 100, 1)

def move_forward(speed, duration):
    remaining = speed * duration * SECONDS_TO_CM / 100
    print(f"   [ROBOT] moving forward at speed {speed} for {duration} seconds")
    while remaining > 1e-6:
        v = min(speed * 0.5, remaining / env.step_time)
        _step(v, 0)
        remaining -= v * env.step_time
    return "moved forward"

def rotate(angle):
    remaining = math.radians(abs(angle))
    sign = 1 if angle > 0 else -1
    print(f"   [ROBOT] rotating {angle} degrees")
    while remaining > 1e-6:
        w = min(1.5, remaining / env.step_time)
        _step(0, sign * w)
        remaining -= w * env.step_time
    return f"rotated {angle} degrees"

def stop():
    _step(0, 0)
    print("   [ROBOT] stopped")
    return "stopped"

def get_distance():
    d = _front_cm()
    print(f"   [ROBOT] distance sensor reads {d} cm")
    return d

def capture_image():
    return f"Simulated camera: nearest object straight ahead is about {round(_front_cm())} cm away."

_step(0, 0)   # draw the figure with the starting position