"""record_demo.py - record a demo video of one drive (no window, no screen recording needed).

    python record_demo.py --seed 12 --brain lstm --lighting morning
    python record_demo.py --seed 12 --brain reactive --lighting morning
    python record_demo.py --seed 12 --brain lstm --lighting night --perception yolo
    python record_demo.py --seed 12 --brain lstm --lighting morning --seconds 8     # quick test

A chase camera follows the car (rendered headless, the same way the car's own camera is). On top:
  orange  = where the brain predicts each person will walk (next 3 s; a dot = "stays put")
  green   = the path the planner picked
  labels  = the scripted crossers P1-P5, and what the car is doing and why
With --perception yolo the car sees people through its own camera + YOLO, shown in the corner
with YOLO's boxes. Night = moonlight, the car's headlights and the street lamps (as camera.py).

Writes demo_videos/<brain>_<lighting>_seed<seed>.mp4 (or --out). The video plays at --speed x
real time (default 2). Nothing in the project changes; the folder can be deleted.
"""
import argparse
import math
import os
import re
import shutil
import subprocess
import time

import numpy as np

import config

FONT = None


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class ChaseCamera:
    """Behind and above the car, turning with it smoothly."""

    def __init__(self, W, H, fov=55.0, dist=12.0, pitch_deg=-24.0, smooth=0.8, near=0.1, far=150.0):
        import pybullet as p
        self.p = p
        self.W, self.H, self.fov, self.dist, self.pitch = W, H, fov, dist, math.radians(pitch_deg)
        self.smooth, self.near, self.far = smooth, near, far
        self.yaw = None
        self.proj = p.computeProjectionMatrixFOV(fov=fov, aspect=W / H, nearVal=near, farVal=far)
        self.P = np.array(self.proj, dtype=np.float64).reshape(4, 4).T

    def pose(self, robot, dt):
        h = robot.heading
        if self.yaw is None:
            self.yaw = h
        self.yaw += wrap(h - self.yaw) * min(1.0, dt / self.smooth)
        fx, fy = math.cos(self.yaw), math.sin(self.yaw)
        back = self.dist * math.cos(self.pitch)
        eye = [robot.x - fx * back, robot.y - fy * back, -self.dist * math.sin(self.pitch) + 0.5]
        target = [robot.x + fx * 5.0, robot.y + fy * 5.0, 0.6]
        return eye, target

    def render(self, eye, target, lighting):
        p = self.p
        view = p.computeViewMatrix(eye, target, [0, 0, 1])
        self.V = np.array(view, dtype=np.float64).reshape(4, 4).T
        kw = dict(renderer=p.ER_TINY_RENDERER, lightDirection=list(lighting["dir"]),
                  lightColor=list(lighting["color"]), lightAmbientCoeff=lighting["ambient"],
                  lightDiffuseCoeff=lighting["diffuse"], lightSpecularCoeff=lighting["specular"],
                  shadow=lighting["shadow"])
        _, _, rgb, depth, seg = p.getCameraImage(self.W, self.H, view, self.proj, **kw)
        rgb = np.reshape(np.asarray(rgb, dtype=np.uint8), (self.H, self.W, 4))[:, :, :3].copy()
        depth = np.reshape(np.asarray(depth, dtype=np.float32), (self.H, self.W))
        seg = np.reshape(np.asarray(seg, dtype=np.int64), (self.H, self.W))
        depth_m = self.far * self.near / (self.far - (self.far - self.near) * depth)
        return rgb, depth_m, seg

    def project(self, pts):
        """world points (N, 3) -> pixel (N, 2) and a mask of points in front of the camera"""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        h = np.c_[pts, np.ones(len(pts))]
        clip = (self.P @ self.V @ h.T).T
        ok = clip[:, 3] > 1e-6
        w = np.where(ok, clip[:, 3], 1.0)
        x = (clip[:, 0] / w + 1) / 2 * self.W
        y = (1 - clip[:, 1] / w) / 2 * self.H
        return np.c_[x, y], ok


def night_light(albedo, depth_m, seg, cam, eye, target, robot, lamps, moon, boost):
    """camera.night_scene, but the headlights sit on the car (the chase camera is behind it)."""
    from camera import pixel_points
    s = config.NIGHT
    P = pixel_points(depth_m, eye, target, cam.fov, cam.W / cam.H)
    light = np.full(depth_m.shape, float(moon))
    hx, hy = math.cos(robot.heading), math.sin(robot.heading)
    front = getattr(robot, "front", 1.9)
    origin = np.array([robot.x + hx * front, robot.y + hy * front, 0.7])
    beam = np.array([hx, hy, -0.08])
    beam /= np.linalg.norm(beam)
    D = P - origin
    dist = np.maximum(np.linalg.norm(D, axis=2), 1.0)
    ang = np.degrees(np.arccos(np.clip((D @ beam) / dist, -1.0, 1.0)))
    light += s["headlight"] * np.exp(-(ang / s["headlight_deg"]) ** 2) / dist ** 2
    if lamps is not None and len(lamps):
        near = np.hypot(lamps[:, 0] - robot.x, lamps[:, 1] - robot.y) < 60.0
        for lx, ly, lz in lamps[near]:
            d2 = (P[..., 0] - lx) ** 2 + (P[..., 1] - ly) ** 2 + (P[..., 2] - lz) ** 2
            light += s["lamp"] / np.maximum(d2, 0.05)
    light = np.clip(light * boost, 0.0, 1.3)
    out = albedo.astype(np.float32) * light[..., None] * np.asarray(s["tint"], np.float32)[None, None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    out[seg < 0] = albedo[seg < 0]
    return out


def text(img, s, xy, scale=0.6, color=(255, 255, 255), thick=1, bg=None):
    import cv2
    (w, h), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(xy[0]), int(xy[1])
    if bg is not None:
        cv2.rectangle(img, (x - 4, y - h - 4), (x + w + 4, y + base + 2), bg, -1)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_overlay(img, cam, sim, driver, info, args, contacts, pip):
    import cv2
    H, W = img.shape[:2]
    over = img.copy()
    # the planner's chosen path (green)
    if driver is not None and getattr(driver.planner, "chosen_xy", None) is not None and len(driver.planner.chosen_xy) > 1:
        pts = np.c_[driver.planner.chosen_xy, np.full(len(driver.planner.chosen_xy), 0.08)]
        px, ok = cam.project(pts)
        px = px[ok].astype(np.int32)
        if len(px) > 1:
            cv2.polylines(over, [px], False, (60, 200, 60), 6, cv2.LINE_AA)
    # predicted paths (orange)
    if driver is not None:
        r = sim.robot
        preds = sorted(driver.predictions, key=lambda pr: math.hypot(pr.xy[0][0] - r.x, pr.xy[0][1] - r.y))[:10]
        for pr in preds:
            xy = np.asarray(pr.xy, dtype=float)
            if math.hypot(xy[0][0] - r.x, xy[0][1] - r.y) > 35:
                continue
            pts = np.c_[xy, np.full(len(xy), 0.15)]
            px, ok = cam.project(pts)
            if not ok.all():
                continue
            px = px.astype(np.int32)
            if np.ptp(xy, axis=0).max() < 0.05:
                cv2.circle(over, tuple(px[0]), 7, (0, 140, 255), -1, cv2.LINE_AA)
            else:
                cv2.polylines(over, [px], False, (0, 140, 255), 4, cv2.LINE_AA)
                for q in px[1:]:
                    cv2.circle(over, tuple(q), 4, (0, 140, 255), -1, cv2.LINE_AA)
    # roadside sensors (connected crossings): their range on the ground, and the people they see
    infra = getattr(getattr(driver, "perception", None), "_infra_pts", None) if config.INFRA_SENSORS else None
    if infra:
        r = sim.robot
        ang = np.linspace(0, 2 * math.pi, 49)
        shown = []                                           # one marker per crossing, only the near ones
        for cx, cy in infra:
            if math.hypot(cx - r.x, cy - r.y) > 28 or any(math.hypot(cx - a, cy - b) < 8 for a, b in shown):
                continue
            shown.append((cx, cy))
            ring = np.c_[cx + config.INFRA_RANGE * np.cos(ang), cy + config.INFRA_RANGE * np.sin(ang), np.full(len(ang), 0.05)]
            px, ok = cam.project(ring)
            run = []
            for q, k in zip(px, ok):
                if k:
                    run.append(q)
                else:
                    if len(run) > 1:
                        cv2.polylines(over, [np.asarray(run, np.int32)], False, (255, 170, 40), 1, cv2.LINE_AA)
                    run = []
            if len(run) > 1:
                cv2.polylines(over, [np.asarray(run, np.int32)], False, (255, 170, 40), 1, cv2.LINE_AA)
            px, ok = cam.project([[cx, cy, 0.05], [cx, cy, 2.6]])
            if ok.all():
                cv2.line(over, tuple(px[0].astype(int)), tuple(px[1].astype(int)), (255, 170, 40), 2, cv2.LINE_AA)
                cv2.circle(over, tuple(px[1].astype(int)), 6, (255, 170, 40), -1, cv2.LINE_AA)
        r2 = config.INFRA_RANGE ** 2
        for ped in sim.peds:
            if math.hypot(ped.x - r.x, ped.y - r.y) > 35:
                continue
            if any((ped.x - cx) ** 2 + (ped.y - cy) ** 2 < r2 for cx, cy in infra):
                px, ok = cam.project([[ped.x, ped.y, 0.05]])
                if ok[0]:
                    cv2.ellipse(over, tuple(px[0].astype(int)), (16, 7), 0, 0, 360, (255, 170, 40), 2, cv2.LINE_AA)
    # 360-degree lidar: a beam to every person it sees (not through buildings or cars)
    lid = getattr(getattr(driver, "perception", None), "last_lidar", None) if config.LIDAR_360 else None
    if lid:
        r = sim.robot
        for x, y, _ in lid:
            px, ok = cam.project([[r.x, r.y, 1.7], [x, y, 1.0]])
            if ok.all():
                a0, a1 = tuple(px[0].astype(int)), tuple(px[1].astype(int))
                cv2.line(over, a0, a1, (255, 255, 0), 1, cv2.LINE_AA)
                cv2.circle(over, a1, 6, (255, 255, 0), 2, cv2.LINE_AA)
    cv2.addWeighted(over, 0.85, img, 0.15, 0, img)
    # scripted crosser labels
    for ped in sim.peds:
        plan = getattr(ped, "plan", None)
        name = plan.get("name") if isinstance(plan, dict) else None
        if not name or math.hypot(ped.x - sim.robot.x, ped.y - sim.robot.y) > 30:
            continue
        px, ok = cam.project([[ped.x, ped.y, 2.1]])
        if ok[0] and 0 <= px[0, 0] < W and 0 <= px[0, 1] < H:
            text(img, name, (px[0, 0] - 10, px[0, 1]), 0.6, (255, 255, 255), 2, bg=(40, 40, 40))
    # header
    brain = {"lstm": "LSTM brain", "predictive": "constant-velocity brain", "reactive": "reactive brain"}.get(args.brain, args.brain)
    seen = "camera + YOLO" if args.perception == "yolo" else "simulator positions"
    text(img, f"SEE YOU COMING  |  {brain}  |  {args.lighting}  |  sees: {seen}{'  |  ' + args.tag if getattr(args, 'tag', '') else ''}  |  seed {args.seed}",
         (14, 30), 0.65, (255, 255, 255), 2, bg=(20, 20, 20))
    speed = math.hypot(sim.robot.vx, sim.robot.vy)
    status = getattr(sim, "drive_status", "") or ""
    status = status.split(": ", 1)[-1]
    text(img, f"t {sim.t:5.1f} s   speed {speed:3.1f} m/s   closest gap {sim.min_gap:4.2f} m   contacts {contacts}",
         (14, 62), 0.6, (255, 255, 255), 1, bg=(20, 20, 20))
    if status:
        text(img, status[:90], (14, 92), 0.6, (0, 220, 255), 1, bg=(20, 20, 20))
    # legend
    y0 = H - 18
    legend = "orange = predicted path (3 s), dot = stays put     green = planned path     x%g speed" % args.speed
    if lid:
        legend = "orange = predicted path     green = planned path     cyan = lidar beam to each person it sees     x%g" % args.speed
    if infra:
        legend = "orange = predicted path     green = planned path     blue = roadside sensor range / people it sees     x%g" % args.speed
    text(img, legend, (14, y0), 0.5, (255, 255, 255), 1, bg=(20, 20, 20))
    # the car's own camera + YOLO boxes
    if pip is not None:
        rgb, boxes = pip
        small = rgb.copy()
        for x1, y1, x2, y2, c in boxes:
            cv2.rectangle(small, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            text(small, f"{c:.2f}", (x1, max(12, y1 - 4)), 0.45, (0, 255, 0), 1)
        pw = W // 3
        ph = int(pw * small.shape[0] / small.shape[1])
        small = cv2.resize(small, (pw, ph))
        x0, y0 = W - pw - 12, H - ph - 40
        img[y0:y0 + ph, x0:x0 + pw] = small[:, :, ::-1]
        cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + pw, y0 + ph), (255, 255, 255), 2)
        text(img, "car's camera + YOLO", (x0, y0 - 8), 0.5, (255, 255, 255), 1, bg=(20, 20, 20))
    if sim.done:
        res = str(info.get("result", "")).upper()
        col = (60, 200, 60) if info.get("result") == "goal" and contacts == 0 else (40, 40, 230)
        text(img, f"RESULT: {res}   contacts {contacts}", (W // 2 - 170, H // 2), 1.1, (255, 255, 255), 2, bg=col)


def open_writer(path, fps, W, H):
    import cv2
    for code in ("avc1", "mp4v"):
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*code), fps, (W, H))
        if w.isOpened():
            return w, code
    raise RuntimeError("could not open a video writer (OpenCV)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--brain", default="lstm", choices=["lstm", "predictive", "reactive"])
    ap.add_argument("--lighting", default="morning", choices=list(config.LIGHTING_PRESETS))
    ap.add_argument("--perception", default="sim", choices=["sim", "yolo"])
    ap.add_argument("--seconds", type=float, default=None, help="stop after this many simulated seconds (quick test)")
    ap.add_argument("--speed", type=float, default=2.0, help="video speed vs real time (2 = twice as fast)")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--drive-through", action="store_true", help="keep driving after a contact")
    ap.add_argument("--night-boost", type=float, default=1.6, help="night: brighten the chase view for a projector")
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                    help="change config.py settings for this drive, e.g. CAR_MAX_SPEED=4.0 INFRA_SENSORS=True")
    ap.add_argument("--tag", default="", help="short scenario name: shown in the video and added to the file name")
    a = ap.parse_args()
    import ast
    settings = {}
    for item in a.set:
        k, v = item.split("=", 1)
        if not hasattr(config, k):
            raise SystemExit(f"--set: config.py has no setting {k}")
        try:
            settings[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            settings[k] = v

    W, H = (int(v) for v in a.size.lower().split("x"))
    config.LIGHTING = a.lighting
    config.PERCEPTION_SOURCE = a.perception
    if a.drive_through:
        config.STOP_ON_COLLISION = False
    from make_run_dataset import apply_variation, seed_variation
    config.use_street_settings()
    apply_variation(seed_variation(a.seed), "town")          # the exact scene of this seed (like run_sim.py --dataset-scene)
    for k, v in settings.items():                            # --set wins over the seed's variation
        setattr(config, k, v)

    from simulation import Simulation
    from planner import Driver
    from camera import lamp_heads, paint_sky
    sim = Simulation(gui=False, layout="town", scenario="crossing", lighting=a.lighting)
    state = sim.reset(seed=a.seed)
    driver = Driver(sim, a.brain)
    driver.reset()

    pip_store = {}
    if a.perception == "yolo":                               # keep the car camera's last picture for the corner view
        camobj = driver.perception.camera
        orig = camobj.capture

        def capture(*args, **kw):
            out = orig(*args, **kw)
            pip_store["rgb"] = out[0]
            return out
        camobj.capture = capture

    lighting = config.LIGHTING_PRESETS[a.lighting]
    night = bool(lighting.get("night"))
    lamps = lamp_heads(sim.world.roadmap) if night else None
    moon = float(np.mean(config.NIGHT["moon"]))
    cam = ChaseCamera(W, H)
    out = a.out or os.path.join("demo_videos", f"{a.brain}_{a.lighting}{'_yolo' if a.perception == 'yolo' else ''}{'_' + re.sub(r'[^A-Za-z0-9]+', '_', a.tag).strip('_').lower() if a.tag else ''}_seed{a.seed}.mp4")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = out[:-4] + "_raw.mp4"
    fps = a.speed / config.CONTROL_DT                          # one frame per 0.1 s step
    writer, code = open_writer(tmp, fps, W, H)
    print(f"recording {out}  ({W}x{H}, {fps:g} fps = x{a.speed:g}, codec {code}) ...")

    contacts, last_coll, info, frames, t0 = 0, 0, {}, 0, time.time()
    while True:
        vx, vy = driver.act(state)
        state, info = sim.step(vx, vy)
        coll = info.get("collisions", 0)
        coll = coll if isinstance(coll, (int, float)) else len(coll)
        contacts = int(coll)
        sim.sync_visuals()
        eye, target = cam.pose(sim.robot, config.CONTROL_DT)
        rgb, depth_m, seg = cam.render(eye, target, lighting)
        if night:
            rgb = night_light(rgb, depth_m, seg, cam, eye, target, sim.robot, lamps, moon, a.night_boost)
        paint_sky(rgb, seg, lighting["sky"])
        img = np.ascontiguousarray(rgb[:, :, ::-1])            # RGB -> BGR for OpenCV
        pip = None
        if a.perception == "yolo" and "rgb" in pip_store:
            pip = (pip_store["rgb"], list(getattr(driver.perception, "last_boxes", [])))
        draw_overlay(img, cam, sim, driver, info, a, contacts, pip)
        writer.write(img)
        frames += 1
        if frames % 100 == 0:
            print(f"  t = {sim.t:5.1f} s simulated, {frames} frames, {time.time() - t0:5.0f} s so far")
        done = info.get("done") or sim.done or (a.seconds is not None and sim.t >= a.seconds)
        if done:
            for _ in range(int(fps * 2)):                     # hold the last frame for 2 s
                writer.write(img)
            break
    writer.release()

    ff = shutil.which("ffmpeg")
    if ff:                                                    # H.264 plays everywhere (QuickTime, PowerPoint, browsers)
        r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out])
        if r.returncode == 0:
            os.remove(tmp)
        else:
            os.replace(tmp, out)
    else:
        os.replace(tmp, out)
    print(f"done: {out}  |  result {info.get('result')}  contacts {contacts}  |  {sim.t:.1f} s simulated, "
          f"{frames} frames in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
