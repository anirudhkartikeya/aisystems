"""yolo_perception.py - the car sees people through its own camera and YOLO (config.PERCEPTION_SOURCE = "yolo").

perception.py (the default, "sim") takes people's positions from the simulator, limited to what a front
camera could see. This file replaces that with the real chain a car would run, every control step:

  1. CAMERA   render the picture the car's front camera sees (camera.py - the same camera, height and
              angle as the YOLO training pictures)
  2. YOLO     find the people in it (the selected detector, ONNX - yolo_onnx.py; or the .pt)
  3. GROUND   turn every box into a position on the ground. One camera cannot measure distance, so:
              the bottom of the box is where the feet touch the ground; the ray from the camera through
              that pixel meets the ground (CURB_HEIGHT where the town map has sidewalk - the ray reaches
              that height first - else the road, z = 0) -> the person's position (+ their radius: the
              box shows their front).
              Check: the box's top must then be a believable head height (0.9 - 2.2 m). If not, the feet
              are hidden (behind a parked car, say) and the head is used instead (assumed HEAD_HEIGHT).
  4. TRACKER  YOLO's boxes have no names. Each detection is matched to the person-track whose Kalman
              prediction is nearest (within a gate that grows with time unseen and distance), greedily,
              nearest pairs first. Unmatched detections start new tracks, shown to the brains after
              CAMERA_CONFIRM_HITS sightings (one false box does not make the car brake); a track not
              seen for TRACK_FORGET seconds is dropped - unless the person is where the camera cannot
              look (beside the car, out of the picture): then it "coasts" up to CAMERA_COAST seconds,
              because a person who walks out of the picture has not vanished.
  Close-range sensors (parking sensors, PERCEPTION_NEAR) still report anyone right next to the car -
  the camera cannot see someone at the bumper (the picture's lower edge meets the road ~2.2 m ahead).
  Other cars are sensed as before (mirrors / radar). The brains and the planner do not change.

EVALUATION ONLY (never seen by the car): every frame is compared with the simulator's truth, judged in
  the picture (a YOLO box overlapping a person's true visible box, IoU >= 0.5, has found them) -
  people the camera could see (>= CAMERA_MIN_PIXELS visible pixels) that YOLO missed, boxes on no
  person (false boxes), the ground-position error of every found person (by distance), time per frame.
  self.truth maps each track to the real person it follows, so the metrics that need a person
  (reaction distance, ADE / FDE) still work. stats_row() = the run's numbers (cam_* columns).

CAMERA_DETECTOR = "yolo" (render + YOLO) or "geometry" (perfect boxes computed from the 3-D people,
no rendering, no occlusion - a test tool for the ground and tracker steps).
"""
import math
import time

import numpy as np

import config
from perception import Perception, Track

HEAD_HEIGHT = 1.65          # m: assumed head height when the feet are hidden
MATCH_TRUTH = 2.0           # m: evaluation - a detection within this of a real person is "that person"
KERB_MARGIN = 0.35          # m: feet this close to a sidewalk are taken to be on it


# ======================================================================= camera geometry
def iou(a, b):
    """overlap of two boxes (x1, y1, x2, y2): intersection / union"""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def camera_frame(eye, target):
    """unit vectors (forward, right, up) of a camera at `eye` looking at `target`"""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return fwd, right, up


def pixel_ray(px, py, eye, target, fov_deg, width, height):
    """world direction (3,) of the ray through picture point (px, py) - continuous pixel units,
    (0, 0) = top-left corner; the same camera model as camera.pixel_points"""
    fwd, right, up = camera_frame(eye, target)
    t = math.tan(math.radians(fov_deg) / 2)
    u = (px / width * 2 - 1) * t * (width / height)
    v = (1 - py / height * 2) * t
    return fwd + u * right + v * up


def world_to_pixel(points, eye, target, fov_deg, width, height):
    """(N, 3) world points -> (N, 2) picture points and (N,) depth along the view axis"""
    fwd, right, up = camera_frame(eye, target)
    d = np.asarray(points, float) - np.asarray(eye, float)
    z = d @ fwd
    t = math.tan(math.radians(fov_deg) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (d @ right) / (z * t * (width / height))
        v = (d @ up) / (z * t)
    return np.stack([(u + 1) / 2 * width, (1 - v) / 2 * height], axis=1), z


def ray_to_height(eye, ray, z):
    """where the ray from eye meets the horizontal plane at height z -> (x, y), or None"""
    if abs(ray[2]) < 1e-9:
        return None
    s = (z - eye[2]) / ray[2]
    if s <= 0:
        return None
    return eye[0] + s * ray[0], eye[1] + s * ray[1]


class GroundModel:
    """road (z = 0) or sidewalk (z = CURB_HEIGHT) under a point, from the town map"""

    def __init__(self, roadmap):
        self.edges = []
        for e in (roadmap.edges if roadmap is not None else []):
            self.edges.append((np.asarray(e.center.pts, float), float(e.half)))

    def height(self, x, y, margin=0.0):
        """margin > 0: a point within `margin` of a sidewalk counts as sidewalk (a person standing at the
        kerb edge has the front of their body over the road strip)"""
        if not self.edges:
            return 0.0
        from lstm_features import _project
        pt = np.array([[x, y]], float)
        for poly, half in self.edges:
            if _project(pt, poly)[1][0] <= half - margin:
                return 0.0
        return config.CURB_HEIGHT


def box_to_ground(box, eye, target, fov, width, height, ground, radius=None, feet_lift=None):
    """one person box (x1, y1, x2, y2 in pixels) -> (x, y, method) or None.
    method: "feet" (the usual) or "head" (feet hidden: head at HEAD_HEIGHT)."""
    radius = config.CAMERA_FEET_FORWARD if radius is None else radius
    lift = config.CAMERA_FEET_LIFT if feet_lift is None else feet_lift
    x1, y1, x2, y2 = box
    if y2 >= height - 1.5:                      # cut by the picture's lower edge: the feet are not in it
        return None
    # a box cut by the picture's left / right edge: its middle is not the person's middle -
    # use the edge that is inside the picture and a person's usual width (0.35 x their height)
    est_w = 0.35 * (y2 - y1)
    if x1 <= 1.0 and x2 - x1 < est_w:
        xc = x2 - est_w / 2
    elif x2 >= width - 1.0 and x2 - x1 < est_w:
        xc = x1 + est_w / 2
    else:
        xc = (x1 + x2) / 2
    eye = np.asarray(eye, float)
    feet_ray = pixel_ray(xc, y2, eye, target, fov, width, height)
    # the ray goes down: it reaches sidewalk height (nearer) before road height. If the map says
    # there IS sidewalk where it reaches sidewalk height, the feet stand there; otherwise on the road.
    z_ground = config.CURB_HEIGHT
    p = ray_to_height(eye, feet_ray, z_ground + lift)
    if p is None or ground.height(p[0], p[1], margin=KERB_MARGIN) <= 0.0:
        z_ground = 0.0
        p = ray_to_height(eye, feet_ray, z_ground + lift)
    method = "feet"
    if p is not None:
        # does the box's top make a believable head at that distance?
        dist = math.hypot(p[0] - eye[0], p[1] - eye[1])
        top_ray = pixel_ray(xc, y1, eye, target, fov, width, height)
        horiz = math.hypot(top_ray[0], top_ray[1])
        z_top = eye[2] + dist * top_ray[2] / horiz
        tall = z_top - z_ground
        if not (config.CAMERA_PERSON_MIN_H <= tall <= config.CAMERA_PERSON_MAX_H) and y1 > 1.5:
            p = None                            # the feet are hidden (or the box is wrong)
    if p is None:                               # feet hidden: use the head (only if it looks up at it)
        top_ray = pixel_ray(xc, y1, eye, target, fov, width, height)
        z_head = HEAD_HEIGHT
        q = ray_to_height(eye, top_ray, z_head)
        if q is None or top_ray[2] / math.hypot(top_ray[0], top_ray[1]) < 0.01:
            return None
        p, method = q, "head"
    # the box shows the person's front: their centre is one radius further along the ray
    hx, hy = p[0] - eye[0], p[1] - eye[1]
    n = math.hypot(hx, hy)
    if n < 1e-6:
        return None
    return p[0] + hx / n * radius, p[1] + hy / n * radius, method


def box_to_depth(box, depth, eye, target, fov, width, height, forward=None):
    """depth-camera option: the person's distance from the depth image at their pixels -> (x, y, "depth").
    The person is the nearest thing in the middle of their box (30th percentile of its middle part);
    the depth image measures along the view axis, so the point is eye + depth x ray."""
    forward = config.CAMERA_DEPTH_FORWARD if forward is None else forward
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    w, h = x2 - x1, y2 - y1
    if w < 2 or h < 4:
        return None
    patch = depth[max(0, y1 + int(0.2 * h)):min(height, y1 + int(0.8 * h) + 1),
                  max(0, x1 + w // 4):min(width, x2 - w // 4 + 1)]
    if patch.size == 0:
        return None
    d = float(np.percentile(patch, 30))
    ray = pixel_ray((x1 + x2) / 2, (y1 + y2) / 2, eye, target, fov, width, height)
    px, py = eye[0] + d * ray[0], eye[1] + d * ray[1]
    hx, hy = px - eye[0], py - eye[1]
    n = math.hypot(hx, hy)
    if n < 1e-6:
        return None
    return px + hx / n * forward, py + hy / n * forward, "depth"


def geometry_boxes(peds, eye, target, fov, width, height, ground=None, min_px=None):
    """perfect boxes for the people in view, from their 3-D size (no rendering, no occlusion):
    a test tool. Each person = a 1.7 m tall cylinder of their radius, standing on the map's ground."""
    min_px = config.CAMERA_MIN_BOX if min_px is None else min_px
    out = []
    ang = np.linspace(0, 2 * math.pi, 12, endpoint=False)
    for ped in peds:
        h = getattr(getattr(ped, "figure", None), "height", None)
        h = h if isinstance(h, (int, float)) and h > 0.5 else 1.7
        z0 = ground.height(ped.x, ped.y) if ground is not None else 0.0
        ring = np.stack([ped.x + ped.radius * np.cos(ang), ped.y + ped.radius * np.sin(ang)], axis=1)
        pts = np.vstack([np.column_stack([ring, np.full(12, z0)]), np.column_stack([ring, np.full(12, z0 + h)])])
        px, depth = world_to_pixel(pts, eye, target, fov, width, height)
        if np.any(depth <= 0.2):
            continue
        x1, y1 = px.min(axis=0)
        x2, y2 = px.max(axis=0)
        if x2 < 0 or x1 > width or y2 < 0 or y1 > height:
            continue
        x1, x2 = max(0.0, x1), min(float(width), x2)
        y1, y2 = max(0.0, y1), min(float(height), y2)
        if x2 - x1 < min_px or y2 - y1 < min_px:
            continue
        out.append((x1, y1, x2, y2, 1.0, ped.ped_id))
    return out


# ======================================================================= the perception
class YoloPerception(Perception):
    """Perception with the car's own camera + YOLO + a tracker (see the module text)."""

    def __init__(self, sim, rng=None):
        super().__init__(sim, rng)
        self.detector_kind = config.CAMERA_DETECTOR
        self.camera = None
        self.model = None
        self.ground = None
        self.truth = {}             # track id -> the real person it follows (EVALUATION ONLY)
        self.all_tracks = {}
        self.frames = []            # per-frame evaluation records
        self.samples = []           # (distance m, position error m, method) per matched detection
        self.seen = []              # (distance m, detected 0/1) per person the camera could see
        self._next_id = 100000
        self._k = 0
        self.last_boxes = []        # for drawing / debugging

    def reset(self):
        super().reset()
        sim = self.sim
        self.ground = GroundModel(sim.world.roadmap)
        if self.detector_kind == "yolo":
            if self.camera is None:
                from camera import RobotCamera
                self.camera = RobotCamera(gui=bool(getattr(sim, "gui", False)))
            if self.model is None:
                from detect import load_model
                self.model = load_model(config.CAMERA_YOLO_MODEL)
                if getattr(self.model, "onnx", False) and config.CAMERA_YOLO_THREADS:
                    from yolo_onnx import OnnxYolo
                    self.model = OnnxYolo(config.CAMERA_YOLO_MODEL, threads=config.CAMERA_YOLO_THREADS)
        self.truth, self.all_tracks = {}, {}
        self.frames, self.samples, self.seen = [], [], []
        self._next_id, self._k = 100000, 0
        self._lamps = None
        self._infra_pts = None
        self._occ = None
        self._lidar_rng = None
        self.blind_spot_confirms = 0

    # ---------- the camera pose (the same as camera.RobotCamera.capture, no jitter) ----------
    def _eye_target(self):
        r = self.sim.robot
        fx, fy = math.cos(r.heading), math.sin(r.heading)
        front = getattr(r, "front", None) or getattr(r, "length", 4.0) / 2
        h = config.CAMERA_MOUNT_HEIGHT
        eye = [r.x + fx * (front + 0.05), r.y + fy * (front + 0.05), h]
        return eye, [eye[0] + fx * 10, eye[1] + fy * 10, h]

    def _detect(self):
        """one camera frame -> list of (x, y, conf, box, method); evaluation records on the side"""
        sim = self.sim
        W, H, fov = config.CAMERA_WIDTH, config.CAMERA_HEIGHT_PX, config.CAMERA_FOV
        eye, target = self._eye_target()
        t0 = time.perf_counter()
        visible = None
        if self.detector_kind == "geometry":
            raw = [(x1, y1, x2, y2, c) for x1, y1, x2, y2, c, _ in geometry_boxes(sim.peds, eye, target, fov, W, H, self.ground)]
            ms_render = 0.0
            t1 = time.perf_counter()
        else:
            lighting = config.LIGHTING_PRESETS[config.LIGHTING]
            if lighting.get("night") and self._lamps is None:
                from camera import lamp_heads
                self._lamps = lamp_heads(sim.world.roadmap)
            if not sim.gui:
                sim.sync_visuals()                    # headless: move the 3-D people to where they are NOW
            rgb, depth, seg, info = self.camera.capture(sim.robot, lamps=self._lamps)
            t1 = time.perf_counter()
            ms_render = 1000 * (t1 - t0)
            from detect import detect
            boxes, conf = detect(self.model, rgb, conf=config.CAMERA_YOLO_CONF, imgsz=config.CAMERA_YOLO_IMGSZ,
                                 slice=config.DETECT_SLICE)
            raw = [(b[0] * W, b[1] * H, b[2] * W, b[3] * H, float(c)) for b, c in zip(boxes, conf)]
            from camera import person_boxes
            visible = {pid: (x1, y1, x2, y2) for _, x1, y1, x2, y2, pid in person_boxes(seg, sim.peds)}   # EVALUATION
        ms_detect = 1000 * (time.perf_counter() - t1)
        use_depth = config.CAMERA_RANGE == "depth" and self.detector_kind != "geometry"
        dets = []
        for x1, y1, x2, y2, c in raw:
            if use_depth:
                g = box_to_depth((x1, y1, x2, y2), depth, eye, target, fov, W, H)
            else:
                g = box_to_ground((x1, y1, x2, y2), eye, target, fov, W, H, self.ground)
            if g is None:
                continue
            x, y, method = g
            if math.hypot(x - eye[0], y - eye[1]) > config.PERCEPTION_RANGE + 5:
                continue
            dets.append((x, y, c, (x1, y1, x2, y2), method))
        self.last_boxes = raw
        dets = self._bearing_assist(dets, eye)
        self._evaluate(dets, raw, eye, visible, ms_render, ms_detect)
        return dets

    def _bearing_assist(self, dets, eye):
        """feet hidden ("head" estimate, unreliable): if a track already follows someone in that direction,
        keep the track's distance and take only the direction from the box (method "bearing")"""
        if not any(d[4] == "head" for d in dets):
            return dets
        t = self.sim.t
        out = []
        for x, y, c, box, method in dets:
            if method == "head":
                b = math.atan2(y - eye[1], x - eye[0])
                r_head = math.hypot(x - eye[0], y - eye[1])
                best = None
                for tr in self.all_tracks.values():
                    px, py = self._predicted(tr, t)
                    rt = math.hypot(px - eye[0], py - eye[1])
                    db = abs((math.atan2(py - eye[1], px - eye[0]) - b + math.pi) % (2 * math.pi) - math.pi)
                    if db < math.radians(config.CAMERA_BEARING_GATE) and 0.4 * r_head < rt < 2.5 * r_head:
                        if best is None or db < best[0]:
                            best = (db, rt)
                if best is not None:
                    x, y, method = eye[0] + best[1] * math.cos(b), eye[1] + best[1] * math.sin(b), "bearing"
            out.append((x, y, c, box, method))
        return out

    # ---------- evaluation only: compare with the simulator's truth ----------
    def _evaluate(self, dets, raw, eye, visible, ms_render, ms_detect):
        """judged in the PICTURE, the standard way: a YOLO box that overlaps a person's true visible box
        (IoU >= 0.5) has found that person; its ground position is then compared with where they really
        are. A box overlapping no person (IoU < 0.3 with every true box) is a false box. visible = the
        true boxes of everyone the camera could see (>= CAMERA_MIN_PIXELS visible pixels)."""
        peds = self.sim.peds
        if visible is None:                       # geometry detector: its own boxes are the truth
            W, H, fov = config.CAMERA_WIDTH, config.CAMERA_HEIGHT_PX, config.CAMERA_FOV
            e, tg = self._eye_target()
            visible = {pid: (x1, y1, x2, y2) for x1, y1, x2, y2, _, pid in geometry_boxes(peds, e, tg, fov, W, H, self.ground)}
        by_id = {p.ped_id: p for p in peds}
        pairs = sorted(((iou(b[:4], gb), i, pid) for i, b in enumerate(raw) for pid, gb in visible.items()),
                       reverse=True)
        found, used = {}, set()
        for v, i, pid in pairs:
            if v < 0.5:
                break
            if i in used or pid in found:
                continue
            found[pid] = i
            used.add(i)
        false = sum(1 for b in raw if all(iou(b[:4], gb) < 0.3 for gb in visible.values()))
        for x, y, c, box, method in dets:           # where each found person was placed
            pid = next((q for q, i in found.items() if raw[i][:4] == box), None)
            if pid is None or pid not in by_id:
                continue
            ped = by_id[pid]
            dist = math.hypot(ped.x - eye[0], ped.y - eye[1])
            self.samples.append((dist, math.hypot(ped.x - x, ped.y - y), method, ped.x - x, ped.y - y))
        for pid in visible:
            ped = by_id.get(pid)
            if ped is None:
                continue
            dist = math.hypot(ped.x - eye[0], ped.y - eye[1])
            if dist <= config.PERCEPTION_RANGE:
                self.seen.append((dist, int(pid in found)))
        self.frames.append({"t": self.sim.t, "boxes": len(raw), "dets": len(dets), "false": false,
                            "ms_render": ms_render, "ms_detect": ms_detect})

    # ---------- one step ----------
    def update(self):
        sim = self.sim
        t = sim.t
        cx, cy, heading = self.camera_pose()
        rng_v = config.PERCEPTION_VEHICLE_RANGE
        self.vehicles = [v for v in (sim.traffic.vehicles if sim.traffic else [])
                         if v.active and abs(v.x - cx) < rng_v and abs(v.y - cy) < rng_v
                         and math.hypot(v.x - cx, v.y - cy) < rng_v]
        meas = []                                   # (x, y, source)
        if self._k % max(1, config.CAMERA_DETECT_EVERY) == 0:
            meas += [(x, y, "camera") for x, y, *_ in self._detect()]
        self._k += 1
        # close-range sensors: anyone right next to the car, any direction (exact, like parking sensors)
        foot = sim.robot.footprint()
        near = [(p.x, p.y, "near") for p in sim.peds
                if abs(p.x - sim.robot.x) < 8 and abs(p.y - sim.robot.y) < 8
                and min(math.hypot(p.x - fx, p.y - fy) - fr for fx, fy, fr in foot) < config.PERCEPTION_NEAR]
        sensors = []
        if config.LIDAR_360:                        # 360-degree lidar on the roof: everyone in line of sight, any direction
            sensors += self._lidar()
        if config.INFRA_SENSORS:                    # connected crossings: roadside sensors report people near them
            sensors += [i for i in self._infra() if all(math.hypot(i[0] - q[0], i[1] - q[1]) > 1.0 for q in sensors)]
        if sensors:                                 # a camera detection of someone a sensor also reports: keep the sensor's
            meas = [m for m in meas if all(math.hypot(m[0] - q[0], m[1] - q[1]) > 1.0 for q in sensors)] + sensors
        # a camera detection of someone the close sensors also report: keep the sensor's (more exact)
        meas = [m for m in meas if all(math.hypot(m[0] - n[0], m[1] - n[1]) > 1.0 for n in near)] + near
        self._associate(meas, t, cx, cy)
        if config.TRACK_MERGE_DUPLICATES:
            self._merge_duplicates(t)
        # forget a track not seen for TRACK_FORGET s - unless the camera CANNOT see where the person
        # should be now (beside the car, outside the picture): then keep them up to CAMERA_COAST s
        for tid in list(self.all_tracks):
            tr = self.all_tracks[tid]
            unseen = t - tr.last_seen
            if unseen <= config.TRACK_FORGET:
                continue
            if unseen <= config.CAMERA_COAST and tr.confirmed and not self._in_view(*self._predicted(tr, t)):
                continue
            del self.all_tracks[tid]
            self.truth.pop(tid, None)
        self.tracks = {tid: tr for tid, tr in self.all_tracks.items() if tr.confirmed}
        self.visible = {tid for tid, tr in self.tracks.items() if tr.last_seen == t}
        # EVALUATION ONLY: which real person does each track follow?
        for tid, tr in self.all_tracks.items():
            if tr.last_seen == t:
                best = min(((math.hypot(p.x - tr.raw[1], p.y - tr.raw[2]), p.ped_id) for p in sim.peds),
                           default=(math.inf, None))
                self.truth[tid] = best[1] if best[0] < 1.5 else None
        return self.tracks

    def _in_view(self, x, y):
        """could the camera see someone standing at (x, y)? (inside the picture's width, feet in the picture)"""
        eye, _ = self._eye_target()
        r = self.sim.robot
        dx, dy = x - eye[0], y - eye[1]
        along = dx * math.cos(r.heading) + dy * math.sin(r.heading)
        across = -dx * math.sin(r.heading) + dy * math.cos(r.heading)
        if along <= 0.5:
            return False
        half = math.atan(math.tan(math.radians(config.CAMERA_FOV) / 2) * config.CAMERA_WIDTH / config.CAMERA_HEIGHT_PX)
        feet_min = config.CAMERA_MOUNT_HEIGHT / math.tan(math.radians(config.CAMERA_FOV) / 2)   # nearest visible ground
        return abs(math.atan2(across, along)) < half * 0.95 and feet_min < along < config.PERCEPTION_RANGE

    def _predicted(self, tr, t):
        if tr.kf is not None:
            dt = max(0.0, t - tr.kf.t)
            (x, y), (vx, vy) = tr.kf.position, tr.kf.velocity
            return x + vx * dt, y + vy * dt
        return tr.raw[1], tr.raw[2]

    def _associate(self, meas, t, cx, cy):
        pairs = []
        for j, (mx, my, src) in enumerate(meas):
            for tid, tr in self.all_tracks.items():
                px, py = self._predicted(tr, t)
                d = math.hypot(mx - px, my - py)
                gate = config.CAMERA_GATE + config.CAMERA_GATE_GROWTH * (t - tr.last_seen) + \
                    config.CAMERA_GATE_RANGE * math.hypot(mx - cx, my - cy)
                if d < gate:
                    pairs.append((d, j, tid))
        pairs.sort(key=lambda q: q[0])
        used_m, used_t = set(), set()
        for d, j, tid in pairs:
            if j in used_m or tid in used_t:
                continue
            used_m.add(j)
            used_t.add(tid)
            self._update(self.all_tracks[tid], t, meas[j])
        if config.TRACK_SECOND_PASS:                # ByteTrack-style second chance: a lost track before a new one
            for j, (mx, my, src) in enumerate(meas):
                if j in used_m:
                    continue
                best = None
                for tid, tr in self.all_tracks.items():
                    if tid in used_t or not getattr(tr, "confirmed", False) or tr.last_seen >= t:
                        continue
                    px, py = self._predicted(tr, t)
                    d = math.hypot(mx - px, my - py)
                    gate = config.CAMERA_GATE + config.CAMERA_GATE_GROWTH * (t - tr.last_seen) + \
                        config.CAMERA_GATE_RANGE * math.hypot(mx - cx, my - cy) + config.TRACK_SECOND_GATE
                    if d < gate and (best is None or d < best[0]):
                        best = (d, tid)
                if best is not None:
                    used_m.add(j)
                    used_t.add(best[1])
                    self._update(self.all_tracks[best[1]], t, meas[j])
        for j, m in enumerate(meas):
            if j in used_m:
                continue
            tr = Track(self._next_id, config.PED_RADIUS)
            tr.hits, tr.confirmed = 0, False
            self.all_tracks[self._next_id] = tr
            self._next_id += 1
            self._update(tr, t, m)
            if config.BLIND_SPOT_WATCH and not tr.confirmed and self._from_blind_spot(m[0], m[1]):
                tr.confirmed = True                 # someone stepping out of a blind spot: trust the first sighting
                self.blind_spot_confirms += 1

    def _merge_duplicates(self, t):
        """(TRACK_MERGE_DUPLICATES) a track NOT seen this step whose expected position is within TRACK_MERGE_DIST m
        of a track that WAS seen this step is a ghost of the same person (the tracker lost them and started a
        new track): drop the ghost."""
        now = [tr for tr in self.all_tracks.values() if tr.last_seen == t]
        for tid in list(self.all_tracks):
            tr = self.all_tracks[tid]
            if tr.last_seen >= t:
                continue
            px, py = self._predicted(tr, t)
            if any(math.hypot(px - o.position[0], py - o.position[1]) < config.TRACK_MERGE_DIST for o in now):
                del self.all_tracks[tid]
                self.truth.pop(tid, None)

    def _infra(self):
        """(INFRA_SENSORS) roadside sensors at the crossings: every person within INFRA_RANGE m of a signal or zebra
        crossing, with INFRA_NOISE m of error - including people the car's own camera cannot see."""
        sim = self.sim
        if getattr(self, "_infra_pts", None) is None:
            rm = sim.world.roadmap
            self._infra_pts = [c.center for c in (rm.crossings if rm is not None else []) if c.kind in config.INFRA_KINDS]
            self._infra_rng = np.random.default_rng([int(getattr(sim, "seed", 0) or 0), 777])
        out = []
        r2 = config.INFRA_RANGE ** 2
        for p in sim.peds:
            if any((p.x - cx) ** 2 + (p.y - cy) ** 2 < r2 for cx, cy in self._infra_pts):
                n = self._infra_rng.normal(0.0, config.INFRA_NOISE, 2)
                out.append((p.x + n[0], p.y + n[1], "infra"))
        return out

    # ---------- what blocks a line of sight (for the lidar) and where the blind spots are ----------
    def _sight_blockers(self):
        """static things a person can hide behind, as 2D shapes: boxes (x0, y0, x1, y1) and circles (x, y, r).
        Buildings, parked cars, bus stops (anything at least LIDAR_OCCLUDER_HEIGHT tall) and tree trunks.
        Low things (benches, planters, bins) and thin poles do not hide a person."""
        if self._occ is None:
            rm = self.sim.world.roadmap
            boxes, edge_boxes, circles = [], [], []
            for o in (rm.obstacles if rm is not None else []):
                if o.get("type") == "box":
                    if o.get("height", 3.0) < config.LIDAR_OCCLUDER_HEIGHT:
                        continue
                    (cx, cy), (hx, hy) = o["center"], o["half_extents"]
                    b = (cx - hx, cy - hy, cx + hx, cy + hy)
                    boxes.append(b)
                    if o.get("look") != "building":     # blind spots next to the road: parked cars, bus stops...
                        edge_boxes.append(b)
                elif o.get("type") == "cylinder" and o.get("look") == "tree":
                    circles.append((o["center"][0], o["center"][1], o.get("radius", 0.3)))
            self._occ = (np.array(boxes, float).reshape(-1, 4), np.array(edge_boxes, float).reshape(-1, 4),
                         np.array(circles, float).reshape(-1, 3))
        return self._occ

    def _vehicle_circles(self):
        c = [q for v in self.vehicles for q in v.circles()]
        return np.array(c, float).reshape(-1, 3)

    @staticmethod
    def _blocked(ax, ay, bx, by, boxes, circles):
        """does the straight line from (ax, ay) to just before (bx, by) pass through a box or a circle?"""
        dx, dy = bx - ax, by - ay
        if len(boxes):
            ddx = dx if abs(dx) > 1e-9 else 1e-9
            ddy = dy if abs(dy) > 1e-9 else 1e-9
            tx1, tx2 = (boxes[:, 0] - ax) / ddx, (boxes[:, 2] - ax) / ddx
            ty1, ty2 = (boxes[:, 1] - ay) / ddy, (boxes[:, 3] - ay) / ddy
            tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
            tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
            if np.any((tmax >= np.maximum(tmin, 0.0)) & (tmin < 0.97)):
                return True
        if len(circles):
            L2 = dx * dx + dy * dy
            if L2 > 1e-9:
                u = np.clip(((circles[:, 0] - ax) * dx + (circles[:, 1] - ay) * dy) / L2, 0.0, 0.97)
                px, py = ax + u * dx, ay + u * dy
                d = np.hypot(circles[:, 0] - px, circles[:, 1] - py)
                if np.any((d < circles[:, 2]) & (u > 0.0)):
                    return True
        return False

    def _lidar(self):
        """(LIDAR_360) a 360-degree lidar on the car's roof: every person within LIDAR_RANGE m in a clear line of
        sight (not behind a building, a parked or moving car, a bus stop or a tree), with LIDAR_NOISE m of error.
        It sees beside and behind the car, where the camera cannot; it cannot see through things."""
        sim, r = self.sim, self.sim.robot
        if self._lidar_rng is None:
            self._lidar_rng = np.random.default_rng([int(getattr(sim, "seed", 0) or 0), 555])
        boxes, _, circles = self._sight_blockers()
        R = config.LIDAR_RANGE
        near = lambda a: a[(a[:, 0] - R - 6 < r.x) & (a[:, 2] + R + 6 > r.x) & (a[:, 1] - R - 6 < r.y) & (a[:, 3] + R + 6 > r.y)]
        boxes = near(boxes) if len(boxes) else boxes
        circ = np.vstack([circles, self._vehicle_circles()]) if len(circles) else self._vehicle_circles()
        if len(circ):
            circ = circ[np.hypot(circ[:, 0] - r.x, circ[:, 1] - r.y) < R + 6]
        out = []
        for p in sim.peds:
            if abs(p.x - r.x) > R or abs(p.y - r.y) > R or math.hypot(p.x - r.x, p.y - r.y) > R:
                continue
            if self._blocked(r.x, r.y, p.x, p.y, boxes, circ):
                continue
            n = self._lidar_rng.normal(0.0, config.LIDAR_NOISE, 2)
            out.append((p.x + n[0], p.y + n[1], "lidar"))
        self.last_lidar = out                       # for drawing only
        return out

    def _from_blind_spot(self, x, y):
        """(BLIND_SPOT_WATCH) did this new person just come out of a blind spot? Yes if they appear close to the car
        (under BLIND_SPOT_CLOSE m: people are normally first seen far away) or right next to something that hides
        people near the road (a parked or stopped car, a bus stop, a tree)."""
        r = self.sim.robot
        d = math.hypot(x - r.x, y - r.y)
        if d > config.BLIND_SPOT_RANGE:
            return False
        if d < config.BLIND_SPOT_CLOSE:
            return True
        e = config.BLIND_SPOT_EDGE
        _, edge_boxes, circles = self._sight_blockers()
        if len(edge_boxes):
            gx = np.maximum(np.maximum(edge_boxes[:, 0] - x, 0.0), x - edge_boxes[:, 2])
            gy = np.maximum(np.maximum(edge_boxes[:, 1] - y, 0.0), y - edge_boxes[:, 3])
            if np.any(np.hypot(gx, gy) < e):
                return True
        circ = np.vstack([circles, self._vehicle_circles()]) if len(circles) else self._vehicle_circles()
        if len(circ) and np.any(np.hypot(circ[:, 0] - x, circ[:, 1] - y) - circ[:, 2] < e):
            return True
        return False

    def _update(self, tr, t, m):
        x, y, src = m
        if tr.history and t <= tr.history[-1][0]:
            return
        tr.add(t, x, y, self.noise)
        tr.last_seen = t
        tr.hits = getattr(tr, "hits", 0) + 1
        if src in ("near", "infra", "lidar") or tr.hits >= config.CAMERA_CONFIRM_HITS:
            tr.confirmed = True

    # ---------- the run's numbers (evaluation) ----------
    def stats_row(self):
        s = np.array([q[:2] for q in self.samples], float).reshape(-1, 2)
        dxy = np.array([q[3:5] for q in self.samples], float).reshape(-1, 2)
        seen = np.array(self.seen, float).reshape(-1, 2)
        fr = self.frames
        row = {"cam_frames": len(fr), "cam_matched": len(s),
               "cam_err_mean": round(float(s[:, 1].mean()), 3) if len(s) else math.nan,
               "cam_err_p90": round(float(np.percentile(s[:, 1], 90)), 3) if len(s) else math.nan,
               "cam_err_rms_axis": round(float(np.sqrt((dxy ** 2).mean())), 3) if len(s) else math.nan,
               "cam_err_median": round(float(np.median(s[:, 1])), 3) if len(s) else math.nan,
               "cam_head_share": round(float(np.mean([q[2] == "head" for q in self.samples])), 3) if len(s) else math.nan,
               "cam_bearing_share": round(float(np.mean([q[2] == "bearing" for q in self.samples])), 3) if len(s) else math.nan,
               "cam_seen": len(seen),
               "cam_miss_rate": round(float(1 - seen[:, 1].mean()), 3) if len(seen) else math.nan,
               "cam_false_per_frame": round(float(np.mean([f["false"] for f in fr])), 3) if fr else math.nan,
               "cam_ms_render": round(float(np.mean([f["ms_render"] for f in fr])), 1) if fr else math.nan,
               "cam_ms_detect": round(float(np.mean([f["ms_detect"] for f in fr])), 1) if fr else math.nan}
        for lo, hi in ((0, 10), (10, 20), (20, 30)):
            ms = (s[:, 0] >= lo) & (s[:, 0] < hi) if len(s) else np.zeros(0, bool)
            mv = (seen[:, 0] >= lo) & (seen[:, 0] < hi) if len(seen) else np.zeros(0, bool)
            row[f"cam_err_{lo}_{hi}"] = round(float(s[ms, 1].mean()), 3) if ms.any() else math.nan
            row[f"cam_n_{lo}_{hi}"] = int(ms.sum())
            row[f"cam_miss_{lo}_{hi}"] = round(float(1 - seen[mv, 1].mean()), 3) if mv.any() else math.nan
            row[f"cam_seen_{lo}_{hi}"] = int(mv.sum())
        return row
