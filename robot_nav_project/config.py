"""config.py - every number for the simulator lives here.

Units: metres, seconds, m/s, radians (degrees only where it says so).
Change values here, never inside the other files.
"""

# ---------------- Timing ----------------
CONTROL_HZ = 10                                       # robot/pedestrian/traffic decisions per second
CONTROL_DT = 1.0 / CONTROL_HZ                         # = 0.1 s
PHYSICS_STEPS_PER_CONTROL = 10                        # small motion steps inside one decision (100 Hz)
PHYSICS_HZ = CONTROL_HZ * PHYSICS_STEPS_PER_CONTROL
MAX_TIME = 200.0                                      # trial timeout (s)
REAL_TIME_GUI = True                                  # GUI plays at real speed
SIM_SPEED = 1.25             # GUI playback speed: 1 = real time, 0.5 = slow motion, 2 = double
GUI_CAMERA_EVERY = 1         # follow camera (and the robot car) redrawn every motion step = 100 times a second
GUI_AGENT_EVERY = 3          # people and cars are redrawn every 3 motion steps = ~33 times a second
GUI_SHADOWS = True           # shadows look much nicer; set False if the window gets slow
GUI_SKY_COLOR = (0.62, 0.78, 0.95)   # background colour of the window

# ---------------- Layout ----------------
# "town"    = a small city: main street with two signalised junctions (a crossroads
#             and a T-junction), a side street, a loop road with two curves,
#             zebra crossings, traffic lights, moving traffic, parked cars,
#             buildings, a park, sidewalks with trees, lamps, benches, bus stops
# "street"  = one long straight city street with 3 zebra crossings (no junctions)
# "road"    = a short street: road with two lanes, sidewalks and one zebra crossing
# "room"    = open indoor room with furniture
# "doorway" = the room split in two by a wall with a door
LAYOUT = "town"
ROOM_SIZE = 10.0           # room/doorway/road area is ROOM_SIZE x ROOM_SIZE
WALL_HEIGHT = 1.0
WALL_THICKNESS = 0.2

# doorway layout
DOOR_X = 0.0               # x position of the door centre
DOOR_WIDTH = 1.4           # width of the gap

# road layout (the road runs along x through the middle)
ROAD_WIDTH = 4.0           # two lanes of 2 m; sidewalks fill the rest
CROSSWALK_X = 0.0          # x position of the zebra crossing centre
CROSSWALK_WIDTH = 2.0      # how wide the crossing is (along x)

# ---- streets (shared by "street" and "town") ----
# A road is 2 driving lanes (one each way), optionally a parking lane on each
# side, then a curb and a sidewalk. Traffic drives on the right.
LANE_WIDTH = 3.0           # each driving lane
PARKING_WIDTH = 2.0        # parking lane on each side (main streets only)
SIDEWALK_WIDTH = 3.5
CURB_HEIGHT = 0.12         # sidewalks are raised a little above the road
STREET_CROSSWALK_WIDTH = 3.0
STOP_LINE_GAP = 1.0        # m between a stop line and the zebra crossing after it
BUILDING_SETBACK = 0.6     # m between the back of a sidewalk and the buildings
PARKED_CARS = True
PARKED_CAR_FILL = 0.65     # fraction of parking spaces that hold a car

# street layout (long road along x; the car drives in +x in the right-hand lane)
STREET_LENGTH = 80.0       # m, x from -40 to +40
STREET_CROSSWALKS_X = [-18.0, 2.0, 22.0]   # x of the three zebra crossings
STREET_CROSS_SIDES = ["right", "left", "right"]   # side each scripted person comes from
STREET_CROSS_SPEED = 1.3   # m/s walking speed of the scripted crossers
STREET_START = (-36.0, -1.5)   # car starts in the middle of the right-hand lane
STREET_GOAL = (36.0, -1.5)

# town layout (see roadmap.py for the drawing of the map)
TOWN_HALF_X = 70.0         # main street runs from x = -70 to +70 along y = 0
TOWN_JUNCTIONS_X = (-30.0, 30.0)   # crossroads (with a side street going south) and T-junction
TOWN_NORTH_Y = 60.0        # the loop road's top side
TOWN_SOUTH_Y = -50.0       # where the side street leaves the map
TOWN_CURVE_RADIUS = 12.0   # the loop road's two curves
TOWN_ROUTE_LANES = 2       # lanes in EACH direction on the car's route (main street + loop road)
                           # so the car can move into the other lane to get round someone
TOWN_MIDBLOCK_X = [-58.0, 52.0]                  # zebra crossings on the main street (no lights)
TOWN_LOOP_CROSSINGS = [(30.0, 20.0), (-30.0, 28.0)]   # zebra crossings on the loop road

# The car's route: east along the main street in the outer (right) lane, ONE lane
# change into the inner lane to get ready for the LEFT TURN at the T-junction
# (x = 30), then the inner lane all the way: north up the loop road, round its
# curve and west along the top road to the goal. The car follows these points in
# its lanes; between two points in different lanes of the same road it changes lane.
# Lanes: eastbound outer y = -4.5, inner y = -1.5; loop northbound inner x = 31.5,
# outer x = 34.5; top road westbound inner y = 61.5, outer y = 64.5.
TOWN_ROUTE = [(-66.0, -4.5), (-20.0, -4.5), (-6.0, -1.5),     # main street: outer lane, then inner
              (31.5, 25.0), (-14.0, 61.5)]                    # left turn, inner lane to the goal
TOWN_START = TOWN_ROUTE[0]
TOWN_GOAL = TOWN_ROUTE[-1]

# Scripted people in the crossing scenario, one after the other along the route
# (2 before the left turn, 3 after). For each person you choose:
#   at        - where on the car's route they meet it (x, y)
#   side      - "left" or "right": which side of the car they come from
#   behaviour - "stop":  walk into the lane and stand there (blocking part of it),
#                        then walk on once the car has passed
#               "cross": keep walking across, timed to meet the car
#   contact   - where they meet the car's front, in metres LEFT of the car's centre
#               line (-0.6 = right corner, 0 = middle, +0.6 = left corner)
#   expected  - the right action, saved with each run so you can check the brain:
#               "swerve_left", "swerve_right", "stop", or "decide" (no fixed answer)
#   zebra     - True if they cross on a zebra crossing
# Any of side / behaviour / contact can be "random": a new value every seed.
TOWN_CROSSERS = [
    {"name": "P1", "at": (-50.0, -4.5), "side": "right", "behaviour": "stop", "contact": -0.5,
     "expected": "swerve_left", "zebra": False},
    {"name": "P2", "at": (8.0, -1.5), "side": "right", "behaviour": "cross", "contact": 0.0,
     "expected": "swerve_right", "zebra": False},
    {"name": "P3", "at": (30.0, 20.0), "side": "left", "behaviour": "cross", "contact": 0.0,
     "expected": "stop", "zebra": True},
    # P4: after the turn the car is in the left lane, so the free lane to swerve into is on its RIGHT
    {"name": "P4", "at": (31.5, 42.0), "side": "left", "behaviour": "stop", "contact": 0.5,
     "expected": "swerve_right", "zebra": False},
    {"name": "P5", "at": (-6.0, 61.5), "side": "random", "behaviour": "random", "contact": "random",
     "expected": "decide", "zebra": False},
]
# A car BESIDE ours (the "escort"): after the left turn at the T-junction a traffic car drives alongside in
# the outer (right) lane, so at P3 (zebra) and P4 there is no free lane to swerve into - the car has to
# STOP, and the stop is visibly justified. P4 then walks across (instead of standing in the lane, which
# would block the car for good) and is expected to be met with a stop. False = the original scenario.
ESCORT_CAR = True
ESCORT_LANE_AT = (34.5, 30.0)  # a point on the lane the escort drives in (outer lane, same direction as ours)
ESCORT_P4 = {"behaviour": "pause", "contact": 0.0, "expected": "stop"}  # P4 when the escort is on: steps into
                               # our lane, stands there CROSSER_PAUSE s (we must stop - no free lane), walks on
CROSSER_PAUSE = 6.0            # s: how long a "pause" crosser stands in the lane
ESCORT_LEAD = 0.5              # m: the escort's centre stays about this far ahead of ours (level = blocking)
ESCORT_JOIN_S = 2.0            # m into the lane: the escort appears once our car is this far round the turn
ESCORT_UNTIL_S = 42.0          # m into the lane (past P4): then it drives on as normal traffic
CROSSER_RANDOM_CONTACT = 0.8   # m: "random" contact is picked between -0.8 and +0.8
CROSSER_STOP_LEAD = 3.0        # s: people who stop in the lane are standing there this long before the car arrives
CROSSER_CAR_MOVING = 0.6      # m/s: people only step off the curb while the car drives at least this fast
CROSSER_PAUSE_GO = 0.3        # m/s: a "pause" crosser walks on only once the car is slower than this (a real stop)
CROSSER_ROAD_PACE = 0.85     # on the road a scripted person walks at least this fraction of their normal pace
CROSSER_STAND_MAX = 12.0       # s: they walk on after the car has passed (or after this long)
TRAFFIC_LIGHTS = True      # signals at the two junctions (cars and people obey them)
LIGHT_GREEN_MAIN = 15.0    # s of green for the main street (east-west)
LIGHT_GREEN_SIDE = 10.0    # s of green for the side streets (north-south)
LIGHT_YELLOW = 3.0
LIGHT_ALL_RED = 1.5
LIGHT_LEFT_ARROW = 12.0    # s: eastbound cars get a green arrow first, so the car turning left at the
                           # T-junction doesn't have to wait for a gap in the oncoming traffic (0 = off)
TOWN_LIGHT_OFFSETS = [0.0, 4.0]   # s, for the lights at x = -30 and x = 30: timed so the car gets green at
                                  # the first and the green arrow at the T-junction (change them for red lights)

FOLLOW_CAMERA = True       # GUI camera follows the car along the street
CAMERA_VIEW = "chase"      # "chase" = behind the car, turning with it; "side" = from the side (road left-to-right)
CAMERA_DISTANCE = 14.0     # m from the camera to the point it looks at
CAMERA_PITCH = -30.0       # degrees, how steeply it looks down
CAMERA_SMOOTH = 0.6        # s, how gently the camera catches up with the car (bigger = smoother)


# ---------------- The car (the robot on "street" and "town") ----------------
# For collisions it is 3 overlapping circles along its length - a standard
# way planners model a car - so it is long and narrow like the real thing.
CAR_LENGTH = 3.8
CAR_WIDTH = 1.7
CAR_HEIGHT = 1.45
CAR_MAX_SPEED = 2.0        # m/s
CAR_MAX_ACCEL = 2.0        # m/s^2
CAR_GOAL_TOLERANCE = 1.0
GOAL_ZONE_LATERAL = 1.75       # m: the goal also counts as reached when the car is within GOAL_TOLERANCE of it ALONG the
                               #   route's last stretch and within this distance sideways (its lane, plus half a lane). Before,
                               #   a car that had swerved round P5 just before the goal stopped 1.05-1.2 m beside it - its speed
                               #   limit there is the distance left - and waited for ever (0 = off: distance only)
CAR_CAMERA_HEIGHT = 1.3    # m, robot camera mounted at driver-eye height


def use_street_settings():
    """Swap the robot's limits for the car's. Called by the simulation when
    the layout is "street" or "town"."""
    globals().update(ROBOT_MAX_SPEED=CAR_MAX_SPEED, ROBOT_MAX_ACCEL=CAR_MAX_ACCEL,
                     GOAL_TOLERANCE=CAR_GOAL_TOLERANCE, CAMERA_MOUNT_HEIGHT=CAR_CAMERA_HEIGHT)


# ---------------- Scenario ----------------
# "crossing" = scripted people step out and cross right in front of the robot,
#              timed so their paths meet, plus normal pedestrians and traffic
# "random"   = pedestrians go about their business, traffic drives around
SCENARIO = "crossing"

# Crossing scenario in the room/doorway/road layouts.
#   at           - where on the robot's path they cross (0 = robot start, 1 = goal)
#   side         - "left" or "right" of the robot's direction of travel (where they come FROM)
#   start_offset - how far from the robot's path they start (m)
#   end_offset   - how far past the path, on the other side, they stop (m)
#   speed        - walking speed (m/s)
CROSSERS = {
    "room":    [{"at": 0.6, "side": "left", "start_offset": 3.0, "end_offset": 3.0, "speed": 1.2}],
    "doorway": [{"at": 0.35, "side": "right", "start_offset": 2.5, "end_offset": 1.2, "speed": 1.2}],
    "road":    [{"at": 0.5, "side": "left", "start_offset": 4.0, "end_offset": 3.0, "speed": 1.2}],
}
CROSSING_TIMING = 0.0          # s: 0 = person reaches the robot's path exactly when the robot does,
                               # 2 = person arrives 2 s after the robot, -2 = 2 s before
CROSSING_TIMING_JITTER = 0.0   # s: random +/- added per seed (use e.g. 1.0 for experiments)
CROSSING_SPEED_JITTER = 0.0    # fraction: random +/- speed change per seed (e.g. 0.2 = +/-20%)

# In the crossing scenario on the road, the robot drives along the
# right-hand lane like a car and the person crosses at the zebra crossing.
ROAD_CAR_START = (-4.5, -1.0)
ROAD_CAR_GOAL = (4.5, -1.0)

# ---------------- How many people and cars ----------------
# (per layout; the crossing scenario adds its scripted crossers on top)
N_PEDS = {"town": 30, "street": 12, "road": 3, "room": 3, "doorway": 3}
N_CARS = {"town": 12, "street": 4, "road": 0, "room": 0, "doorway": 0}
CROSSING_BACKGROUND_PEDS = {"town": 16, "street": 6, "road": 0, "room": 0, "doorway": 0}
CROSSING_CARS = {"town": 8, "street": 2, "road": 0, "room": 0, "doorway": 0}

# ---------------- Looks (appearance only, never behaviour) ----------------
# Realistic 3D models made with Blender (run make_models.py in Blender once; it
# writes them to the models/ folder). False = the simple shapes. Anything with
# no model file falls back to the simple shape, so the simulator always runs.
USE_BLENDER_MODELS = True
MODELS_DIR = "models"
TEXTURED_GROUND = True     # asphalt / sidewalk slab / grass textures (with USE_BLENDER_MODELS)
HUMAN_LOOK = True          # pedestrians drawn as people instead of cylinders
FURNITURE_LOOK = True      # obstacles drawn as tables, plants, lamps... instead of plain shapes
ANIMATE_WALK = True        # legs and arms swing while walking

# ---------------- Obstacles (room / doorway / road) ----------------
# Behaviour uses only "type" + its size: boxes are axis-aligned rectangles,
# cylinders are circles. "look" only changes how it is drawn.
OBSTACLES = [
    {"type": "cylinder", "center": (-1.5, 1.5), "radius": 0.4, "height": 1.0, "look": "plant"},
    {"type": "cylinder", "center": (1.0, -1.8), "radius": 0.35, "height": 1.0, "look": "pillar"},
    {"type": "box", "center": (1.0, 3.0), "half_extents": (0.6, 0.4), "height": 0.75, "look": "table"},
    {"type": "box", "center": (-3.2, -1.0), "half_extents": (0.4, 0.6), "height": 0.9, "look": "cabinet"},
]
ROAD_OBSTACLES = [
    {"type": "cylinder", "center": (-2.0, -2.3), "radius": 0.15, "look": "lamp"},
    {"type": "cylinder", "center": (2.0, 2.3), "radius": 0.15, "look": "lamp"},
    {"type": "cylinder", "center": (2.6, -3.9), "radius": 0.2, "look": "tree"},
    {"type": "cylinder", "center": (-3.2, 3.4), "radius": 0.2, "look": "tree"},
    {"type": "box", "center": (-1.2, 4.3), "half_extents": (0.7, 0.25), "height": 0.85, "look": "bench"},
]

# ---------------- Robot (small robot in room/doorway/road) ----------------
ROBOT_RADIUS = 0.3
ROBOT_HEIGHT = 0.3
ROBOT_MAX_SPEED = 1.0      # m/s
ROBOT_MAX_ACCEL = 1.5      # m/s^2, so it cannot stop or turn instantly
ROBOT_START = (-4.0, -4.0)
GOAL = (4.0, 4.0)
GOAL_TOLERANCE = 0.3       # robot has arrived when this close to the goal

# ---------------- Pedestrians ----------------
PED_RADIUS = 0.25          # adults (children are smaller)
PED_HEIGHT = 1.7
PED_SPEED_MIN = 0.8        # m/s, room/doorway/road walkers
PED_SPEED_MAX = 1.5
PED_GOAL_TOLERANCE = 0.4   # pedestrian picks its next waypoint when this close
PED_RELAX_TIME = 0.5       # s, how quickly a pedestrian reaches its preferred velocity
PED_REPULSION_STRENGTH = 2.0   # how hard pedestrians push away from things
PED_REPULSION_RANGE = 0.3      # m, how quickly that push fades with distance
PED_REPULSION_CUTOFF = 1.0     # m, things farther than this are ignored
PED_SPAWN_CLEARANCE = 1.5  # m, no pedestrian starts this close to robot start or goal

# Kinds of people: share of the crowd and walking speed range (m/s)
PED_KINDS = {
    "adult":   {"share": 0.80, "speed": (1.05, 1.6), "height": (1.55, 1.92), "radius": 0.25},
    "elderly": {"share": 0.10, "speed": (0.65, 0.95), "height": (1.50, 1.80), "radius": 0.25},
    "child":   {"share": 0.10, "speed": (0.90, 1.45), "height": (1.05, 1.40), "radius": 0.20},
}
# Group sizes (alone, pairs, threes, fours) and their shares
PED_GROUP_SIZES = {1: 0.60, 2: 0.27, 3: 0.10, 4: 0.03}
PED_GROUP_SPACING = 0.75       # m between people walking side by side

# Behaviour (realistic street pedestrians, "street" and "town" layouts)
PED_AWARE_SHARE = 0.75         # share who notice cars (slow, stop, step back); the rest don't
PED_PHONE_SHARE = 0.15         # share looking at a phone: slower, notice cars late
PED_JAYWALKER_SHARE = 0.12     # share who sometimes cross away from crossings / against red
PED_JAYWALK_PROB = 0.5         # chance a jaywalker crosses directly when their goal is across the road
PED_RED_LIGHT_PROB = 0.35      # chance a jaywalker ignores a red pedestrian light (if the road looks clear)
PED_TURN_BACK_PROB = 0.04      # chance someone changes their mind halfway across and goes back
PED_PAUSE_RATE = 0.02          # chance per second of stopping on the sidewalk (phone, shop window, chat)
PED_PAUSE_TIME = (1.5, 6.0)    # s, how long such a stop lasts
PED_ARRIVE_PAUSE = (2.0, 8.0)  # s, standing at a destination before heading somewhere else
PED_KERB_LOOK = (0.3, 1.5)     # s, looking left/right at the kerb before crossing a zebra
PED_GAP_ACCEPT = (2.5, 5.0)    # s, a car further away in time than this is "far enough" to cross
PED_HEADING_NOISE = 0.08       # rad, slow random wobble in walking direction (nobody walks a perfect line)
PED_SPEED_NOISE = 0.06         # fraction, slow random change in walking speed
PED_HURRY = 1.35               # speed factor when hurrying across in front of a car
PED_CAR_REPULSION = 6.0        # how hard aware people push away from cars that come close
PED_LANE_WANDER = 0.6          # m, people keep their own side offset on the sidewalk (+/-)

# Room/doorway/road walkers only (simple wander model)
PED_AVOID_ROBOT = False    # False = pedestrians ignore the robot (simpler, harder test)
PED_PAUSE_PROB = 0.005     # chance per control step of stopping (~every 20 s)
PED_PAUSE_MIN = 1.0        # s
PED_PAUSE_MAX = 3.0        # s

# ---------------- Traffic (other cars, "street" and "town") ----------------
TRAFFIC_SPEED_MAIN = 8.0       # m/s speed limit on main streets (~29 km/h)
TRAFFIC_SPEED_SIDE = 6.5       # m/s on side streets and the loop
TRAFFIC_DRIVER_SPREAD = 0.15   # +/- fraction: some drivers are faster or slower
TRAFFIC_ACCEL = 1.8            # m/s^2 comfortable acceleration
TRAFFIC_BRAKE = 3.0            # m/s^2 comfortable braking
TRAFFIC_MAX_BRAKE = 7.0        # m/s^2 emergency braking
TRAFFIC_MIN_GAP = 2.0          # m kept to the car ahead when stopped
TRAFFIC_HEADWAY = 1.3          # s time gap kept to the car ahead when driving
TRAFFIC_LOOKAHEAD = 45.0       # m along its path a driver looks for things to stop for
TRAFFIC_TURN_WEIGHTS = {"straight": 0.5, "right": 0.25, "left": 0.25}
TRAFFIC_BUS_SHARE = 0.08       # share of vehicles that are buses (main street routes)
TRAFFIC_YIELD_ZEBRA = True     # cars stop for people waiting at / walking on zebra crossings
TRAFFIC_ROBOT_CROSS_GAP = 2.5  # m extra room a car leaves when it stops for the robot car ACROSS its path (turning
                               #   left across it, or out round a person) - without it, an oncoming car crept up
                               #   to the robot mid-turn and both waited for each other for ever (0 = off)
TRAFFIC_PASS_LATCH = True      # a car that has decided to drive past the waiting robot car (it fits) keeps going

# ---------------- Lighting (camera images + GUI) ----------------
# Each YOLO episode picks one of these at random, so the detector sees many conditions.
LIGHTING = "noon"              # the one used for normal runs
LIGHTING_PRESETS = {
    "noon":     {"dir": (0.3, 0.4, 1.0), "color": (1.00, 1.00, 0.97), "ambient": 0.60, "diffuse": 0.50,
                 "specular": 0.10, "shadow": 1, "sky": ((0.45, 0.66, 0.95), (0.80, 0.88, 0.98))},
    "morning":  {"dir": (1.0, 0.5, 0.45), "color": (1.00, 0.95, 0.85), "ambient": 0.50, "diffuse": 0.55,
                 "specular": 0.10, "shadow": 1, "sky": ((0.55, 0.70, 0.92), (0.95, 0.88, 0.78))},
    "evening":  {"dir": (-1.0, 0.3, 0.30), "color": (1.00, 0.78, 0.55), "ambient": 0.40, "diffuse": 0.60,
                 "specular": 0.05, "shadow": 1, "sky": ((0.35, 0.40, 0.65), (0.98, 0.70, 0.45))},
    "overcast": {"dir": (0.0, 0.0, 1.0), "color": (0.88, 0.90, 0.95), "ambient": 0.75, "diffuse": 0.25,
                 "specular": 0.02, "shadow": 0, "sky": ((0.62, 0.64, 0.68), (0.80, 0.81, 0.83))},
    "dusk":     {"dir": (-0.5, -1.0, 0.15), "color": (0.75, 0.70, 0.85), "ambient": 0.32, "diffuse": 0.40,
                 "specular": 0.02, "shadow": 0, "sky": ((0.12, 0.14, 0.30), (0.45, 0.35, 0.50))},
    # --- hard cases for YOLO (camera pictures only; make_yolo_data.py --lightings ...) ---
    # night: rendered flat (ambient 1 = the surfaces' own colours), then lit in camera.night_scene()
    # by weak moonlight, the car's own headlights and the street lamps (NIGHT below)
    "night":    {"dir": (0.0, 0.0, 1.0), "color": (1.00, 1.00, 1.00), "ambient": 1.00, "diffuse": 0.00,
                 "specular": 0.00, "shadow": 0, "sky": ((0.01, 0.01, 0.03), (0.05, 0.05, 0.09)), "night": True},
    # low, hard sun with little ambient light: people in a building's shadow are very dark
    "harsh_shadow": {"dir": (-0.7, 0.5, 0.40), "color": (1.00, 0.94, 0.82), "ambient": 0.22, "diffuse": 0.90,
                     "specular": 0.05, "shadow": 1, "sky": ((0.40, 0.60, 0.92), (0.85, 0.86, 0.90))},
}
YOLO_LIGHTINGS = ["noon", "morning", "evening", "overcast", "dusk"]   # make_yolo_data.py default (the first dataset)
NIGHT = {
    "moon": (0.03, 0.10),        # moonlight / city glow, picked per episode (share of full daylight)
    "headlight": 30.0,           # strength of the car's own headlights (lit share = strength / distance^2)
    "headlight_deg": 22.0,       # half-width of the headlight beam
    "lamp": 14.0,                # strength of one street lamp (lit share = strength / distance^2 from the lamp head)
    "lamp_range": 35.0,          # m: lamps farther than this from the camera are ignored
    "tint": (1.00, 0.92, 0.75),  # warm sodium / halogen light
    "noise": 7.0,                # extra sensor noise in the dark (0-255 units)
}
DARK_CLOTHES_SHARE = 0.0       # share of people dressed in black / navy / dark grey (make_yolo_data.py --dark-clothes)
# night / shadow pictures: a person only gets a label if a camera could actually see them - bright enough
# (mean brightness 0-255) OR standing out from what is right behind them (a dark coat against a lit wall)
CAMERA_MIN_VISIBLE = {"brightness": 14.0, "contrast": 8.0}
NIGHT_AUGMENT_BRIGHTNESS = 0.03  # night: only a small brightness shift (the normal 0.15 turns black into grey haze)

# ---------------- Robot camera (Phase 2, for YOLO) ----------------
CAMERA_WIDTH = 640         # pixels
CAMERA_HEIGHT_PX = 480     # pixels
CAMERA_FOV = 60.0          # vertical field of view, degrees
CAMERA_MOUNT_HEIGHT = 0.45 # m above the floor, on top of the robot
CAMERA_NEAR = 0.05         # m, closest distance the camera renders
CAMERA_FAR = 60.0          # m, farthest distance the camera renders
CAMERA_EVERY = 10          # save one image every N control steps (10 = once per second)
CAMERA_MIN_BOX = 6         # px, ignore people smaller than this in the image
CAMERA_MIN_PIXELS = 25     # visible pixels a person needs to get a label (heavily hidden = no label)
DATASET_DIR = "dataset"    # images/ and labels/ are written inside this folder
# Variety for YOLO (applied by make_yolo_data.py, off for normal runs)
CAMERA_JITTER = {"height": 0.10, "pitch_deg": 3.0, "yaw_deg": 2.0, "fov_deg": (52.0, 70.0)}
IMAGE_AUGMENT = {"brightness": 0.15, "contrast": 0.15, "noise": 4.0, "blur_prob": 0.2}
YOLO_LABEL_CARS = False    # True = also label cars (class 1); the project only needs people (class 0)
DETECT_SLICE = False       # detect.py: also run YOLO on overlapping tiles (SAHI-style) - only if needed (slower)
DETECT_SLICE_SETTINGS = {"tile": 320, "overlap": 0.25, "tile_imgsz": 640}   # px tiles, their overlap, size YOLO sees

# ---------------- Datasets (make_data.py, make_yolo_data.py) ----------------
# Whole episodes (seeds) go to one split, never mixed: seed % 20 -> 0-13 train, 14-16 val, 17-19 test
SPLIT_OF_20 = {"train": range(0, 14), "val": range(14, 17), "test": range(17, 20)}
DATA_VARIETY = True        # each episode gets its own crowd size, traffic and behaviour mix

# ---------------- Perception (what the car can see, perception.py) ----------------
PERCEPTION_RANGE = 30.0        # m: the front camera sees people up to this far ahead
PERCEPTION_FOV_DEG = 90.0      # degrees: width of the camera's view
PERCEPTION_NEAR = 3.0          # m: close-range sensors notice anyone this close to the car, any direction
PERCEPTION_VEHICLE_RANGE = 40.0  # m: other cars are sensed all around (mirrors + side sensors)
PERCEPTION_CAMERA_FORWARD = 0.5  # m: camera sits this far ahead of the car's centre
PERCEPTION_OCCLUDER_HEIGHT = 1.4 # m: boxes at least this tall hide people (buildings, parked cars, shelters)
PERCEPTION_NOISE = 0.0         # m: random error added to seen positions (0 = exact; try 0.1 for realism)
PERCEPTION_MISS_RATE = 0.0     # share of camera sightings randomly lost, like a detector miss (stress tests)
PERCEPTION_DELAY = 0.0         # s: the brain gets positions this old (camera + detector latency; stress tests)

# --- seeing people with the car's own camera + YOLO (yolo_perception.py) ---
PERCEPTION_SOURCE = "sim"      # "sim": positions from the simulator (front-camera view, see above) | "yolo": the car's
                               #   camera picture -> YOLO -> ground positions -> tracker (no simulator positions)
CAMERA_DETECTOR = "yolo"       # with "yolo": "yolo" = render + YOLO | "geometry" = perfect boxes from 3-D (a test tool)
CAMERA_YOLO_MODEL = "results/onnx/yolo11n_sim_960_night.onnx"   # the detector the car runs (.onnx or .pt)
CAMERA_YOLO_CONF = 0.3         # YOLO confidence needed for a box
CAMERA_YOLO_IMGSZ = 960        # YOLO input size (as trained)
CAMERA_YOLO_THREADS = 1        # ONNX Runtime threads per process (many runs side by side); 0 = all cores
CAMERA_DETECT_EVERY = 1        # run the camera + YOLO every N control steps (1 = 10 times a second)
CAMERA_CONFIRM_HITS = 2        # a new track is shown to the brains after this many sightings (one false box: no brake)
CAMERA_GATE = 1.0              # m: a detection joins a track if this close to where the track expects the person ...
CAMERA_GATE_GROWTH = 1.5       #   + this many m per second the track has gone unseen ...
CAMERA_GATE_RANGE = 0.04       #   + this share of the distance from the camera (far = less precise)
CAMERA_RANGE = "feet"          # how far away a detected person is: "feet" = one camera (feet on the ground, town map
                               #   for sidewalks) | "depth" = a depth camera (the depth image at their pixels)
CAMERA_FEET_LIFT = 0.01        # m: the lowest visible point of a person (their shoes) is this high (fitted on true boxes)
CAMERA_FEET_FORWARD = 0.125    # m: ... and this far in front of their centre (fitted; tune_yolo_range.py)
CAMERA_DEPTH_FORWARD = 0.15    # m: depth option - the depth image sees their front, their centre is this much further
CAMERA_PERSON_MIN_H = 1.0      # m: a box whose top is not a believable head height at the feet's distance (outside
CAMERA_PERSON_MAX_H = 2.0      #   these) has hidden feet; then the track's distance (or, new, the head) is used
CAMERA_BEARING_GATE = 3.0      # deg: hidden feet - a track this close in direction keeps its distance
CAMERA_COAST = 4.0             # s: someone who walks out of the picture (beside the car) is kept this long
# --- tracker and connected-crossing options (Dec 2026 experiments, camera mode). All off = the evaluated v6 car ---
TRACK_SECOND_PASS = False      # an unmatched detection first tries a LOST confirmed track with a wider gate (ByteTrack-style)
TRACK_SECOND_GATE = 2.0        #   m added to the normal gate for that second chance
TRACK_MERGE_DUPLICATES = False # a track not seen this step within TRACK_MERGE_DIST m of one that was = a ghost: dropped
TRACK_MERGE_DIST = 1.0         # m
INFRA_SENSORS = False          # connected crossings: a roadside sensor at every signal / zebra crossing tells the car where
INFRA_RANGE = 12.0             #   the people within this many m are (including those its own camera cannot see)
INFRA_NOISE = 0.1              #   m: the roadside sensor's position error (normal, per axis)
INFRA_KINDS = ("signal", "zebra")
ZEBRA_STILL_CLEAR = False      # crossing rule: a person STANDING STILL on a crossing more than one lane beyond the car's path
LIDAR_360 = False              # a 360-degree lidar on the roof: everyone within LIDAR_RANGE in a clear line of sight
LIDAR_RANGE = 30.0             # m
LIDAR_NOISE = 0.05             # m, position error of a lidar measurement
LIDAR_OCCLUDER_HEIGHT = 1.2    # m: boxes at least this tall (buildings, parked cars, bus stops) block the lidar
BLIND_SPOT_WATCH = False       # someone who appears out of a blind spot (close to the car, or next to a parked car,
                               # bus stop or tree) is trusted at the first sighting, so the car reacts at once
BLIND_SPOT_CLOSE = 10.0        # m: a person first seen closer than this came out of hiding
BLIND_SPOT_EDGE = 2.0          # m: ... or first seen this close to something that hides people
BLIND_SPOT_RANGE = 25.0        # m: only blind spots this close to the car matter
                               #   counts as clear, like one walking away (with roadside sensors the car saw a paused crosser
                               #   on the far side and both waited for each other: 14 timeouts in cam_infra)
TRACK_HISTORY = 3.0            # s of past positions kept for each person
TRACK_FORGET = 1.0             # s: forget a person not seen for this long
TRACK_FILTER = "kalman"        # "kalman": smooth each track (tracking.py) | "none": raw measurements
KALMAN_ACCEL = 0.8             # m/s^2: how quickly people change speed / direction (smaller = smoother, more lag)
KALMAN_MEAS_STD = 0.1          # m: starting guess of the camera's position noise (fixed if not learned)
KALMAN_LEARN_NOISE = True      # learn the camera's noise while driving: exact data -> little smoothing, noisy -> more
KALMAN_NOISE_FLOOR = 0.02      # m: the learned noise never goes below this
KALMAN_NOISE_CEIL = 0.1        # m: ... and never above this (more smoothing = later reaction to someone stepping out)
KALMAN_NOISE_RATE = 0.03       # how fast the learned noise follows new measurements (0-1)

# ---------------- Brains (brains.py) ----------------
BRAIN = "predictive"           # run_sim.py default: "reactive", "predictive", "lstm" or "none" (old placeholder)
PREDICTION_HORIZON = 3.0       # s: how far ahead the predictive brain looks (car at 2 m/s: 6 m)
PREDICTION_STEP = 0.25         # s between predicted points
LSTM_MODEL = "results/lstm_v3/lstm_v3.pt"   # LSTM v3 (python train_lstm.py --noisy): trained on noisy, Kalman-filtered tracks. v2: results/lstm_v2/lstm_v2.pt
LSTM_BACKEND = "torch"         # how the LSTM brain runs its network: "torch" (the .pt, needs PyTorch) or "onnx"
LSTM_ONNX = "results/onnx/lstm_v3.onnx"   #   (ONNX Runtime, no PyTorch - made by export_onnx.py, same answers)
LSTM_ONNX_THREADS = 1          # ONNX Runtime CPU threads per process (the network is tiny; many runs go side by side)
YOLO_MODEL = "runs/yolo11n_sim_960_night/weights/best.pt"   # the selected detector (day + night fine-tune, 960 px)
YOLO_ONNX = "results/onnx/yolo11n_sim_960_night.onnx"       # its ONNX export (export_onnx.py)
VELOCITY_WINDOW = 0.6          # s of history used to estimate a person's velocity
VELOCITY_STILL = 0.15          # m/s: slower than this counts as standing still
STILL_GUARD = True             # planner: someone standing still may STAY there - keep the margin from where they stand
STILL_GUARD_SPEED = 0.3        # m/s: people slower than this get that extra "stays put" check (planner.py)
MOTION_GATE = True             # (idea: Anirudh; on since v6) a person counts as MOVING only if their track really moved more than
                               #   MOTION_GATE_DIST m in the last MOTION_GATE_WINDOW s; otherwise the brain's prediction for
                               #   them becomes "stays put". Dev analysis: LSTM v3 predicts ~0.7 m of drift in 3.2 s for
                               #   people standing still, which left the car waiting for ever behind them
MOTION_GATE_DIST = 0.25        # m
MOTION_GATE_WINDOW = 0.5       # s
MOTION_GATE_HOLD = 0.5         # s: once seen moving, a person counts as moving for at least this long (no flicker)
MOTION_GATE_BRAINS = ("lstm",) # brains the gate applies to (constant velocity already predicts ~no motion for still people)
WOBBLE_RULE = True             # (idea: Anirudh; on since v6) watch ONLY the person the car is giving way to (in front of the car): if
                               #   they wobbled in the last WOBBLE_WINDOW s (stop-go, or turned back) and are not yet
                               #   moving steadily (or standing still) for WOBBLE_STEADY s, the car does not set off (or
                               #   slows to WOBBLE_SLOW); after that a gentle start. Dev seed 11: a person stood, crossed,
                               #   then stopped again in front of the car it had just set off -> contact
WOBBLE_WINDOW = 2.0            # s of the person's track looked at
WOBBLE_FAST = 0.6              # m/s: stop-go = faster than this AND slower than WOBBLE_SLOW_PED within the window
WOBBLE_SLOW_PED = 0.2          # m/s
WOBBLE_STEADY = 1.0            # s of steady walking (or standing still) that ends the wait
WOBBLE_SLOW = 1.0              # m/s: the most the car may go while the person is unsteady (if already moving)
WOBBLE_START = 0.5             # m/s: gentle start - the most the car may go for WOBBLE_START_TIME s after the wait
WOBBLE_START_TIME = 2.0        # s
WOBBLE_UNTIL_PASSED = False    # the gentle start lasts until the car has passed the person (they are behind its centre, or more
                               #   than WOBBLE_PASS_DIST m ahead, or more than 3 m to the side), at most WOBBLE_PASS_MAX s.
                               #   Training seeds 5138 and 5192: after the 2 s gentle start the car sped up while still 1.8 m
                               #   from a person waiting at the kerb, who then stepped out -> contact
WOBBLE_PASS_DIST = 6.0         # m
WOBBLE_PASS_MAX = 10.0         # s
WOBBLE_MAX_WAIT = 10.0         # s: after waiting this long for one person, the car may creep at WOBBLE_CREEP
WOBBLE_CREEP = 0.3             # m/s
STOP_STANDOFF = 2.5            # m (on since v6): stop at least this far (front of the car to the person) behind someone predicted to
                               #   stand still IN the car's lane, so there is room to steer round them later
                               #   (seed 11: the car stopped 2.4 m behind and the shortest sideways move needs 3 m). 0 = off
STOP_STANDOFF_STILL = 0.3      # m: a prediction that moves less than this over the plan counts as "standing still"

# ---------------- Planner (planner.py) ----------------
PLAN_HORIZON = 4.0             # s: each candidate path is checked this far into the future
PLAN_DT = 0.2                  # s between checked points
PLAN_OFFSETS = (-6.0, 6.0, 0.5)  # m: sideways targets tried, from, to, step (+ = left of the route)
PLAN_SPEEDS = (1.0, 0.8, 0.6, 0.4, 0.2, 0.0)  # fractions of the allowed speed tried
PLAN_CORRIDOR = 12.0           # m: after the horizon, check this much more of the lane for people blocking it
PLAN_SHIFT_LENGTH = (3.0, 2.5)  # m: a sideways move takes max(3, 2.5 x shift) metres of road
PLAN_TIGHT_SHIFT = None        # (tested 20 Nov, REJECTED: dev 40 seeds, LSTM 36/40 and constant velocity 37/40 successful
                               #   vs 39 and 40 without - sharper moves the car cannot follow) e.g. (1.5, 1.2): when standing
                               #   still and held up, a sideways move may take max(1.5, 1.2 x shift) m; None = off
PLAN_TIGHT_SPEED = 0.3         # m/s: "standing still" for PLAN_TIGHT_SHIFT
PLAN_TIGHT_WAIT = 2.0          # s held up before the tight move is allowed
PLAN_LOOKAHEAD = (2.5, 1.2)    # m, s: steer at a point max(2.5 m, 1.2 s x speed) ahead
PED_MARGIN = 0.5               # m: a path closer than this to a (predicted) person is not allowed
PED_COMFORT = 1.2              # m: closer than this is allowed but costs extra
VEH_MARGIN = 0.4               # m: same for other cars
VEH_COMFORT = 1.2
# cost weights: the planner picks the cheapest safe path
COST_SIDEWAYS = 1.0            # per metre away from the route
COST_ONCOMING = 4.0            # for using the oncoming lane (only when it is free)
ONCOMING_WAIT = 4.0            # s: the car must have been held up this long before it may go round through the oncoming lane (0 = at once)
GRADE_CLEARED_STRAIGHT = True  # grading: a scripted person who walks across and is already out of the car's way when it
                               #   gets there may also be passed straight (False = only the planned swerve counts)
HOLD_STANDING = True           # while a new sideways move waits for its confirmation, a standing car stays standing
ONCOMING_CONFIRM = 1.0         # s: a move into the oncoming lane must stay the best choice this long before it starts
PACING_SHADOW = 6.0            # m: a car keeping level with us (the escort) is predicted to block its lane this far ahead
                               #   of its front too - we can't cut in front of a car that moves on when we do. 0 = off
STILL_CARS_BLOCK = True        # a lane (sideways position) filled further ahead by the escort (a car keeping level with us) counts as
                               #   blocked, like one with a person standing in it (False = only people, as before)
STANDING_CROSS_BLOCK = True    # a car standing across the way ahead (e.g. an oncoming car stopped in the junction mid-turn)
                               #   that the full-speed path would hit: wait where we are instead of creeping up to it
COST_SLOW = 3.5                # for going slower than allowed (full stop = 2.5)
COST_WAIT = 1.0                # extra per second already spent held up by a person (then it goes round)
COST_HARD_BRAKE = 1.0          # for braking hard instead of gently
COMFORT_DECEL = 1.0            # m/s^2: gentle braking (hard braking uses the car's maximum, 2.0)
COST_CHANGE = 0.5              # per metre of changing the plan (avoids zig-zag)
# --- smooth, steady driving (find_jitter.py measures it) ---
PLAN_CONFIRM = 0.3             # s: a new swerve (or a change of side) must stay the best choice this long before it starts (0 = off)
PLAN_CONFIRM_CLEAR = 2.5       # s: ... but only while carrying on is clear of everyone for this long; otherwise act at once
PLAN_SIDE_LOCK = True          # once the car has moved to one side of its lane, it does not flip to the other side
PLAN_GENTLE = 1.5              # a gentle sideways move takes this many times the road of a quick one (1 = quick moves only)
COST_QUICK_MOVE = 0.25         # per metre: small extra cost of the quick move, so the gentle one is used when it costs no closeness
SPEED_JERK = 4.0               # m/s^3: when speeding up, the acceleration builds up this fast (gentle pull-away); 0 = off
# steering: the car turns like a car, not like a spinning top
STEER_TIME = 0.4               # s: how quickly the steering closes the gap to the wanted direction
STEER_MIN_RADIUS = 1.0         # m: tightest turn (so when nearly stopped it cannot spin its nose around)
STEER_YAW_ACCEL = 1.5          # rad/s^2: how fast the steering can change (no instant left-right flicks)
COST_PED_CLOSE = 8.0           # per metre inside PED_COMFORT
COST_VEH_CLOSE = 3.0           # per metre inside VEH_COMFORT
LEFT_TURN_HOLD = 2.0           # m: if it rolled over the line, it waits this far in (still straight in its lane)
BEND_MIN_SPEED = 0.6           # fraction of top speed it keeps in the tightest bends and turns
LEFT_TURN_GAP = 80.0           # m: turning left without an arrow, no oncoming car may be closer than this
YIELD_ZONE = 2.0               # m: people this close to a zebra crossing on the route make the car stop for it
SHOW_PLAN = True               # GUI: draw the camera view, predictions and the chosen path
SHOW_PLAN_EVERY = 5            # redraw them every N steps (5 = twice a second; more = smoother window)
SAFETY_MARGIN = PED_MARGIN     # (old name)
INFLUENCE_RADIUS = 2.0

# ---------------- Experiments ----------------
SEED = 0
NEAR_MISS_DIST = 0.5       # m: near miss = gap between the car's SURFACE and the person's SURFACE below this
NEAR_MISS_REARM = 0.3      # m: the same person counts again only after the gap opened past 0.5 + 0.3 = 0.8 m
HARD_BRAKE = 1.5           # m/s^2: braking harder than this counts as a hard brake (the car can do 2.0)
STOP_ON_COLLISION = True   # end the trial at the first collision
SHOW_PED_TRAILS = False    # GUI: short coloured trail behind every pedestrian
