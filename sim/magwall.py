"""MuJoCo steel plate and ship cabin scenes with a differential belt-speed controller."""

import argparse
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


URDF = Path(__file__).resolve().parents[1] / "model/DrillingRobot_V6_3D_mujoco.urdf"
SHIP_SCENE = URDF.with_name("ship_cabin.xml")
SHIP_SCENES = {
    "ship": SHIP_SCENE,
    "ship-old": URDF.with_name("ship_cabin_old.xml"),
    "ship-350": URDF.with_name("ship_cabin_350.xml"),
}
TRACKS = ("rear_L_track", "rear_R_track", "front_L_track", "front_R_track")
PIVOTS = ("J1L", "J1R", "J3L", "J3R")
ARTICULATIONS = ("J2", *PIVOTS)
SWITCHES = ("J4", "J5")
DRIVES = ("M1", "M2", "M3", "M4")
BELT_TRAVEL_PER_REV = 28 * 0.008
PITCH_RADIUS = BELT_TRAVEL_PER_REV / math.tau
SHAFT_SPEED_LIMIT = 10.0
BELT_SPEED_LIMIT = SHAFT_SPEED_LIMIT * PITCH_RADIUS
TRACK_WIDTH = 0.340
EFFECTIVE_TRACK_WIDTH = 2.5 * TRACK_WIDTH
FLAT_TRACK_ANGLE = math.radians(-5)
TRACK_FACE_Y = -0.07980127019
ADJACENT_TREAD_FACE = -2 * math.pi / 3
FRICTION = 0.65
MAGNET_FORCE = 1900.0
GAP_DECAY = 0.004
TIMESTEP = 0.001
ZERO_TORQUE = np.zeros(3)
STEEL_GROUP = 3
STIFFENER_GROUP = 5
ROBOT_COLLISION_GROUP = 4
POLE_RECESS = 0.003
RAY_CUTOFF = 0.035
# Local -Y points out through the tread. The off-axis rays cover its edges.
POLE_RAYS = np.array([[0., -1., 0.], [.5, -math.sqrt(.75), 0.],
                      [-.5, -math.sqrt(.75), 0.], [0., -math.sqrt(.75), .5],
                      [0., -math.sqrt(.75), -.5]])
POLE_RAY_WEIGHTS = np.array([.6, .1, .1, .1, .1])


def magnetic_force(angle, gap):
    """Pull in newtons for one switch, with radians and metres as inputs."""
    angle = max(0.0, min(angle, math.pi / 2))
    return MAGNET_FORCE * math.sin(angle) ** 2 * math.exp(-max(0.0, gap) / GAP_DECAY)


def belt_speeds(speed, yaw_rate):
    """Return left and right tread speeds in m/s. Positive yaw is left."""
    correction = EFFECTIVE_TRACK_WIDTH * yaw_rate / 2
    sides = np.array([speed - correction, speed + correction])
    return sides / max(1.0, float(np.max(np.abs(sides))) / BELT_SPEED_LIMIT)


def pad_name(track, index):
    return f"{track}_adhesion_{index}"


def plane_basis(incline):
    angle = math.radians(incline)
    cos, sin = math.cos(angle), math.sin(angle)
    # Columns are uphill, left, and away from the steel plate.
    return np.array([[cos, 0.0, -sin], [0.0, 1.0, 0.0], [sin, 0.0, cos]])


def quaternion(matrix):
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, matrix.ravel())
    return quat


def add_plate(scene, world, basis):
    assets = ET.SubElement(scene, "asset")
    ET.SubElement(assets, "texture", name="plate_grid", type="2d", builtin="checker",
                  width="128", height="128", rgb1="0.28 0.33 0.38", rgb2="0.33 0.38 0.43",
                  mark="edge", markrgb="0.19 0.23 0.27")
    ET.SubElement(assets, "material", name="plate_surface", texture="plate_grid",
                  texrepeat="4 4", texuniform="true")
    ET.SubElement(world, "geom", name="steel_plate", type="plane", size="30 30 0.1",
                  quat=" ".join(map(str, quaternion(basis))), material="plate_surface",
                  friction=f"{FRICTION} 0 0", condim="3", priority="1", solref="0.008 1")
    light_direction = -basis[:, 2] - 0.4 * basis[:, 0]
    ET.SubElement(world, "light", name="plate_light", directional="true", castshadow="false",
                  dir=" ".join(map(str, light_direction)), ambient="0.22 0.22 0.22",
                  diffuse="0.65 0.65 0.65", specular="0.1 0.1 0.1")


def build_model(basis, scene_name="plate", articulated=False):
    try:
        spec = mujoco.MjSpec.from_file(str(URDF))
    except TypeError:
        # MuJoCo 3.2.3 exposes the reader as an instance method.
        spec = mujoco.MjSpec()
        spec.from_file(str(URDF))
    urdf_model = spec.compile()
    scene = ET.fromstring(spec.to_xml())
    ET.SubElement(scene, "option", timestep=str(TIMESTEP), integrator="Euler",
                  cone="elliptic", jacobian="dense", iterations="80", tolerance="1e-10")
    world = scene.find("worldbody")
    for geom in world.iter("geom"):
        if int(geom.get("contype", "1")):
            geom.set("group", str(ROBOT_COLLISION_GROUP))

    if scene_name in SHIP_SCENES:
        ship_path = SHIP_SCENES[scene_name]
        cabin = ET.parse(ship_path).getroot()
        scene.extend((cabin.find("default"), cabin.find("asset")))
        scene.find("compiler").set("meshdir", str(ship_path.parent))
        # The standalone scene is already oriented with its floor at zero incline.
        frame = ET.SubElement(world, "frame", quat=" ".join(map(str, quaternion(basis))))
        frame.extend(cabin.find("worldbody"))
    else:
        add_plate(scene, world, basis)

    for track in TRACKS:
        body = world.find(f".//body[@name='{track}']")
        for index, x in enumerate((-0.055, 0.055)):
            ET.SubElement(body, "site", name=pad_name(track, index),
                          pos=f"{x} {TRACK_FACE_Y} 0", size="0.003", group="4",
                          rgba="0.95 0.36 0.15 0.8")

    actuators = ET.SubElement(scene, "actuator")
    if articulated:
        for joint in ARTICULATIONS:
            lower, upper = urdf_model.joint(joint).range
            # Provisional actuator limits for dynamics trials; hardware torques are unspecified.
            ET.SubElement(actuators, "position", name=f"pose_{joint}", joint=joint,
                          kp="160" if joint == "J2" else "45",
                          kv="14" if joint == "J2" else "4", ctrllimited="true",
                          ctrlrange=f"{lower} {upper}", forcelimited="true",
                          forcerange="-60 60" if joint == "J2" else "-20 20")
    else:
        locks = ET.SubElement(scene, "equality")
        for joint, angle in [("J2", 0.0), *((name, FLAT_TRACK_ANGLE) for name in PIVOTS)]:
            ET.SubElement(locks, "joint", name=f"plane_{joint}", joint1=joint,
                          polycoef=f"{angle} 0 0 0 0", solref="0.006 1", solimp="0.99 0.999 0.001")

    for joint in SWITCHES:
        ET.SubElement(actuators, "position", name=joint, joint=joint, kp="0.001", kv="0.000025",
                      ctrllimited="true", ctrlrange=f"0 {math.pi / 2}")
    for joint in DRIVES:
        ET.SubElement(actuators, "velocity", name=joint, joint=joint, kv="0.00002",
                      ctrllimited="true", ctrlrange=f"{-SHAFT_SPEED_LIMIT} {SHAFT_SPEED_LIMIT}")

    return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))


class SteelRaycast:
    """Sample finite steel surfaces and recover the outward normal at each hit."""

    def __init__(self, model):
        self.model = model
        self.group = np.zeros(6, dtype=np.uint8)
        # Stiffeners can occlude a pole even when they cannot attract it.
        self.group[[STEEL_GROUP, STIFFENER_GROUP]] = 1
        self.geoms = np.empty(len(POLE_RAYS), dtype=np.int32)
        self.distances = np.empty(len(POLE_RAYS))
        self.normals = np.empty((len(POLE_RAYS), 3))
        self.native_normals = "normal" in mujoco.mj_multiRay.__doc__.splitlines()[0]
        self.mesh_planes = {}
        if not self.native_normals:
            for mesh in set(model.geom_dataid[(model.geom_group == STEEL_GROUP) &
                                                (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)]):
                start = model.mesh_faceadr[mesh]
                faces = model.mesh_face[start:start + model.mesh_facenum[mesh]]
                vertices = model.mesh_vert[model.mesh_vertadr[mesh] + faces].astype(float)
                a, b, c = vertices.transpose(1, 0, 2)
                normals = np.cross(b - a, c - a)
                lengths = np.linalg.norm(normals, axis=1)
                valid = lengths > 1e-12
                self.mesh_planes[mesh] = a[valid], normals[valid] / lengths[valid, None]

    def cast(self, data, origin, directions):
        args = (self.model, data, origin, directions.ravel(), self.group, True, -1,
                self.geoms, self.distances)
        if self.native_normals:
            mujoco.mj_multiRay(*args, self.normals.ravel(), len(POLE_RAYS), RAY_CUTOFF)
            self.geoms[self.distances > RAY_CUTOFF] = -1
            return
        # Older multi-ray culling can drop oblique hits on thin boxes.
        for i, direction in enumerate(directions):
            self.distances[i] = mujoco.mj_ray(self.model, data, origin, direction, self.group,
                                              True, -1, self.geoms[i:i + 1])
            if self.distances[i] > RAY_CUTOFF:
                self.geoms[i] = -1
            geom = self.geoms[i]
            if geom < 0:
                continue
            rotation = data.geom_xmat[geom].reshape(3, 3)
            hit = origin + direction * self.distances[i]
            local = rotation.T @ (hit - data.geom_xpos[geom])
            if self.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
                axis = np.argmin(np.abs(np.abs(local) - self.model.geom_size[geom]))
                self.normals[i] = np.sign(local[axis]) * rotation[:, axis]
            else:
                points, normals = self.mesh_planes[self.model.geom_dataid[geom]]
                offsets = np.abs(np.einsum("ij,ij->i", local - points, normals))
                alignment = normals @ (rotation.T @ direction)
                face = np.argmin(offsets + 1e-7 * alignment)
                self.normals[i] = rotation @ normals[face]


class PlanarClimber:
    """Command forward speed and yaw rate on a flat steel plane."""

    def __init__(self, incline=None, magnets=(90.0, 90.0), *, scene="plate", articulated=False):
        if scene != "plate" and scene not in SHIP_SCENES:
            raise ValueError("scene must be plate or one of " + ", ".join(SHIP_SCENES))
        if incline is None:
            incline = 0.0 if scene in SHIP_SCENES else 90.0
        if not 0 <= incline <= 90:
            raise ValueError("incline must be between 0 and 90 degrees")
        self.incline = incline
        self.scene = scene
        self.basis = plane_basis(incline)
        self.normal = self.basis[:, 2]
        self.model = build_model(self.basis, scene, articulated)
        self.data = mujoco.MjData(self.model)
        self.root = self.model.body("B1_frame").id
        self.wall = self.model.geom("steel_plate").id
        self.plate_origin = (
            self.model.site("ship_start").pos.copy() if scene in SHIP_SCENES else np.zeros(3)
        )
        self.magnetic_steel = self.model.geom_group == STEEL_GROUP
        self.magnetic_steel[self.wall] = True
        self.steel = self.magnetic_steel | (self.model.geom_group == STIFFENER_GROUP)
        self.raycast = SteelRaycast(self.model) if scene in SHIP_SCENES else None
        track_bodies = [self.model.body(name).id for name in TRACKS]
        self.track_index = {body: index for index, body in enumerate(track_bodies)}
        self.pads = [
            (self.model.site(pad_name(name, pad)).id, body, index // 2)
            for index, (name, body) in enumerate(zip(TRACKS, track_bodies))
            for pad in range(2)
        ]
        self.rear_corner_face = False
        self.rear_face_angle = 0.
        self.rear_pole_rotation = np.eye(3)
        self.adjacent_rear_rotation = np.array([[-.5, math.sqrt(.75), 0.],
                                                [-math.sqrt(.75), -.5, 0.], [0., 0., 1.]])
        self.switch_qpos = [int(self.model.joint(name).qposadr[0]) for name in SWITCHES]
        self.switch_ctrl = [self.model.actuator(name).id for name in SWITCHES]
        self.drive_ctrl = [self.model.actuator(name).id for name in DRIVES]
        self.drive_dofs = [int(self.model.joint(name).dofadr[0]) for name in DRIVES]
        self.pose_ctrl = ([self.model.actuator(f"pose_{name}").id for name in ARTICULATIONS]
                          if articulated else None)
        self.base_qpos = int(self.model.joint("floating_base").qposadr[0])
        self.integral = np.zeros(2)
        self.previous_target = np.zeros(2)
        self.measured_velocity = np.zeros(2)
        self.spatial_velocity = np.empty(6)
        self.applied_magnetic_force = np.zeros(2)
        self.pole_targets = np.full(len(self.pads), -1, dtype=int)
        self.pole_forces = np.zeros((len(self.pads), 3))
        self.last_belt_speeds = np.zeros(2)
        self.set_magnets(*magnets)
        self.data.qpos[self.switch_qpos] = self.data.ctrl[self.switch_ctrl]

        for joint in PIVOTS:
            self.data.joint(joint).qpos[0] = FLAT_TRACK_ANGLE
        if self.pose_ctrl is not None:
            self.data.ctrl[self.pose_ctrl] = [0.0, *([FLAT_TRACK_ANGLE] * len(PIVOTS))]
        mujoco.mj_forward(self.model, self.data)
        rear, _, front, _ = track_bodies
        self.base_forward = self.data.xpos[front] - self.data.xpos[rear]
        self.base_forward /= np.linalg.norm(self.base_forward)
        self.base_center = self.data.xpos[track_bodies].mean(axis=0)
        transverse = np.array([0.0, 0.0, 1.0])
        self.base_rotation = np.stack(
            (self.base_forward, transverse, np.cross(self.base_forward, transverse))
        )
        pose = self.data.qpos[self.base_qpos:self.base_qpos + 7]
        pose[:3] = self.plate_origin - TRACK_FACE_Y * self.normal
        pose[3:] = quaternion(self.basis @ self.base_rotation)
        mujoco.mj_forward(self.model, self.data)

    def select_rear_face(self, angle):
        """Select the effective magnetic face of the triangular rear treads."""
        self.rear_face_angle = angle
        cosine, sine = math.cos(angle), math.sin(angle)
        self.rear_pole_rotation = np.array([[cosine, -sine, 0.],
                                            [sine, cosine, 0.], [0., 0., 1.]])
        for index, (site, _, _) in enumerate(self.pads[:4]):
            x = (-.055, .055)[index % 2]
            self.model.site_pos[site] = self.rear_pole_rotation @ [x, TRACK_FACE_Y, 0.]

    def set_magnets(self, rear_degrees, front_degrees):
        """Set the rear and front switch servos independently, in degrees."""
        if not (0 <= rear_degrees <= 90 and 0 <= front_degrees <= 90):
            raise ValueError("magnet angles must be between 0 and 90 degrees")
        self.data.ctrl[self.switch_ctrl] = np.deg2rad([rear_degrees, front_degrees])

    def planar_pose(self):
        """Return uphill and left positions in metres, and yaw in radians."""
        position = self.data.qpos[self.base_qpos:self.base_qpos + 3]
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, self.data.qpos[self.base_qpos + 3:self.base_qpos + 7])
        rotation = rotation.reshape(3, 3)
        forward = self.basis.T @ (rotation @ self.base_forward)
        uphill, left = self.basis[:, :2].T @ (position + rotation @ self.base_center - self.plate_origin)
        return float(uphill), float(left), math.atan2(forward[1], forward[0])

    def _command_belts(self, speed, yaw_rate, normal):
        d = self.data
        rotation = d.xmat[self.root].reshape(3, 3)
        heading = rotation @ self.base_forward
        heading -= normal * np.dot(heading, normal)
        heading /= max(1e-10, float(np.linalg.norm(heading)))
        mujoco.mj_objectVelocity(
            self.model, d, mujoco.mjtObj.mjOBJ_XBODY, self.root, self.spatial_velocity, 0)
        angular = self.spatial_velocity[:3]
        linear = self.spatial_velocity[3:] + np.cross(angular, rotation @ self.base_center)
        measured = np.array([linear @ heading, angular @ normal])
        self.measured_velocity += TIMESTEP / (0.04 + TIMESTEP) * (measured - self.measured_velocity)
        target = np.array([speed, yaw_rate])
        reversals = (target * self.previous_target <= 0) & (target != self.previous_target)
        self.integral[reversals] = 0.0
        self.previous_target = target
        error = target - self.measured_velocity
        candidate = np.clip(self.integral + TIMESTEP * error, [-0.15, -0.5], [0.15, 0.5])
        proportional = target + np.array([0.5, 0.25]) * error
        integral_gain = np.array([2.0, 1.2])
        drive = proportional + integral_gain * self.integral
        trial = proportional + integral_gain * candidate
        max_tread = abs(drive[0]) + EFFECTIVE_TRACK_WIDTH * abs(drive[1]) / 2
        trial_tread = abs(trial[0]) + EFFECTIVE_TRACK_WIDTH * abs(trial[1]) / 2
        if trial_tread <= max(BELT_SPEED_LIMIT, max_tread):
            self.integral = candidate
            drive = trial
        self.last_belt_speeds = belt_speeds(*drive)
        d.ctrl[self.drive_ctrl] = self.last_belt_speeds[[0, 1, 0, 1]] / PITCH_RADIUS

    def _apply_adhesion(self):
        d = self.data
        d.qfrc_applied[:] = 0
        self.applied_magnetic_force.fill(0)
        self.pole_targets.fill(-1)
        self.pole_forces.fill(0)
        for index, (site, body, module) in enumerate(self.pads):
            point = d.site_xpos[site]
            angle = d.qpos[self.switch_qpos[module]]
            if self.raycast is None:
                gap = (point - self.plate_origin) @ self.normal
                pull = magnetic_force(angle, gap) / 4
                force = -pull * self.normal
                if pull > 0:
                    self.pole_targets[index] = self.wall
            else:
                pull, force = self._pull_on_steel(index, point, body, angle)
                if module == 0 and self.rear_corner_face:
                    # Both neighboring tread faces can couple to the steel at a
                    # corner. Share one pole's rated force between the faces.
                    adjacent = self.data.xmat[body].reshape(3, 3) @ self.adjacent_rear_rotation
                    local = self.model.site_pos[site]
                    other_point = self.data.xpos[body] + adjacent @ local
                    first_target = self.pole_targets[index]
                    other_pull, other_force = self._pull_on_steel(
                        index, other_point, body, angle, rotation=adjacent)
                    if pull >= other_pull:
                        self.pole_targets[index] = first_target
                    scale = min(1., magnetic_force(angle, 0) / (4 * max(pull + other_pull, 1e-12)))
                    pull = scale * (pull + other_pull)
                    force *= scale
                    other_force *= scale
                    mujoco.mj_applyFT(self.model, d, other_force, ZERO_TORQUE,
                                      other_point, body, d.qfrc_applied)
                    self.pole_forces[index] = other_force
            self.applied_magnetic_force[module] += pull
            self.pole_forces[index] += force
            mujoco.mj_applyFT(self.model, d, force, ZERO_TORQUE, point, body, d.qfrc_applied)

    def _pull_on_steel(self, index, point, body, angle, rotation=None):
        """Sum ray contributions without assigning the full pole force to every surface."""
        raycast = self.raycast
        capacity = magnetic_force(angle, 0) / 4
        if not capacity:
            return 0.0, np.zeros(3)
        if rotation is None:
            rotation = self.data.xmat[body].reshape(3, 3)
            if index < 4:
                rotation = rotation @ self.rear_pole_rotation
        directions = POLE_RAYS @ rotation.T
        pole_axis = directions[0]
        origin = point - POLE_RECESS * pole_axis
        raycast.cast(self.data, origin, directions)
        hits = ((raycast.geoms >= 0) & (raycast.distances <= RAY_CUTOFF)
                & self.magnetic_steel[raycast.geoms])
        if not hits.any():
            return 0.0, np.zeros(3)
        normals = raycast.normals[hits]
        rays = directions[hits]
        incidence = -np.einsum("ij,ij->i", normals, rays)
        facing = np.maximum(0.0, -(normals @ pole_axis))
        # Use the normal gap from the pole itself, excluding the ray origin's recess.
        gaps = np.maximum(0.0, raycast.distances[hits] * incidence - POLE_RECESS * facing)
        forces = capacity * POLE_RAY_WEIGHTS[hits] * facing * np.exp(-gaps / GAP_DECAY)
        strongest = np.argmax(forces)
        if forces[strongest] > 0:
            self.pole_targets[index] = raycast.geoms[hits][strongest]
        return forces.sum(), -(forces @ normals)

    def _apply_belt_contact_targets(self):
        d = self.data
        tread_speeds = PITCH_RADIUS * d.qvel[self.drive_dofs]
        for contact in d.contact:
            first, second = contact.geom
            if contact.efc_address < 0 or contact.dim < 3 or not (self.steel[first] or self.steel[second]):
                continue
            steel_first = self.steel[first]
            track_geom = second if steel_first else first
            track = self.model.geom_bodyid[track_geom]
            if track not in self.track_index:
                continue
            frame = contact.frame.reshape(3, 3)
            # The tread follows the contact tangent around the end rollers as well
            # as along the flat run. In the contact frame the tangential components
            # of axle cross normal are (axle dot tangent2, -axle dot tangent1).
            axle = d.xmat[track].reshape(3, 3)[:, 2]
            tangent_target = np.array([axle @ frame[2], -axle @ frame[1]])
            tangent_target *= tread_speeds[self.track_index[track]]
            rows = slice(contact.efc_address + 1, contact.efc_address + 3)
            # Shift the tangential velocity target while MuJoCo still solves the
            # unilateral normal force and the coupled Coulomb friction limit.
            d.efc_aref[rows] += d.efc_KBIP[rows, 1] * tangent_target

    def step(self, speed=0.0, yaw_rate=0.0, *, normal=None):
        """Advance one model timestep. Inputs are m/s and rad/s."""
        mujoco.mj_step1(self.model, self.data)
        self._command_belts(speed, yaw_rate, self.normal if normal is None else normal)
        self._step_contacts()

    def step_tracks(self, joint_angles, belt_velocities):
        """Advance articulated motion with joint targets (rad) and four belt speeds (m/s)."""
        if self.pose_ctrl is None:
            raise RuntimeError("step_tracks requires an articulated model")
        mujoco.mj_step1(self.model, self.data)
        self.data.ctrl[self.pose_ctrl] = joint_angles
        self.data.ctrl[self.drive_ctrl] = np.clip(belt_velocities, -BELT_SPEED_LIMIT,
                                                 BELT_SPEED_LIMIT) / PITCH_RADIUS
        self._step_contacts()

    def _step_contacts(self):
        self._apply_adhesion()
        self._apply_belt_contact_targets()
        mujoco.mj_step2(self.model, self.data)


DEMO = (
    ("hold", 0.0, 0.0, 1.0),
    ("forward", 0.12, 0.0, 3.0),
    ("reverse", -0.10, 0.0, 2.5),
    ("left", 0.07, 0.55, 2.5),
    ("right", 0.07, -0.55, 2.5),
    ("hold", 0.0, 0.0, 1.0),
)


def run_mission(robot, mission, viewer=None):
    start_time = time.monotonic()
    for label, speed, yaw_rate, seconds in mission:
        uphill_start, left_start, yaw_start = robot.planar_pose()
        for step in range(round(seconds / TIMESTEP)):
            if viewer is not None and not viewer.is_running():
                return
            robot.step(speed, yaw_rate)
            if viewer is not None and step % 16 == 0:
                viewer.sync()
                time.sleep(max(0.0, start_time + robot.data.time - time.monotonic()))
        uphill, left, yaw = robot.planar_pose()
        delta_yaw = math.remainder(yaw - yaw_start, math.tau)
        rear, front = robot.applied_magnetic_force
        print(f"{label:>7s}  uphill {uphill-uphill_start:+.3f} m  left {left-left_start:+.3f} m"
              f"  yaw {math.degrees(delta_yaw):+.1f} deg  pull {rear:.0f}/{front:.0f} N", flush=True)


def configure_camera(camera, robot, incline):
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = robot.root
    camera.lookat[:] = robot.data.subtree_com[robot.root]
    camera.distance = 1.5
    camera.azimuth = 75 if robot.scene in SHIP_SCENES else 20
    camera.elevation = -20 - (90 - incline) / 2


def wasd_command(pressed, speed, yaw_rate):
    """Return the two signed commands from the currently held keys."""
    linear = speed * (int("w" in pressed) - int("s" in pressed))
    angular = yaw_rate * (int("a" in pressed) - int("d" in pressed))
    return linear, angular


def bind_wasd_camera(glfw, window, model, scene, camera):
    mouse = mujoco.mjtMouse
    last_cursor = glfw.get_cursor_pos(window)

    def move_cursor(window, x, y):
        nonlocal last_cursor
        dx, dy = x - last_cursor[0], y - last_cursor[1]
        last_cursor = x, y
        _, height = glfw.get_window_size(window)
        if not height:
            return
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
            # Tracking keeps the camera centred on the robot and prevents panning.
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            action = mouse.mjMOUSE_MOVE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            action = mouse.mjMOUSE_ROTATE_V
        else:
            return
        mujoco.mjv_moveCamera(model, action, dx / height, dy / height, scene, camera)

    def scroll(window, xoffset, yoffset):
        mujoco.mjv_moveCamera(model, mouse.mjMOUSE_ZOOM, 0, 0.05 * yoffset, scene, camera)

    glfw.set_cursor_pos_callback(window, move_cursor)
    glfw.set_scroll_callback(window, scroll)


def run_wasd(robot, incline, speed, yaw_rate):
    import glfw

    if not glfw.init():
        raise RuntimeError("GLFW could not initialize. Run --wasd from a graphical desktop.")
    try:
        window = glfw.create_window(960, 720, "MagWall-Climber | WASD", None, None)
        if window is None:
            raise RuntimeError("GLFW could not open the MuJoCo window.")
        glfw.make_context_current(window)
        glfw.swap_interval(1)

        camera = mujoco.MjvCamera()
        configure_camera(camera, robot, incline)
        options = mujoco.MjvOption()
        options.geomgroup[3] = 0
        scene = mujoco.MjvScene(robot.model, maxgeom=512)
        mujoco.mjv_updateScene(robot.model, robot.data, options, None, camera,
                               mujoco.mjtCatBit.mjCAT_ALL, scene)
        bind_wasd_camera(glfw, window, robot.model, scene, camera)
        font = mujoco.mjtFontScale.mjFONTSCALE_150
        context = mujoco.MjrContext(robot.model, font)
        keymap = {"w": glfw.KEY_W, "s": glfw.KEY_S, "a": glfw.KEY_A, "d": glfw.KEY_D}
        previous = time.monotonic()
        accumulated = 0.0
        try:
            while not glfw.window_should_close(window):
                frame_start = time.monotonic()
                glfw.poll_events()
                if glfw.get_key(window, glfw.KEY_ESCAPE) == glfw.PRESS:
                    break
                if glfw.get_key(window, glfw.KEY_R) == glfw.PRESS:
                    configure_camera(camera, robot, incline)
                pressed = set()
                if glfw.get_window_attrib(window, glfw.FOCUSED):
                    pressed = {letter for letter, key in keymap.items()
                               if glfw.get_key(window, key) == glfw.PRESS}
                linear, angular = wasd_command(pressed, speed, yaw_rate)

                accumulated += min(frame_start - previous, 0.05)
                previous = frame_start
                steps = int(accumulated / TIMESTEP)
                for _ in range(steps):
                    robot.step(linear, angular)
                accumulated -= steps * TIMESTEP

                width, height = glfw.get_framebuffer_size(window)
                if width and height:
                    viewport = mujoco.MjrRect(0, 0, width, height)
                    mujoco.mjv_updateScene(robot.model, robot.data, options, None, camera,
                                           mujoco.mjtCatBit.mjCAT_ALL, scene)
                    mujoco.mjr_render(viewport, scene, context)
                    mujoco.mjr_overlay(
                        mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                        viewport, "W/S\nA/D\nMouse\nScroll\nR\nEsc\nCommand",
                        "Forward / reverse\nTurn left / right\nOrbit (left) / pan (right)\n"
                        "Zoom\nFollow robot\nQuit\n"
                        f"{linear:+.2f} m/s   {angular:+.2f} rad/s", context)
                    glfw.swap_buffers(window)
                time.sleep(max(0.0, 1 / 60 - (time.monotonic() - frame_start)))
        finally:
            context.free()
    finally:
        glfw.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("plate", *SHIP_SCENES), default="plate",
                        help="steel plate or ship cabin")
    parser.add_argument("--incline", type=float,
                        help="driving surface incline in degrees (default: plate 90, ship 0)")
    parser.add_argument("--rear-magnet", type=float, default=90.0, help="J4 switch angle (degrees)")
    parser.add_argument("--front-magnet", type=float, default=90.0, help="J5 switch angle (degrees)")
    parser.add_argument("--speed", type=float, help="forward command or WASD speed (m/s)")
    parser.add_argument("--yaw-rate", type=float, help="yaw command or WASD turn rate (rad/s)")
    parser.add_argument("--duration", type=float, default=5.0, help="custom command length (seconds)")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--viewer", action="store_true", help="visualize the mission")
    display.add_argument("--wasd", action="store_true", help="drive interactively with W/A/S/D")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be positive and finite")
    if any(value is not None and not math.isfinite(value) for value in (args.speed, args.yaw_rate)):
        parser.error("speed and yaw rate must be finite")
    try:
        robot = PlanarClimber(args.incline, (args.rear_magnet, args.front_magnet), scene=args.scene)
    except ValueError as error:
        parser.error(str(error))
    if args.wasd:
        speed = 0.12 if args.speed is None else abs(args.speed)
        yaw_rate = 0.40 if args.yaw_rate is None else abs(args.yaw_rate)
        try:
            run_wasd(robot, robot.incline, speed, yaw_rate)
        except RuntimeError as error:
            parser.exit(1, f"{error}\n")
        return
    mission = DEMO if args.speed is None and args.yaw_rate is None else (
        ("command", args.speed or 0.0, args.yaw_rate or 0.0, args.duration),
    )
    if args.viewer:
        from mujoco import viewer

        with viewer.launch_passive(robot.model, robot.data) as window:
            with window.lock():
                configure_camera(window.cam, robot, robot.incline)
                window.opt.geomgroup[3] = 0
            run_mission(robot, mission, window)
    else:
        run_mission(robot, mission)


if __name__ == "__main__":
    main()
