"""Geometric references and dynamic rollouts for the ship cabin mission."""

import argparse
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
import math
import time

import mujoco
import numpy as np

from .magwall import (
    ADJACENT_TREAD_FACE,
    ARTICULATIONS,
    FLAT_TRACK_ANGLE,
    ROBOT_COLLISION_GROUP,
    STEEL_GROUP,
    STIFFENER_GROUP,
    SHIP_SCENES,
    TIMESTEP,
    TRACK_FACE_Y,
    TRACKS,
    PlanarClimber,
    configure_camera,
    plane_basis,
    quaternion,
)


@dataclass(frozen=True)
class Stage:
    label: str
    duration: float
    start: np.ndarray
    finish: np.ndarray
    stance: tuple
    magnets: tuple


@dataclass(frozen=True)
class SectionPhase:
    label: str
    duration: float
    reference: Callable[[float], np.ndarray]
    magnets: tuple
    drive_axes: tuple
    required_contact: tuple | None = None
    magnet_ramp: tuple | None = None
    speed_limit: float = .18


@contextmanager
def cantilever_control(robot, *, front_limit=20., rear_free=False):
    """Tune the torque-limited joints for movement on a single supporting group."""
    model = robot.model
    ctrl = robot.pose_ctrl
    gain = model.actuator_gainprm[ctrl, 0]
    bias = model.actuator_biasprm[ctrl, 1:3]
    force_range = model.actuator_forcerange[ctrl]
    kp = [260., 100., 100., 85., 85.] if rear_free else [420., 220., 220., 120., 120.]
    kv = [22., 7., 7., 6., 6.] if rear_free else [25., 10., 10., 7., 7.]
    model.actuator_gainprm[ctrl, 0] = kp
    model.actuator_biasprm[ctrl, 1] = -np.array(kp)
    model.actuator_biasprm[ctrl, 2] = -np.array(kv)
    model.actuator_forcerange[ctrl] = np.array([65., 32., 32., front_limit, front_limit])[:, None] * [-1, 1]
    try:
        yield
    finally:
        model.actuator_gainprm[ctrl, 0] = gain
        model.actuator_biasprm[ctrl, 1:3] = bias
        model.actuator_forcerange[ctrl] = force_range


class CornerClimb:
    """Finite joint and belt commands for a 90-degree inside corner."""

    def __init__(self, robot, corner, forward, normal):
        self.robot = robot
        self.model = robot.model
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = robot.data.qpos
        self.track = [self.model.body(name).id for name in TRACKS]
        self.pose = self.data.qpos[robot.base_qpos:robot.base_qpos + 7]
        self.joints = [int(self.model.joint(name).qposadr[0]) for name in ARTICULATIONS]
        self.rear_face_angle = robot.rear_face_angle
        self.poles = [site for site, _, _ in robot.pads]
        self.corner = corner
        self.forward = forward
        self.normal = normal
        self.frame = np.column_stack((forward, np.cross(normal, forward), normal))

    def load_pose(self, state):
        # State order: distance along the old surface, height from it, body pitch,
        # hinge angle, rear and front track pitches relative to the old surface.
        advance, height, pitch, hinge, rear_pitch, front_pitch = state
        self.pose[:3] = self.corner + advance * self.forward + height * self.normal
        self.pose[3:] = quaternion(
            self.frame @ plane_basis(math.degrees(pitch)) @ self.robot.base_rotation
        )
        rear = FLAT_TRACK_ANGLE + pitch - rear_pitch - self.rear_face_angle
        front = FLAT_TRACK_ANGLE + pitch - hinge - front_pitch
        self.data.qpos[self.joints] = [hinge, rear, rear, front, front]
        mujoco.mj_kinematics(self.model, self.data)

    def against_wall(self, state):
        state = state.copy()
        state[0] = 0.0
        self.load_pose(state)
        front = self.data.site_xpos[self.poles[4:]].mean(axis=0)
        state[0] = (self.corner - front) @ self.forward - 0.0003
        return state

    def reference(self, stage, fraction):
        fraction = fraction**2 * (3 - 2 * fraction)
        state = stage.start + fraction * (stage.finish - stage.start)
        if stage.label == "both surfaces":
            # Raise the front chassis enough for its tread to clear the floor.
            state[3] = math.radians(-12) * max(0.0, 1 - math.degrees(state[2]) / 20)
        if stage.label in ("both surfaces", "transfer rear", "hold wall"):
            state = self.against_wall(state)
        self.load_pose(state)
        return self.data.xpos[self.track].copy(), self.data.qpos[self.joints]

    def stages(self):
        rad = math.radians
        floor = -TRACK_FACE_Y
        flat = np.array([-.57, floor, 0., 0., 0., 0.])
        raised = np.array([-.57, floor, 0., rad(-12), 0., rad(12)])
        vertical = np.array([-.57, floor, 0., rad(-12), 0., math.pi / 2])
        contact = self.against_wall(vertical)
        transfer = np.array([0., floor, rad(75), 0., 0., math.pi / 2])
        standing = np.array([0., floor + .22, math.pi / 2, 0., math.pi / 2, math.pi / 2])
        return (
            Stage("raise hinge", .8, flat, raised, ("floor", None), (90, 0)),
            Stage("turn front treads", 1., raised, vertical, ("floor", None), (90, 0)),
            Stage("reach wall", 1.75, vertical, contact, ("floor", "wall"), (90, 90)),
            Stage("both surfaces", 4., contact, transfer, ("floor", "wall"), (90, 90)),
            Stage("transfer rear", 2.5, transfer, standing, (None, "wall"), (0, 90)),
            Stage("hold wall", 1.5, standing, standing, ("wall", "wall"), (90, 90)),
        )

    def check_geometry(self, stages):
        for stage in stages:
            for fraction in np.linspace(0, 1, round(stage.duration * 100) + 1):
                self.reference(stage, fraction)
                mujoco.mj_forward(self.model, self.data)
                for contact in self.data.contact:
                    first, second = contact.geom
                    if self.robot.steel[first] == self.robot.steel[second]:
                        continue
                    if contact.dist < -.001:
                        other = self.model.geom(second if self.robot.steel[first] else first)
                        steel = self.model.geom(first if self.robot.steel[first] else second)
                        raise RuntimeError(
                            f"{stage.label} intersects {steel.name} at {fraction:.2f} "
                            f"({other.name}, {-contact.dist * 1000:.1f} mm)"
                        )

    def initialize(self, stage):
        self.reference(stage, 0)
        self.set_initial_pose()

    def set_initial_pose(self):
        # Set the start pose once. Subsequent movement comes from MuJoCo dynamics.
        self.robot.data.qpos[:] = self.data.qpos
        self.robot.data.ctrl[self.robot.pose_ctrl] = self.data.qpos[self.joints]
        mujoco.mj_forward(self.model, self.robot.data)

    def run(self, stages, viewer=None):
        robot = self.robot
        directions = {"floor": self.forward, "wall": self.normal}
        start = time.monotonic() - robot.data.time
        for stage in stages:
            if stage.label == "transfer rear" and robot.applied_magnetic_force[1] < 500:
                raise RuntimeError("the front treads did not establish wall support before transfer")
            robot.set_magnets(*stage.magnets)
            count = round(stage.duration / TIMESTEP)
            current, joint_angles = self.reference(stage, 0.)
            for step in range(count):
                if viewer is not None and not viewer.is_running():
                    return False
                next_pos, next_angles = self.reference(stage, (step + 1) / count)
                error = current - robot.data.xpos[self.track]
                velocity = (next_pos - current) / TIMESTEP + 5 * error
                speeds = np.zeros(4)
                for module, support in enumerate(stage.stance):
                    if support is not None:
                        tracks = slice(2 * module, 2 * module + 2)
                        # Use each module's mean rather than fighting small left/right slip.
                        speeds[tracks] = velocity[tracks].mean(axis=0) @ directions[support]
                robot.step_tracks(joint_angles, np.clip(speeds, -.23, .23))
                current, joint_angles = next_pos, next_angles
                if viewer is not None and step % 16 == 0:
                    viewer.sync()
                    time.sleep(max(0.0, start + robot.data.time - time.monotonic()))
            print(f"{stage.label:>17}  root {robot.data.xpos[robot.root].round(3)} m"
                  f"  pull {robot.applied_magnetic_force.round().astype(int)} N", flush=True)
        return True


def contacting_bodies(robot, surfaces):
    return {robot.model.geom_bodyid[geom] for contact in robot.data.contact
            if contact.efc_address >= 0 and any(g in surfaces for g in contact.geom)
            for geom in contact.geom}


def geom_half_extents(model, data, ids, axis):
    directions = data.geom_xmat[ids].reshape(-1, 3, 3)[:, axis]
    sizes = model.geom_size[ids]
    boxes = model.geom_type[ids] == mujoco.mjtGeom.mjGEOM_BOX
    cylinders = directions[~boxes, 2]
    result = np.empty(len(ids))
    result[boxes] = np.einsum("ij,ij->i", np.abs(directions[boxes]), sizes[boxes])
    result[~boxes] = (sizes[~boxes, 0] * np.sqrt(np.maximum(0., 1 - cylinders**2))
                      + sizes[~boxes, 1] * np.abs(cylinders))
    return result


def verify_below_rib(robot, tracks):
    model, data = robot.model, robot.data
    rib = model.geom("cabin_stiffener_1").id
    underside = data.geom_xpos[rib, 2] - geom_half_extents(model, data, [rib], 2)[0]
    treads = np.flatnonzero(np.isin(model.geom_bodyid, tracks) & (model.geom_contype != 0))
    tops = data.geom_xpos[treads, 2] + geom_half_extents(model, data, treads, 2)
    if not bulkhead_support(robot, tracks, [1., 1.]) or np.max(tops) >= underside:
        raise RuntimeError("both banks must grip the near bulkhead below the rib before crossing it")
    return underside - np.max(tops)


def bulkhead_support(robot, tracks, directions):
    panel = central_partition_surfaces(robot.model)
    normal_forces = robot.pole_forces.reshape(2, 4, 3).sum(axis=1)[:, 0]
    return set(tracks) <= contacting_bodies(robot, panel) and np.all(normal_forces * directions > 500)


def verify_stopped(robot, tracked_bodies, surfaces, forward):
    mujoco.mj_forward(robot.model, robot.data)
    bodies = contacting_bodies(robot, surfaces)
    heading = robot.data.xmat[robot.root].reshape(3, 3) @ robot.base_forward
    velocity = robot.data.qvel[robot.base_qpos:robot.base_qpos + 3]
    if not (set(tracked_bodies) <= bodies and heading @ forward > .98 and
            np.linalg.norm(velocity) < .01 and min(robot.applied_magnetic_force) > 500 and
            not any(warning.number for warning in robot.data.warning)):
        raise RuntimeError("expected all four treads to settle on the target steel surface")


def central_partition_surfaces(model):
    return {geom for geom in range(model.ngeom)
            if model.geom(geom).name.startswith(("cabin_bulkhead_", "cabin_opening_"))
            and model.geom(geom).name.endswith("_2")}


def linear_reference(start, finish):
    return lambda fraction: start + fraction * (finish - start)


def polyline_reference(path, load):
    lengths = np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    fractions = lengths / lengths[-1]
    return lambda fraction: load(np.array([np.interp(fraction, fractions, coordinates)
                                           for coordinates in path.T]))


def smooth_path(path, clear):
    """Remove redundant segments and round corners where the swept path is clear."""
    def segment_clear(start, end):
        intervals = max(2, math.ceil(np.linalg.norm(end - start) / .025))
        return all(clear(pose) for pose in np.linspace(start, end, intervals + 1)[1:])

    simplified = [path[0]]
    index = 0
    while index < len(path) - 1:
        for end in range(len(path) - 1, index, -1):
            if segment_clear(path[index], path[end]):
                break
        simplified.append(path[end])
        index = end
    path = np.array(simplified)
    for _ in range(3):
        start, end = path[:-1], path[1:]
        corners = np.stack((.75 * start + .25 * end, .25 * start + .75 * end), axis=1)
        rounded = np.vstack((path[0], corners.reshape(-1, path.shape[1]), path[-1]))
        if not all(segment_clear(start, end) for start, end in zip(rounded[:-1], rounded[1:])):
            break
        path = rounded
    return path


def section_clear(section, pose, penetration=.001):
    section.load_pose(pose)
    hinge = pose[3]
    lower, upper = section.model.joint("J2").range
    if not lower <= hinge <= upper or np.max(np.abs(section.data.qpos[section.joints])) > math.pi:
        return False
    mujoco.mj_forward(section.model, section.data)
    return all(contact.dist >= -penetration for contact in section.data.contact)


def plan_section_path(start, goal, clear, bounds, seed):
    """Connect support-constrained joint poses with collision-checked segments."""
    rng = np.random.default_rng(seed)
    lower, upper = np.array(bounds).T
    trees = [[start], [goal]]
    parents = [[-1], [-1]]
    step = .085

    def extend(tree, sample):
        points = np.asarray(trees[tree])
        parent = np.argmin(np.sum((points - sample)**2, axis=1))
        near = points[parent]
        delta = sample - near
        length = np.linalg.norm(delta)
        if length < 1e-7:
            return parent, True
        candidate = near + delta * min(1., step / length)
        if not clear(candidate) or not clear((near + candidate) / 2):
            return None, False
        trees[tree].append(candidate)
        parents[tree].append(parent)
        return len(trees[tree]) - 1, length <= step

    for iteration in range(8000):
        active = iteration % 2
        other = 1 - active
        target = trees[other][0] if rng.random() < .3 else rng.uniform(lower, upper)
        left, _ = extend(active, target)
        if left is None:
            continue
        for _ in range(70):
            right, reached = extend(other, trees[active][left])
            if right is None:
                break
            if reached:
                branches = []
                ends = (left, right) if active == 0 else (right, left)
                for nodes, predecessors, node in zip(trees, parents, ends):
                    branch = []
                    while node >= 0:
                        branch.append(nodes[node])
                        node = predecessors[node]
                    branches.append(branch)
                return np.array(branches[0][::-1] + branches[1][1:])
    raise RuntimeError("no collision-free path between the supported poses")


def run_section_phases(section, phases, viewer, *, integral_control=False):
    """Follow planned tread centers by driving only groups with assigned support."""
    robot = section.robot
    data = robot.data
    integral = np.zeros(len(section.joints))
    start_clock = time.monotonic() - data.time
    for phase in phases:
        for fraction in np.linspace(0., 1., 251):
            if not section_clear(section, phase.reference(fraction)):
                raise RuntimeError(f"{phase.label} is obstructed at {fraction:.2f} of its planned path")
        robot.set_magnets(*phase.magnets)
        steps = round(phase.duration / TIMESTEP)
        section.load_pose(phase.reference(0.))
        target = section.data.xpos[section.track].copy()
        joints = section.data.qpos[section.joints]
        for index in range(steps):
            if viewer is not None and not viewer.is_running():
                return False
            fraction = index / steps
            next_fraction = (index + 1) / steps
            next_blend = next_fraction**2 * (3 - 2 * next_fraction)
            section.load_pose(phase.reference(next_blend))
            next_target = section.data.xpos[section.track]
            velocity = (next_target - target) / TIMESTEP + 5 * (target - data.xpos[section.track])
            speeds = np.zeros(4)
            for group, axis in enumerate(phase.drive_axes):
                if axis:
                    tracks = slice(2 * group, 2 * group + 2)
                    speeds[tracks] = np.sign(axis) * velocity[tracks, abs(axis) - 1].mean()
            if integral_control:
                integral += 4 * TIMESTEP * (joints - data.qpos[section.joints])
                np.clip(integral, -.36, .36, out=integral)
            if phase.magnet_ramp is not None:
                group, points, angles = phase.magnet_ramp
                targets = list(phase.magnets)
                targets[group] = np.interp(fraction, points, angles)
                robot.set_magnets(*targets)
            robot.step_tracks(joints + integral, np.clip(speeds, -phase.speed_limit, phase.speed_limit))
            target, joints = next_target, section.data.qpos[section.joints]
            deepest = min(data.contact, key=lambda contact: contact.dist, default=None)
            if deepest is not None and deepest.dist < -.002:
                bodies = [section.model.geom(geom).name for geom in deepest.geom]
                raise RuntimeError(f"{phase.label} contact {bodies} penetrated "
                                   f"{-1000 * deepest.dist:.1f} mm at {index * TIMESTEP:.3f} s")
            if viewer is not None and index % 16 == 0:
                viewer.sync()
                time.sleep(max(0.0, start_clock + data.time - time.monotonic()))
        mujoco.mj_forward(section.model, data)
        if phase.required_contact is not None:
            group, surfaces = phase.required_contact
            tracks = section.track[2 * group:2 * group + 2]
            if (not set(tracks) <= contacting_bodies(robot, surfaces)
                    or robot.applied_magnetic_force[group] < 500):
                raise RuntimeError(f"{phase.label} ended before both treads acquired support")
        if any(warning.number for warning in data.warning):
            raise RuntimeError(f"MuJoCo reported an instability during {phase.label}")
        print(f"{phase.label:>23}  root {data.xpos[robot.root].round(3)} m"
              f"  pull {robot.applied_magnetic_force.round().astype(int)} N", flush=True)
    return True


def direct_ascent(section):
    """Establish support on all four treads below the rib."""
    floor = -TRACK_FACE_Y
    panel = central_partition_surfaces(section.model)
    upright = math.pi / 2
    front_z = .397
    wall_hinge = math.radians(45)
    wall_pitch = upright + wall_hinge / 2

    def hold_front(configuration):
        pitch, hinge, rear_pitch = configuration
        pose = np.array([0., 0., pitch, hinge, rear_pitch, upright])
        section.load_pose(pose)
        center = section.data.xpos[section.track[2]]
        pose[:2] = [section.corner[0] + TRACK_FACE_Y - .0003 - center[0], front_z - center[2]]
        return pose

    floor_hinge = math.radians(-12)
    section.load_pose([0., 0., 0., floor_hinge, 0., 0.])
    link = section.data.xpos[section.track[2]] - section.data.xpos[section.track[0]]
    pitch = math.asin((front_z - floor) / np.linalg.norm(link)) - math.atan2(link[2], link[0])
    rear_on_floor = np.array([pitch, floor_hinge, 0.])
    start = np.array([-.545, floor, 0., 0., 0., 0.])
    raised = np.array([start[0], floor, pitch, floor_hinge, 0., upright])

    def lift_front(fraction):
        pose = start + fraction * (raised - start)
        pivot = np.clip((fraction - .37) / .63, 0., 1.)
        pose[5] = upright * pivot**2 * (3 - 2 * pivot)
        return pose

    front_on_wall = hold_front(rear_on_floor)
    front_on_wall[0] += .00065
    both_on_wall = np.array([wall_pitch, wall_hinge, upright])
    def clear(config):
        return section_clear(section, hold_front(config), .00045)

    floor_to_wall = plan_section_path(rear_on_floor, both_on_wall, clear,
                                     [[.45, 2.35], [-.23, 1.002], [-.15, 1.9]], 123)
    floor_to_wall = smooth_path(floor_to_wall, clear)
    wall_pose = hold_front(both_on_wall)
    return (
        SectionPhase("lift front toward wall", 1.85, lift_front, (90, 0), (1, 0)),
        SectionPhase("approach below rib", 1.95, linear_reference(raised, front_on_wall),
                     (90, 25), (1, 3), speed_limit=.24),
        SectionPhase("seat front below rib", .85, lambda _: front_on_wall, (90, 25), (1, 3),
                     (1, panel), (1, (0., .10, .86), (25., 25., 90.))),
        SectionPhase("raise rear to bulkhead", 2.8, polyline_reference(floor_to_wall, hold_front),
                     (0, 90), (0, 3), magnet_ramp=(0, (.70, 1.), (0., 90.))),
        SectionPhase("seat both below rib", .65, lambda _: wall_pose, (90, 90), (3, 3),
                     (0, panel)),
    ), np.array([wall_pitch, wall_hinge, upright, wall_pose[1] * 6])


def old_corner_ascent(section):
    """Stand on the rear treads, approach the corner, and land the rear frame."""
    robot, model, data = section.robot, section.model, section.data
    frame = np.flatnonzero((model.geom_bodyid == robot.root) & (model.geom_contype != 0))
    rear = np.flatnonzero(np.isin(model.geom_bodyid, section.track[:2]) & (model.geom_contype != 0))
    floor = -TRACK_FACE_Y
    upright = math.pi / 2

    def frame_depth(pitch):
        section.load_pose([0., 0., pitch, 0., 0., upright])
        return -min(data.geom_xpos[frame, 2] - geom_half_extents(model, data, frame, 2))

    def resting_pitch(height):
        lower, upper = np.deg2rad([110., 140.])
        for _ in range(24):
            middle = (lower + upper) / 2
            if frame_depth(middle) < height:
                lower = middle
            else:
                upper = middle
        return (lower + upper) / 2

    def swing_pose(fraction):
        # A triangular tread reaches the adjacent wall-facing side after a
        # clockwise 30-degree rotation from the floor-facing side.
        rear_pitch = -math.pi / 6 * fraction
        section.load_pose([0., 0., upright, 0., rear_pitch, upright])
        height = -min(data.geom_xpos[rear, 2] - geom_half_extents(model, data, rear, 2))
        extent = max(data.geom_xpos[rear, 0] + geom_half_extents(model, data, rear, 0))
        advance = section.corner[0] - extent - .0003
        return np.array([advance, height, resting_pitch(height), math.radians(15), rear_pitch, upright])

    swing = np.array([swing_pose(fraction) for fraction in np.linspace(0., 1., 201)])
    flat = np.array([-.545, floor, 0., 0., 0., 0.])
    standing = np.array([flat[0], floor, math.radians(109), math.radians(15), 0., upright])
    corner = standing.copy()
    corner[0] = swing[0, 0]

    def lift(fraction):
        pose = flat + fraction * (standing - flat)
        pose[5] = upright * max(0., (fraction - .33) / .67)
        return pose

    phases = (
        SectionPhase("stand on rear group", 2.4, lift, (90, 0), (1, 0)),
        SectionPhase("drive rear to corner", 3., linear_reference(standing, corner),
                     (90, 0), (1, 0), (0, {robot.wall}), speed_limit=.23),
        SectionPhase("lower frame onto floor", 1.1, linear_reference(corner, swing[0]), (90, 0), (1, 0)),
        SectionPhase("hold frame on floor", .55, lambda _: swing[0], (90, 0), (1, 0)),
    )
    return phases, swing


def turn_rear_at_corner(section, path, viewer):
    """Use the rear frame and rolling treads to transfer from floor to wall."""
    robot, data, model = section.robot, section.robot.data, section.model
    mujoco.mj_forward(model, data)
    floor_bodies = contacting_bodies(robot, {robot.wall})
    panel = central_partition_surfaces(model)
    frame_load = 0.
    force = np.zeros(6)
    for index, contact in enumerate(data.contact):
        if robot.wall in contact.geom and robot.root in model.geom_bodyid[contact.geom]:
            mujoco.mj_contactForce(model, data, index, force)
            frame_load += force[0]
    if (not set(section.track[:2]) <= floor_bodies or robot.applied_magnetic_force[0] < 500
            or robot.root not in floor_bodies or frame_load <= 1.):
        raise RuntimeError("the rear frame and treads did not establish floor support")
    print(f"Rear frame support verified: normal contact load {frame_load:.1f} N.", flush=True)

    def reference(fraction):
        pose = np.array([np.interp(fraction, fractions, axis) for axis in path.T])
        pose[3] += math.radians(8) * fraction
        return pose

    fractions = np.linspace(0., 1., len(path))
    for fraction in fractions:
        if not section_clear(section, reference(fraction)):
            raise RuntimeError("the rear corner swing reference intersects the cabin")
    for fraction in np.linspace(0., 1., 101):
        pose = reference(1.)
        pose[2] -= math.radians(13) * fraction
        pose[3] -= math.radians(30) * fraction
        if not section_clear(section, pose):
            raise RuntimeError("the rear frame cannot move off the floor at the corner")
    duration = 2.8
    robot.rear_corner_face = True
    integral = np.zeros(len(section.joints))
    start_clock = time.monotonic() - data.time
    contact_time = None
    lean_start = None
    rear_tracks = set(section.track[:2])
    for step in range(round((duration + 4.) / TIMESTEP)):
        if viewer is not None and not viewer.is_running():
            return False
        t = step * TIMESTEP
        fraction = min(1., t / duration)
        following = min(1., (t + TIMESTEP) / duration)
        blend = fraction**2 * (3 - 2 * fraction)
        next_blend = following**2 * (3 - 2 * following)
        pose, next_pose = reference(blend), reference(next_blend)
        # After the turn, lean the frame forward and unfold the front linkage.
        # This unloads the frame as the rear tread seats against the bulkhead.
        lean = 0. if lean_start is None else np.clip(t - lean_start, 0., 1.)
        pose[2] -= math.radians(13) * lean
        pose[3] -= math.radians(30) * lean
        section.load_pose(pose)
        joints = section.data.qpos[section.joints].copy()
        heading = data.xmat[robot.root].reshape(3, 3) @ robot.base_forward
        pitch = math.atan2(heading[2], heading[0])
        actual = data.xpos[section.track[0]]
        advance = actual[0] - section.corner[0]
        rear_pitch = FLAT_TRACK_ANGLE + pitch - data.qpos[section.joints[1]]
        joints[1:3] += np.clip(.8 * (pose[2] - pitch), -.25, .25)
        speed = ((next_pose[0] - pose[0]) / TIMESTEP + 9 * (pose[0] - advance)
                 + .1 * (next_pose[4] - pose[4]) / TIMESTEP)
        if rear_pitch < -.42 and advance > -.087:
            speed = (next_pose[1] - pose[1]) / TIMESTEP + 5 * (pose[1] - actual[2])
        angle = np.interp(blend, [0., .15, .55, 1.], [90., 40., 40., 45.])
        angle = max(angle, np.interp(-rear_pitch, [.07, .16], [40., 90.]))
        if robot.rear_corner_face and rear_pitch < -.45 and advance > -.09:
            robot.rear_corner_face = False
            robot.select_rear_face(ADJACENT_TREAD_FACE)
        if t >= duration and rear_pitch < -.40 and advance > -.11:
            if contact_time is None:
                angle = 75.
                if advance > -.10:
                    speed = min(speed, .10)
                if rear_tracks <= contacting_bodies(robot, panel):
                    contact_time = t
            if contact_time is not None:
                angle = np.interp(t - contact_time, [0., .65], [75., 90.])
                if (lean_start is None and angle >= 89. and robot.pole_forces[:4, 0].sum() > 500
                        and rear_tracks <= contacting_bodies(robot, panel)):
                    lean_start = t + .15
                    print(f"Rear treads seated on the vertical face at {data.time:.2f} s.", flush=True)
        robot.set_magnets(angle, 0.)
        integral += 4 * TIMESTEP * (joints - data.qpos[section.joints])
        np.clip(integral, -.18, .18, out=integral)
        robot.step_tracks(joints + integral, [speed, speed, 0., 0.])
        deepest = min(data.contact, key=lambda contact: contact.dist, default=None)
        if deepest is not None and deepest.dist < -.002:
            names = [model.geom(geom).name for geom in deepest.geom]
            raise RuntimeError(f"rear corner transfer contact {names} penetrated "
                               f"{-1000 * deepest.dist:.1f} mm at {t:.3f} s")
        if viewer is not None and step % 16 == 0:
            viewer.sync()
            time.sleep(max(0., start_clock + data.time - time.monotonic()))
        if lean_start is not None and t >= lean_start + 1.8:
            break

    mujoco.mj_forward(model, data)
    rear_pull = robot.pole_forces[:4, 0].sum()
    if (lean_start is None or lean < 1. or not rear_tracks <= contacting_bodies(robot, panel)
            or rear_pull < 500 or any(warning.number for warning in data.warning)):
        raise RuntimeError("the rear treads did not acquire the vertical bulkhead")
    print(f"Rear corner transfer verified: pull {rear_pull:.0f} N at {data.time:.2f} s.", flush=True)
    return True


def old_wall_start():
    return np.array([math.radians(116), math.radians(-7), math.pi / 2, .1115 * 6])


def low_aperture_phases(section):
    """Plan the low opening with floor support on alternating tread groups."""
    robot, data, model = section.robot, section.data, section.model
    floor = -TRACK_FACE_Y
    upright = math.pi / 2
    panel = central_partition_surfaces(model)
    rib = model.geom("cabin_stiffener_1").id
    proxy = np.flatnonzero((model.geom_bodyid != 0) & (model.geom_contype != 0))
    obstacles = [*sorted(panel), rib]

    def separated(geoms, margin):
        for geom in geoms:
            radii = model.geom_rbound[proxy] + model.geom_rbound[geom]
            nearby = np.linalg.norm(data.geom_xpos[proxy] - data.geom_xpos[geom], axis=1) < radii + margin
            if any(mujoco.mj_geomDistance(model, data, int(geom), int(other), margin, None) < margin
                   for other in proxy[nearby]):
                return False
        return True

    def rear_floor(config):
        pitch, hinge, front_pitch, advance = config
        return np.array([advance / 6, floor, pitch, hinge, 0., front_pitch])

    def front_floor(config):
        pitch, hinge, rear_pitch, advance = config
        pose = np.array([0., 0., pitch, hinge, rear_pitch, 0.])
        section.load_pose(pose)
        center = data.xpos[section.track[2]]
        pose[:2] = [section.corner[0] + advance / 6 - center[0], floor - center[2]]
        return pose

    def clear_entry(config):
        return section_clear(section, rear_floor(config), .00045) and separated([rib], .005)

    def clear_rear(config):
        return section_clear(section, front_floor(config), .0004) and separated(obstacles, .008)

    hinge = math.radians(-12)
    section.load_pose([0., 0., 0., hinge, 0., 0.])
    span = data.xpos[section.track[2]] - data.xpos[section.track[0]]

    def front_height(height, advance, front_pitch):
        pitch = math.asin((height - floor) / np.linalg.norm(span)) - math.atan2(span[2], span[0])
        section.load_pose([0., floor, pitch, hinge, 0., front_pitch])
        x = section.corner[0] + advance - data.xpos[section.track[2], 0]
        return np.array([pitch, hinge, front_pitch, x * 6])

    front_grip = front_height(.250, TRACK_FACE_Y - .0003, upright)
    far_floor = front_height(floor, .154, 0.)
    if not clear_entry(front_grip) or not clear_entry(far_floor):
        raise RuntimeError("the near grip or far-floor reference intersects the low bulkhead")
    entry_path = plan_section_path(front_grip, far_floor, clear_entry,
                                   [[-.2, 1.8], [-.23, 1.002], [-2.8, 2.7], [-.55 * 6, -.12 * 6]],
                                   233)
    entry_path = smooth_path(entry_path, clear_entry)
    start = rear_floor(front_grip)
    raised = start.copy()
    raised[0] = -.66
    flat = np.array([raised[0], floor, 0., 0., 0., 0.])

    def lift(fraction):
        pose = flat + fraction * (raised - flat)
        pivot = np.clip((fraction - .37) / .63, 0., 1.)
        pose[5] = upright * pivot**2 * (3 - 2 * pivot)
        return pose

    end = rear_floor(far_floor)
    fold_start = np.array([end[2], end[3], 0., .154 * 6])
    folded = np.array([math.radians(9), math.radians(18), 0., .145 * 6])
    # Lift the rear bank higher before translation to reserve tracking clearance
    # at the curved lower lip, including the outer edges of both treads.
    raised_rear = np.array([-1.058, -.2, -.721, .154 * 6])
    across = raised_rear.copy()
    across[-1] = .68 * 6
    goal = np.array([0., 0., 0., across[-1]])
    for first, second in zip((folded, raised_rear, across), (raised_rear, across, goal)):
        if not all(clear_rear(first + f * (second - first)) for f in np.linspace(0., 1., 101)):
            raise RuntimeError("the raised rear group does not clear the low opening")

    ramp, angles = (0., .32, .46, .8), (0., 25., 25., 90.)
    ascent = (
        SectionPhase("lift front over low rib", 2., lift, (90, 0), (1, 0)),
        SectionPhase("approach above low rib", 1.8, linear_reference(raised, start), (90, 25), (1, 3)),
        SectionPhase("seat front above rib", .9, lambda _: start, (90, 25), (1, 3),
                     (1, panel), (1, (0., .15, .9), (25., 25., 90.))),
    )
    traverse = (
        SectionPhase("front crosses low aperture", 7.2, polyline_reference(entry_path, rear_floor),
                     (90, 0), (1, 0)),
        SectionPhase("seat front on next floor", 1.45, lambda _: end, (90, 0), (1, 1),
                     (1, {robot.wall}), (1, ramp, angles)),
        SectionPhase("fold chassis in opening", 1.8,
                     lambda fraction: front_floor(fold_start + fraction * (folded - fold_start)),
                     (90, 90), (1, 1), (1, {robot.wall})),
    )
    extraction = (
        SectionPhase("lift rear above rib", 2.8, polyline_reference(np.array([folded, raised_rear]), front_floor),
                     (0, 90), (0, 1)),
        SectionPhase("drive front with rear raised", 3.5, polyline_reference(np.array([raised_rear, across]), front_floor),
                     (0, 90), (0, 1)),
        SectionPhase("lower rear to floor", 2.8, polyline_reference(np.array([across, goal]), front_floor),
                     (0, 90), (0, 1)),
        SectionPhase("settle rear on next floor", 1.45, lambda _: front_floor(goal), (0, 90), (1, 1),
                     (0, {robot.wall}), (0, ramp, angles)),
    )
    return ascent, traverse, extraction


def run_low_aperture(section, stage, viewer, *, probe=False):
    robot, data, model = section.robot, section.robot.data, section.model
    ascent, traverse, extraction = low_aperture_phases(section)
    section.load_pose(ascent[-1].reference(1.) if probe else ascent[0].reference(0.))
    section.set_initial_pose()

    # Reset the joint-error integral at the different floor support transfers.
    for phase in (() if probe else ascent):
        with cantilever_control(robot, front_limit=32.):
            if not run_section_phases(section, [phase], viewer, integral_control=True):
                return False
    if not probe:
        rib = model.geom("cabin_stiffener_1").id
        top = data.geom_xpos[rib, 2] + geom_half_extents(model, data, [rib], 2)[0]
        front = np.flatnonzero(np.isin(model.geom_bodyid, section.track[2:]) & (model.geom_contype != 0))
        bottom = min(data.geom_xpos[front, 2] - geom_half_extents(model, data, front, 2))
        if (bottom <= top or robot.pole_forces[4:, 0].sum() < 500
                or robot.applied_magnetic_force[0] < 500
                or not set(section.track[:2]) <= contacting_bodies(robot, {robot.wall})):
            raise RuntimeError("front treads did not acquire the steel above the low rib with rear floor support")
        print(f"Front grip verified: tread envelope {(bottom-top)*1000:.1f} mm above the rib.", flush=True)
    if stage == "bulkhead":
        return True
    for phases, rear_free in ((traverse, False), (extraction, True)):
        for phase in phases:
            with cantilever_control(robot, front_limit=32., rear_free=rear_free):
                if not run_section_phases(section, [phase], viewer, integral_control=True):
                    return False

    verify_stopped(robot, section.track, {robot.wall}, np.array([1., 0., 0.]))
    far = model.geom("cabin_bulkhead_right_2").pos[0] + model.geom("cabin_bulkhead_right_2").size[2]
    proxy = np.flatnonzero((model.geom_bodyid != 0) & (model.geom_contype != 0))
    clearance = min(data.geom_xpos[proxy, 0] - geom_half_extents(model, data, proxy, 0)) - far
    if clearance < .1:
        raise RuntimeError("the finished floor position does not clear the bulkhead")
    print(f"Mission complete: four treads stopped on the next compartment floor at "
          f"{data.xpos[robot.root].round(3)} m after {data.time:.1f} s.", flush=True)
    return True


def lower_to_floor(exit_motion, viewer):
    robot = exit_motion.robot
    face_x = exit_motion.face_x
    y, height = robot.data.xpos[robot.root, 1:]
    section = CornerClimb(robot, np.array([face_x, y, 0.]), np.array([1., 0., 0.]),
                          np.array([0., 0., 1.]))
    floor = -TRACK_FACE_Y + .0003
    down = -math.pi / 2
    hinge = math.radians(48)
    parked = np.array([floor, height, math.radians(-66), hinge, down, down])
    lean = parked.copy()
    lean[2] = math.radians(-48)
    front_flat = lean.copy()
    front_flat[5] = 0.

    departure_pitch = -30 if robot.scene == "ship-old" else -15

    def dual(fraction):
        pitch = math.radians(-48 + (departure_pitch + 48) * fraction)
        pose = np.array([floor, 0., pitch, hinge * (1 - fraction), down, 0.])
        section.load_pose(pose)
        pose[1] = floor - section.data.xpos[section.track[2], 2]
        return pose

    section.load_pose(dual(1.))
    front_x = section.data.xpos[section.track[2], 0]

    def release(fraction):
        pose = np.array([0., 0., math.radians(departure_pitch * (1 - fraction)), 0., down * (1 - fraction), 0.])
        section.load_pose(pose)
        center = section.data.xpos[section.track[2]]
        advance = .18 * fraction
        if robot.scene == "ship-old":
            # Pull clear of the far face early while the adjacent rear tread turns.
            advance += .05 * fraction + .045 * math.sin(math.pi * fraction)
        pose[:2] = [front_x + advance - center[0], floor - center[2]]
        return pose

    ramp_points = (0., .32, .46, .75)
    ramp_angles = (0., 25., 25., 90.)
    phases = (
        SectionPhase("set on far face", .4, lambda _: parked, (90, 90), (-3, -3)),
        SectionPhase("move front off wall", 1., linear_reference(parked, lean), (90, 0), (-3, 0)),
        SectionPhase("turn front to floor", 1., linear_reference(lean, front_flat), (90, 0), (-3, 0)),
        SectionPhase("reach far floor", 1.65, linear_reference(front_flat, dual(0)), (90, 0), (-3, 1)),
        SectionPhase("seat front on floor", 1.45, lambda _: dual(0), (90, 0), (-3, 1),
                     (1, {robot.wall}), (1, ramp_points, ramp_angles)),
        SectionPhase("lower rear along wall", 1.75, dual, (90, 90), (-3, 1), (1, {robot.wall})),
        SectionPhase("transfer rear to floor", 1.4, release, (0, 90), (0, 1)),
        SectionPhase("park on far floor", 1.5, lambda _: release(1.), (0, 90), (1, 1),
                     (0, {robot.wall}), (0, ramp_points, ramp_angles)),
    )
    if not run_section_phases(section, phases, viewer):
        return False
    verify_stopped(robot, section.track, {robot.wall}, np.array([1., 0., 0.]))
    if exit_motion.clearance(robot.data) < .1:
        raise RuntimeError("the finished floor position does not clear the bulkhead")
    print(f"Mission complete: four treads stopped on the next compartment floor at "
          f"{robot.data.xpos[robot.root].round(3)} m after {robot.data.time:.1f} s.", flush=True)
    return True


def aperture_handoff(robot):
    """Find a two-sided support posture at the lower lip of the central opening."""
    model = robot.model
    partition = model.geom("cabin_bulkhead_right_2")
    thickness = 2 * partition.size[2]
    near = partition.pos[0] - thickness / 2
    section = CornerClimb(robot, np.array([near, 0., 0.]), np.array([1., 0., 0.]),
                          np.array([0., 0., 1.]))
    data = section.data
    track = section.track
    gap = .0003
    required_span = thickness - 2 * TRACK_FACE_Y + 2 * gap
    faces = np.array([[1., 0., 0.], [-1., 0., 0.]])
    geom = np.empty(1, dtype=np.int32)
    # The rear treads face +X and the front treads face -X, one bank on each
    # side of the bulkhead. For a given hinge angle, solve the pitch exactly.
    if robot.scene == "ship-old":
        hinges = [37., 40., 45., 50., 55.]
        heights = np.arange(.203, .265, .004)
    else:
        hinges = [48., 45., 50., 40., 37.]
        heights = np.arange(.416, .46, .004)
    for hinge in np.deg2rad(hinges):
        section.load_pose([0., 0., 0., hinge, 0., 0.])
        span = data.xpos[track[2]] - data.xpos[track[0]]
        if np.linalg.norm(span) < required_span:
            continue
        pitch = math.acos(required_span / np.linalg.norm(span)) - math.atan2(span[2], span[0])
        for height in heights:
            section.load_pose([TRACK_FACE_Y - gap, height, pitch, hinge, math.pi / 2, -math.pi / 2])
            mujoco.mj_forward(model, data)
            if any(contact.dist < -.0005 for contact in data.contact):
                continue
            hits = []
            for module, face in enumerate(faces):
                for pole in section.poles[4 * module:4 * module + 4]:
                    position = data.site_xpos[pole]
                    distance = mujoco.mj_ray(model, data, position, face, robot.raycast.group,
                                              True, -1, geom)
                    hits.append(0 <= distance <= 2 * gap)
            if all(hits):
                return data.qpos.copy(), data.qpos[section.joints]
    raise RuntimeError("no collision-free, two-sided magnetic support pose at the central opening")


def eased_path_time(time, duration):
    # Accelerate and decelerate continuously over the first and last quarter second.
    ramp = .25
    elapsed = min(duration, max(0., time))
    edge = min(elapsed, duration - elapsed)
    correction = max(0., ramp - edge)**2 / (2 * ramp)
    progress = elapsed - ramp / 2
    progress += correction if elapsed <= duration / 2 else -correction
    return progress * duration / (duration - ramp)


class ApertureMotion:
    """Plan part of the aperture traverse with one group anchored to the bulkhead."""

    def __init__(self, robot, handoff, *, entry=False):
        self.robot = robot
        self.model = robot.model
        bulkhead = self.model.geom("cabin_bulkhead_right_2")
        self.entry = entry
        self.side = -1 if entry else 1
        self.face_x = bulkhead.pos[0] + self.side * bulkhead.size[2]
        self.section = CornerClimb(robot, np.zeros(3), np.array([1., 0., 0.]),
                                   np.array([0., 0., 1.]))
        data = self.section.data
        data.qpos[:] = handoff
        mujoco.mj_kinematics(self.model, data)
        self.anchor_tracks = self.section.track[:2] if entry else self.section.track[2:]
        self.anchor = self.anchor_tracks[0]
        self.anchor_center = data.xpos[self.anchor].copy()
        heading = data.xmat[robot.root].reshape(3, 3) @ robot.base_forward
        pitch = math.atan2(heading[2], heading[0])
        hinge = data.qpos[self.section.joints[0]]
        self.initial = np.array([pitch, hinge, self.side * math.pi / 2, self.anchor_center[2] * 6])
        self.proxy = np.flatnonzero((self.model.geom_bodyid != 0) & (self.model.geom_contype != 0))
        self.rib = self.model.geom("cabin_stiffener_2" if robot.scene == "ship-old" else "cabin_stiffener_1").id
        self.free_proxy = ~np.isin(self.model.geom_bodyid[self.proxy], self.anchor_tracks)
        types = self.model.geom_type[self.proxy]
        if not np.all(np.isin(types, (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER))):
            raise ValueError("aperture envelope is defined for box and cylinder collision proxies")

    def clearance(self, data, include_anchor=True):
        half_extent = geom_half_extents(self.model, data, self.proxy, 0)
        extent = self.side * (data.geom_xpos[self.proxy, 0] - self.face_x) - half_extent
        return np.min(extent if include_anchor else extent[self.free_proxy])

    def load(self, configuration):
        pitch, hinge, free_pitch, scaled_height = configuration
        rear = math.pi / 2 if self.entry else free_pitch
        front = free_pitch if self.entry else -math.pi / 2
        self.section.load_pose([0., 0., pitch, hinge, rear, front])
        shift = self.anchor_center - self.section.data.xpos[self.anchor]
        shift[2] += scaled_height / 6 - self.anchor_center[2]
        self.section.pose[:3] += shift

    def clear(self, configuration, penetration=.00065):
        self.load(configuration)
        data = self.section.data
        hinge, *pivots = data.qpos[self.section.joints]
        lower, upper = self.model.joint("J2").range
        if not lower <= hinge <= upper or np.any(np.abs(pivots) > math.pi):
            return False
        mujoco.mj_forward(self.model, data)
        if any(contact.dist < -penetration for contact in data.contact):
            return False
        # Reserve separation from the rib for tracking error while the free
        # treads and chassis rotate. Its surfaces provide no magnetic support.
        clearance = .006
        radius = self.model.geom_rbound[self.proxy] + self.model.geom_rbound[self.rib]
        centers = data.geom_xpos[self.proxy] - data.geom_xpos[self.rib]
        nearby = np.linalg.norm(centers, axis=1) < radius + clearance
        return all(mujoco.mj_geomDistance(self.model, data, self.rib, int(geom), clearance, None)
                   >= clearance for geom in self.proxy[nearby])

    def plan(self, wall_start=None):
        if not self.clear(self.initial):
            raise RuntimeError("the starting handoff pose is obstructed")
        if self.entry:
            if wall_start is None:
                wall = CornerClimb(self.robot, np.array([self.face_x, 0., 0.]),
                                   np.array([1., 0., 0.]), np.array([0., 0., 1.]))
                _, wall_start = direct_ascent(wall)
            return self.plan_entry(wall_start)
        # Configuration coordinates are pitch, hinge, free track angle, and the
        # height of the group that remains in contact, scaled relative to angles.
        bounds = [[-1.85, 1.7], [-.23, 1.002], [-3.13, 3.13], [.24 * 6, .80 * 6]]
        goal_pitch, goal_spread, bias, seed = -math.pi / 2, (-.3, .3), .25, 123
        bounds = np.array(bounds)
        rng = np.random.default_rng(seed)
        nodes, parents = [self.initial], [-1]
        for _ in range(4000):
            goal_sample = rng.random() < bias
            sample = rng.uniform(bounds[:, 0], bounds[:, 1])
            if goal_sample:
                sample[[0, 2]] = [goal_pitch + rng.uniform(*goal_spread), -self.side * math.pi / 2]
            parent = np.argmin(np.sum((np.asarray(nodes) - sample)**2, axis=1))
            origin = nodes[parent]
            direction = sample - origin
            candidate = origin + direction * min(1, .15 / np.linalg.norm(direction))
            if not self.clear((candidate + origin) / 2) or not self.clear(candidate):
                continue
            nodes.append(candidate)
            parents.append(parent)
            if (self.clearance(self.section.data) >= -.0002 and
                    self.clearance(self.section.data, include_anchor=False) >= .024):
                path, node = [], len(nodes) - 1
                while node >= 0:
                    path.append(nodes[node])
                    node = parents[node]
                return smooth_path(np.array(path[::-1]), self.clear)
        raise RuntimeError("aperture search did not find clearance past the bulkhead")

    def plan_entry(self, wall_start):
        if self.robot.scene == "ship-old":
            path = plan_section_path(wall_start, self.initial, lambda config: self.clear(config, .00045),
                                     [[.45, 2.40], [-.23, 1.002], [-2.4, 2.95], [.1115 * 6, .26 * 6]],
                                     233)
            return smooth_path(path, self.clear)
        # Raise the free track through the wide part of the hole before
        # bringing it down to the opposite face for the support handoff.
        section = self.section
        partition = self.model.geom("cabin_bulkhead_right_2")
        span_x = 2 * partition.size[2] - 2 * TRACK_FACE_Y + .0006
        bridge = []
        for fraction in np.linspace(0., 1., 45):
            hinge = self.initial[1] + fraction * (-.223 - self.initial[1])
            section.load_pose([0., 0., 0., hinge, 0., 0.])
            span = section.data.xpos[section.track[2]] - section.data.xpos[section.track[0]]
            pitch = math.acos(span_x / np.linalg.norm(span)) - math.atan2(span[2], span[0])
            height = np.interp(fraction, [0., .25, 1.], [self.initial[3], .455 * 6, .455 * 6])
            config = np.array([pitch, hinge, -math.pi / 2, height])
            if not self.clear(config):
                raise RuntimeError("the front treads cannot descend to the far-face handoff")
            bridge.append(config)

        path = plan_section_path(wall_start, bridge[-1], lambda config: self.clear(config, .00045),
                                 [[.75, 2.75], [-.228, 1.002], [-1.75, 2.95], [.14 * 6, .463 * 6]],
                                 233)
        return smooth_path(np.vstack((path, bridge[-2::-1])), self.clear)

    def run(self, path, viewer=None):
        with cantilever_control(self.robot, rear_free=not self.entry):
            return self.rollout(path, viewer)

    def step_anchored(self, config, next_height, integral=None):
        self.load(config)
        height = config[-1] / 6
        data = self.robot.data
        speed = (next_height - height) / TIMESTEP + 5 * (height - data.xpos[self.anchor, 2])
        joints = self.section.data.qpos[self.section.joints]
        if integral is not None:
            integral += 4 * TIMESTEP * (joints - data.qpos[self.section.joints])
            np.clip(integral, -.36, .36, out=integral)
            joints += integral
        speeds = [speed, speed, 0., 0.] if self.entry else [0., 0., -speed, -speed]
        self.robot.step_tracks(joints, speeds)

    def rollout(self, path, viewer):
        robot = self.robot
        data = robot.data
        duration = 7.8 if self.entry else 6.9
        times = np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
        times *= duration / times[-1]
        robot.set_magnets(*((90, 0) if self.entry else (0, 90)))
        integral = np.zeros(len(self.section.joints))
        settling = 1.2 if self.entry else 1.70
        wait = .20 if self.entry else .16
        label = "front insertion" if self.entry else "rear extraction"
        start_clock = time.monotonic() - data.time
        for step in range(round((duration + settling) / TIMESTEP)):
            if viewer is not None and not viewer.is_running():
                return False
            t = step * TIMESTEP - wait
            if self.entry:
                front_angle = np.interp(t, [duration - .5, duration + .5], [0., 90.])
                robot.set_magnets(90, front_angle)
            elapsed = eased_path_time(t, duration)
            next_elapsed = eased_path_time(t + TIMESTEP, duration)
            config = np.array([np.interp(elapsed, times, axis) for axis in path.T])
            next_height = np.interp(next_elapsed, times, path[:, -1]) / 6
            self.step_anchored(config, next_height, integral)
            if min((contact.dist for contact in data.contact), default=0.) < -.002:
                raise RuntimeError(f"{label} hit an obstacle at {t:.2f} s")
            if viewer is not None and step % 16 == 0:
                viewer.sync()
                time.sleep(max(0.0, start_clock + data.time - time.monotonic()))
        mujoco.mj_forward(self.model, data)
        if np.linalg.norm(data.qvel[:3]) > .01 or any(warning.number for warning in data.warning):
            raise RuntimeError(f"{label} did not settle")
        if self.entry:
            if not bulkhead_support(robot, self.section.track, [1., -1.]):
                raise RuntimeError("front insertion did not establish support on both bulkhead faces")
            print("Front insertion verified: both banks support the handoff.", flush=True)
        else:
            clearance = self.clearance(data)
            if clearance < -.001 or robot.applied_magnetic_force[1] < 500:
                raise RuntimeError(f"rear extraction stopped with clearance {clearance:.4f} m")
            print(f"Rear extraction verified: entire robot past the panel at X = {self.face_x:.3f} m.",
                  flush=True)
        return True

    def park(self, start, viewer=None):
        """Lower the front anchor until the rear tracks can settle on the far face."""
        robot = self.robot
        data = robot.data
        hinge = math.radians(48)
        self.section.load_pose([0., 0., 0., hinge, 0., 0.])
        centers = self.section.data.xpos[self.section.track[::2]]
        span = centers[1] - centers[0]
        pitch = -math.pi / 2 - math.atan2(span[2], span[0])
        goal = np.array([pitch, hinge, -math.pi / 2, .20 * 6])
        for fraction in np.linspace(0., 1., 101):
            if not self.clear(start + (goal - start) * fraction):
                raise RuntimeError("the far face does not have clearance to park both groups")

        duration = 1.8

        def reference(t):
            fraction = min(1., t / duration)
            return start + (goal - start) * fraction**2 * (3 - 2 * fraction)

        start_clock = time.monotonic() - data.time
        for step in range(round((duration + 2.45) / TIMESTEP)):
            if viewer is not None and not viewer.is_running():
                return False
            t = step * TIMESTEP
            if t >= duration:
                # Acquire the rear support with reduced pull. Increase it only
                # after the treads have had time to seat against the steel.
                rear_angle = np.interp(t - duration, [0., .65, 1.05, 1.92], [0., 30., 30., 90.])
                robot.set_magnets(rear_angle, 90)
            self.step_anchored(reference(t), reference(t + TIMESTEP)[-1] / 6)
            deepest = min(data.contact, key=lambda contact: contact.dist, default=None)
            if deepest is not None and deepest.dist < -.002:
                first, second = (self.model.geom(geom).name for geom in deepest.geom)
                raise RuntimeError(f"parking collision at {t:.2f} s between {first} and {second} "
                                   f"({-deepest.dist * 1000:.1f} mm)")
            if viewer is not None and step % 16 == 0:
                viewer.sync()
                time.sleep(max(0.0, start_clock + data.time - time.monotonic()))

        mujoco.mj_forward(self.model, data)
        if (self.clearance(data) < -.001 or not bulkhead_support(robot, self.section.track, [-1., -1.]) or
                np.linalg.norm(data.qvel[:3]) > .01 or
                any(warning.number for warning in data.warning)):
            raise RuntimeError("the robot did not settle on all four treads in the next compartment")
        print(f"Far bulkhead face verified: four treads parked at {data.xpos[robot.root].round(3)} m"
              f"  pull {robot.applied_magnetic_force.round().astype(int)} N"
              f"  simulation {data.time:.1f} s.", flush=True)
        return True


def execute_mission(robot, execute, show_viewer):
    if not show_viewer:
        return execute()
    from mujoco import viewer

    with viewer.launch_passive(robot.model, robot.data) as window:
        with window.lock():
            configure_camera(window.cam, robot, robot.incline)
            window.opt.geomgroup[[STEEL_GROUP, ROBOT_COLLISION_GROUP, STIFFENER_GROUP]] = 0
        return execute(window)


def pass_aperture(entry, exit_motion, entry_path, exit_path, window):
    return (entry.run(entry_path, window) and exit_motion.run(exit_path, window)
            and exit_motion.park(exit_path[-1], window) and lower_to_floor(exit_motion, window))


def probe_aperture(show_viewer=False, scene="ship"):
    """Traverse the opening and descend from an aligned near-side start."""
    robot = PlanarClimber(scene=scene, articulated=True, magnets=(90, 0 if scene == "ship-old" else 90))
    if scene == "ship-350":
        panel = robot.model.geom("cabin_bulkhead_right_2")
        section = CornerClimb(robot, np.array([panel.pos[0] - panel.size[2], 0., 0.]),
                              np.array([1., 0., 0.]), np.array([0., 0., 1.]))
        return execute_mission(robot, lambda window=None: run_low_aperture(section, "complete", window, probe=True),
                               show_viewer)
    if scene == "ship-old":
        robot.select_rear_face(ADJACENT_TREAD_FACE)
    start, _ = aperture_handoff(robot)
    entry = ApertureMotion(robot, start, entry=True)
    exit_motion = ApertureMotion(robot, start)
    entry_path = entry.plan(old_wall_start() if scene == "ship-old" else None)
    exit_path = exit_motion.plan()
    entry.load(entry_path[0])
    robot.data.qpos[:] = entry.section.data.qpos
    robot.data.ctrl[robot.pose_ctrl] = robot.data.qpos[entry.section.joints]
    mujoco.mj_forward(robot.model, robot.data)

    def execute(window=None):
        return pass_aperture(entry, exit_motion, entry_path, exit_path, window)

    return execute_mission(robot, execute, show_viewer)


def run_mission(stage, show_viewer=False, scene="ship"):
    robot = PlanarClimber(scene=scene, articulated=True, magnets=(90, 0))
    if stage == "wall":
        side = robot.model.geom("cabin_side_wall")
        forward = robot.data.geom_xmat[side.id].reshape(3, 3)[:, 0].copy()
        corner = robot.plate_origin.copy()
        corner += forward * ((side.pos - corner) @ forward - side.size[0])
        climb = CornerClimb(robot, corner, forward, robot.normal)
        stages = climb.stages()
        climb.check_geometry(stages)
        climb.initialize(stages[0])

        def wall_demo(window=None):
            if not climb.run(stages, window):
                return False
            verify_stopped(robot, climb.track, {side.id}, robot.normal)
            print("Side wall verified: four tracks supported and stopped.", flush=True)
            return True

        return execute_mission(robot, wall_demo, show_viewer)

    bulkhead = robot.model.geom("cabin_bulkhead_right_2")
    near_face = bulkhead.pos[0] - bulkhead.size[2]
    ascent = CornerClimb(robot, np.array([near_face, 0., 0.]), np.array([1., 0., 0.]),
                         np.array([0., 0., 1.]))
    if scene == "ship-350":
        return execute_mission(robot, lambda window=None: run_low_aperture(ascent, stage, window), show_viewer)
    if scene == "ship-old":
        ascent_phases, corner_path = old_corner_ascent(ascent)
        wall_start = old_wall_start()
    else:
        ascent_phases, wall_start = direct_ascent(ascent)
    ascent.load_pose(ascent_phases[0].reference(0.))
    ascent.set_initial_pose()
    if stage == "complete":
        if scene == "ship-old":
            robot.select_rear_face(ADJACENT_TREAD_FACE)
        handoff, _ = aperture_handoff(robot)
        entry = ApertureMotion(robot, handoff, entry=True)
        entry_path = entry.plan(wall_start)
        exit_motion = ApertureMotion(robot, handoff)
        exit_path = exit_motion.plan()
        if scene == "ship-old":
            robot.select_rear_face(0.)

    def execute(window=None):
        if scene == "ship":
            with cantilever_control(robot, front_limit=32.):
                if not run_section_phases(ascent, ascent_phases[:3], window, integral_control=True):
                    return False
            with cantilever_control(robot, front_limit=32., rear_free=True):
                if not run_section_phases(ascent, ascent_phases[3:], window, integral_control=True):
                    return False
        else:
            with cantilever_control(robot, front_limit=32.):
                if not run_section_phases(ascent, ascent_phases, window, integral_control=True):
                    return False
        if scene == "ship-old":
            with cantilever_control(robot, front_limit=32.):
                if not turn_rear_at_corner(ascent, corner_path, window):
                    return False
        else:
            gap = verify_below_rib(robot, ascent.track)
            print(f"Direct bulkhead climb verified: four treads on the near bulkhead,"
                  f" {gap * 1000:.1f} mm below the rib.", flush=True)
        if stage == "complete":
            return pass_aperture(entry, exit_motion, entry_path, exit_path, window)
        return True

    return execute_mission(robot, execute, show_viewer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=tuple(SHIP_SCENES), default="ship")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stage", choices=("wall", "bulkhead", "complete"), default="complete",
                      help="last stage of the physical rollout")
    mode.add_argument("--probe-aperture", action="store_true",
                      help="traverse the opening and descend from an aligned near-side start")
    parser.add_argument("--viewer", action="store_true", help="show the physical rollout")
    args = parser.parse_args()
    finished = (probe_aperture(args.viewer, args.scene) if args.probe_aperture
                else run_mission(args.stage, args.viewer, args.scene))
    if not finished:
        parser.exit(1, "viewer closed before the mission stage finished\n")


if __name__ == "__main__":
    main()
