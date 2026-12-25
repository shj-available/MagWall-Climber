import math
import unittest

import mujoco
import numpy as np

from sim.magwall import (
    ADJACENT_TREAD_FACE,
    BELT_SPEED_LIMIT,
    BELT_TRAVEL_PER_REV,
    DEMO,
    FRICTION,
    PITCH_RADIUS,
    POLE_RAYS,
    SHIP_SCENE,
    SHIP_SCENES,
    TIMESTEP,
    PlanarClimber,
    belt_speeds,
    magnetic_force,
    wasd_command,
)
from sim.ship_mission import CornerClimb, aperture_handoff, old_corner_ascent


class PlanarClimberTest(unittest.TestCase):
    def advance(self, robot, seconds, speed=0.0, yaw_rate=0.0):
        start = np.array(robot.planar_pose())
        for _ in range(round(seconds / TIMESTEP)):
            robot.step(speed, yaw_rate)
        self.assertFalse(any(w.number for w in robot.data.warning))
        return np.array(robot.planar_pose()) - start

    def test_belt_conversion_and_differential(self):
        self.assertAlmostEqual(BELT_TRAVEL_PER_REV, 0.224)
        self.assertAlmostEqual(PITCH_RADIUS * math.tau, 0.224)
        np.testing.assert_allclose(belt_speeds(-0.12, 0.0), [-0.12, -0.12])
        left, right = belt_speeds(0.0, 0.4)
        self.assertLess(left, 0)
        self.assertAlmostEqual(left, -right)
        self.assertAlmostEqual(max(abs(belt_speeds(2.0, 3.0))), BELT_SPEED_LIMIT)

    def test_wasd_commands(self):
        for held, expected in {
            "w": (0.12, 0.0),
            "s": (-0.12, 0.0),
            "a": (0.0, 0.4),
            "d": (0.0, -0.4),
            "wa": (0.12, 0.4),
            "sd": (-0.12, -0.4),
            "wsad": (0.0, 0.0),
            "": (0.0, 0.0),
        }.items():
            with self.subTest(held=held):
                self.assertEqual(wasd_command(set(held), 0.12, 0.4), expected)

    def test_magnetic_force_and_switching(self):
        self.assertAlmostEqual(magnetic_force(0.0, 0.0), 0.0)
        self.assertAlmostEqual(magnetic_force(math.pi / 4, 0.0), 950.0)
        self.assertAlmostEqual(magnetic_force(math.pi / 2, 0.0), 1900.0)
        self.assertAlmostEqual(magnetic_force(math.pi / 2, 0.004), 1900.0 / math.e)

        robot = PlanarClimber()
        robot.set_magnets(45, 90)
        self.advance(robot, 0.35)
        np.testing.assert_allclose(robot.applied_magnetic_force, [950, 1900], atol=5)
        robot.set_magnets(0, 0)
        self.assertLess(self.advance(robot, 0.4)[0], -0.05)
        np.testing.assert_allclose(robot.applied_magnetic_force, [0, 0], atol=1)

    def test_wall_motion_and_friction_limit(self):
        robot = PlanarClimber()
        response = {}
        for label, speed, yaw_rate, duration in DEMO:
            response[label] = self.advance(robot, duration, speed, yaw_rate)
            self.assertGreater(min(robot.applied_magnetic_force), 1750)
        self.assertAlmostEqual(response["forward"][0], 0.36, delta=0.03)
        self.assertAlmostEqual(response["reverse"][0], -0.25, delta=0.03)
        self.assertAlmostEqual(response["left"][2], 0.55 * 2.5, delta=0.2)
        self.assertAlmostEqual(response["right"][2], -0.55 * 2.5, delta=0.2)
        self.assertLess(np.linalg.norm(response["hold"][:2]), 0.01)
        self.assertLess(abs(response["hold"][2]), math.radians(3))

        force = np.zeros(6)
        loaded_contacts = 0
        for index, contact in enumerate(robot.data.contact):
            if robot.wall not in contact.geom or contact.efc_address < 0:
                continue
            mujoco.mj_contactForce(robot.model, robot.data, index, force)
            self.assertLessEqual(np.linalg.norm(force[1:3]), FRICTION * force[0] + 1e-6)
            loaded_contacts += force[0] > 0
        self.assertGreater(loaded_contacts, 0)

    def test_horizontal_drive_without_magnets(self):
        robot = PlanarClimber(incline=0, magnets=(0, 0))
        self.assertGreater(self.advance(robot, 1, 0.12)[0], 0.1)
        self.assertLess(self.advance(robot, 1, -0.12)[0], -0.1)
        self.assertGreater(self.advance(robot, 1, 0, 0.4)[2], 0.2)
        # The moving switch joint can deviate slightly from its zero setpoint.
        np.testing.assert_allclose(robot.applied_magnetic_force, [0, 0], atol=1e-3)

    def test_ship_bulkhead_openings(self):
        model = mujoco.MjModel.from_xml_path(str(SHIP_SCENE))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        collision_group = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
        along_cabin = np.array([1.0, 0.0, 0.0])
        geom = np.empty(1, dtype=np.int32)

        for x in (-13.1, -10.1, -7.1, -4.1, -1.1):
            with self.subTest(x=x):
                opening = np.array([x, 0.0, 0.85])
                steel = np.array([x, 0.0, 1.29])
                self.assertEqual(mujoco.mj_ray(model, data, opening, along_cabin, collision_group,
                                               True, -1, geom), -1)
                self.assertAlmostEqual(mujoco.mj_ray(model, data, steel, along_cabin, collision_group,
                                                     True, -1, geom), 0.1, places=6)

    def test_new_ship_rib_locations_and_opening_width(self):
        model = mujoco.MjModel.from_xml_path(str(SHIP_SCENE))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        ribs = np.flatnonzero(model.geom_group == 5)
        np.testing.assert_allclose(data.geom_xpos[ribs][:, [0, 2]],
                                   [[-4.05, .576], [-7.05, .576], [-10.05, .576]], atol=1e-8)
        ray_mask = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
        ray = np.array([1., 0., 0.])
        hit = np.empty(1, dtype=np.int32)
        # At the straight part of the opening, the steel starts at |Y| = .2 m.
        self.assertEqual(mujoco.mj_ray(model, data, np.array([-7.01, .199, .9]),
                                       ray, ray_mask, True, -1, hit), -1)
        self.assertAlmostEqual(mujoco.mj_ray(model, data, np.array([-7.01, .201, .9]),
                                            ray, ray_mask, True, -1, hit), .01)
        # Every tessellated solid must be rendered by the same MuJoCo OBJ asset.
        mesh = model.mesh("cabin_cad")
        faces = model.mesh_face[mesh.faceadr[0]:mesh.faceadr[0] + mesh.facenum[0]]
        self.assertEqual(np.unique(faces).size, mesh.vertnum[0])

    def test_ship_variant_geometry(self):
        ray = np.array([1., 0., 0.])
        ray_mask = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
        hit = np.empty(1, dtype=np.int32)
        for name, rib, underside, half_width, center in (
                ("ship-old", "cabin_stiffener_2", .3775, .3, .85),
                ("ship-350", "cabin_stiffener_1", .1235, .2, .45)):
            with self.subTest(scene=name):
                model = mujoco.MjModel.from_xml_path(str(SHIP_SCENES[name]))
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                stiffener = model.geom(rib)
                self.assertAlmostEqual(data.geom_xpos[stiffener.id, 2] - stiffener.size[1], underside)
                for width, expected in ((half_width - .001, -1.), (half_width + .001, .01)):
                    point = np.array([-7.01, width, center])
                    self.assertAlmostEqual(mujoco.mj_ray(model, data, point, ray, ray_mask,
                                                        True, -1, hit), expected)
                robot = PlanarClimber(scene=name)
                self.assertEqual(robot.incline, 0.)
                self.assertFalse(robot.magnetic_steel[robot.model.geom(rib).id])
                mesh = model.mesh("cabin_cad")
                faces = model.mesh_face[mesh.faceadr[0]:mesh.faceadr[0] + mesh.facenum[0]]
                self.assertEqual(np.unique(faces).size, mesh.vertnum[0])

    def test_ship_wall_drive(self):
        for incline, expected in ((None, 0), (45, 45), (90, 90)):
            with self.subTest(incline=incline):
                robot = PlanarClimber(incline=incline, scene="ship")
                angle = math.radians(expected)
                normal = -robot.data.geom_xmat[robot.wall].reshape(3, 3)[:, 0]
                np.testing.assert_allclose(normal, [-math.sin(angle), 0, math.cos(angle)],
                                           atol=1e-12)
                if incline is None:
                    np.testing.assert_allclose(robot.plate_origin, [-8.495, 0, 0], atol=1e-12)
                    side = robot.model.geom("cabin_side_wall").id
                    side_normal = robot.data.geom_xmat[side].reshape(3, 3)[:, 0]
                    np.testing.assert_allclose(side_normal, [0, 1, 0], atol=1e-12)
                self.assertGreater(self.advance(robot, 0.5, 0.12)[0], 0.04)
                self.assertGreater(min(robot.applied_magnetic_force), 1750)
                self.assertTrue(any(robot.wall in contact.geom for contact in robot.data.contact))

    def test_magnetic_rays_use_bulkhead_opening_geometry(self):
        robot = PlanarClimber(scene="ship")
        query = robot.raycast
        # The five rays face along +X into the nearby bulkhead.
        rays = POLE_RAYS @ np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
        query.cast(robot.data, np.array([-7.003, 0., .85]), rays)
        self.assertTrue(np.all(query.geoms == -1))
        query.cast(robot.data, np.array([-7.003, 0., 1.29]), rays)
        self.assertTrue(np.all(query.geoms >= 0))
        np.testing.assert_allclose(query.normals, np.tile([-1., 0., 0.], (len(rays), 1)),
                                   atol=1e-6)

    def test_stiffener_blocks_rays_without_magnetic_pull(self):
        robot = PlanarClimber(scene="ship")
        rib = robot.model.geom("cabin_stiffener_1")
        rotation = robot.data.geom_xmat[rib.id].reshape(3, 3)
        point = rib.pos + [0., 0., np.abs(rotation[2]) @ rib.size + .004]
        _, body, _ = robot.pads[4]

        pull, force = robot._pull_on_steel(4, point, body, math.pi / 2)

        self.assertTrue(robot.steel[rib.id])
        self.assertTrue(np.all(robot.raycast.geoms == rib.id))
        self.assertEqual(robot.pole_targets[4], -1)
        self.assertEqual(pull, 0.)
        np.testing.assert_array_equal(force, np.zeros(3))

    def test_clockwise_rear_corner_magnetic_transfer(self):
        robot = PlanarClimber(scene="ship-old", articulated=True, magnets=(90, 0))
        section = CornerClimb(robot, np.array([-7., 0., 0.]), np.array([1., 0., 0.]),
                              np.array([0., 0., 1.]))
        _, swing = old_corner_ascent(section)
        self.assertAlmostEqual(swing[-1, 4] - swing[0, 4], -math.pi / 6)

        section.load_pose(swing[len(swing) // 2])
        robot.data.qpos[:] = section.data.qpos
        robot.rear_corner_face = True
        mujoco.mj_forward(robot.model, robot.data)
        robot._apply_adhesion()
        force = robot.pole_forces[:4].sum(axis=0)
        self.assertGreater(force[0], 0.)
        self.assertLess(force[2], 0.)
        self.assertLessEqual(robot.applied_magnetic_force[0], 1900. + 1e-6)

        section.load_pose(swing[-1])
        robot.data.qpos[:] = section.data.qpos
        robot.rear_corner_face = False
        robot.select_rear_face(ADJACENT_TREAD_FACE)
        mujoco.mj_forward(robot.model, robot.data)
        robot._apply_adhesion()
        force = robot.pole_forces[:4].sum(axis=0)
        self.assertGreater(force[0], 1000.)
        self.assertAlmostEqual(force[2], 0., places=5)
        self.assertLessEqual(robot.applied_magnetic_force[0], 1900. + 1e-6)

    def test_magnetic_handoff_can_hold_both_faces_of_bulkhead(self):
        robot = PlanarClimber(scene="ship", articulated=True, magnets=(45, 45))
        start, joints = aperture_handoff(robot)
        robot.data.qpos[:] = start
        mujoco.mj_forward(robot.model, robot.data)
        for _ in range(750):
            robot.step_tracks(joints, np.zeros(4))
        self.assertFalse(any(warning.number for warning in robot.data.warning))
        np.testing.assert_allclose(robot.data.qpos[:3], start[:3], atol=.002)
        sides = robot.pole_forces.reshape(2, 4, 3).sum(axis=1)[:, 0]
        self.assertGreater(sides[0], 700)
        self.assertLess(sides[1], -700)


if __name__ == "__main__":
    unittest.main()
