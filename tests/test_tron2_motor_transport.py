"""Regression for consecutive TRON2 trials in one official server process."""

import os
import sys
from threading import Lock
from types import ModuleType, SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from capx.integrations.tron2.motor_sim import LimxMotorTransport
from capx.integrations.tron2.official_client import PROTOCOL_JOINT_NAMES


class LimxMotorTransportTest(TestCase):
    def test_sequential_transports_reuse_bus_but_replace_topics_and_callbacks(self):
        robots = []
        loopback_initializations = []
        subscriptions = []
        publishers = []
        robot_type = object()

        class JointCmd:
            pass

        class JointState:
            def __init__(self):
                self.header = SimpleNamespace(stamp=SimpleNamespace())

        class Handle:
            valid = True

            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        class Robot:
            def __init__(self, kind):
                if kind is not robot_type:
                    raise AssertionError("Wrong robot type")
                robots.append(self)

            def init(self, address):
                loopback_initializations.append(address)
                # Native initialization is allowed once per server process.
                return len(loopback_initializations) == 1

            def subscribe(self, message, topic, callback):
                if (message, topic) != (JointCmd, "/motor/cmd"):
                    raise AssertionError("Wrong command subscription")
                handle = Handle()
                handle.callback = callback
                subscriptions.append(handle)
                return handle

            def publish(self, message, topic):
                if (message, topic) != (JointState, "/motor/state"):
                    raise AssertionError("Wrong state publisher")
                handle = Handle()
                handle.states = []
                handle.publish = handle.states.append
                publishers.append(handle)
                return handle

        sdk_modules = {name: ModuleType(name) for name in (
            "limxsdk", "limxsdk.msg", "limxsdk.msg.controller_msgs", "limxsdk.robot",
            "limxsdk.robot.Robot", "limxsdk.robot.RobotType",
        )}
        sdk_modules["limxsdk.msg.controller_msgs"].JointCmd = JointCmd
        sdk_modules["limxsdk.msg.controller_msgs"].JointState = JointState
        sdk_modules["limxsdk.robot.Robot"].Robot = Robot
        sdk_modules["limxsdk.robot.RobotType"].RobotType = SimpleNamespace(Tron2=robot_type)
        simulation = {"MROS_LOCALHOST_ONLY": "1", "IS_SIM": "1", "MROS_SIM_TIME": "0"}
        state = np.zeros(len(PROTOCOL_JOINT_NAMES))

        with (
            patch.dict(sys.modules, sdk_modules),
            patch.dict(os.environ, simulation),
            patch.object(LimxMotorTransport, "_local_robot", None, create=True),
            patch.object(LimxMotorTransport, "_robot_lock", Lock(), create=True),
        ):
            received = []
            for sequence in (1, 2):
                commands = []
                transport = LimxMotorTransport()
                try:
                    transport.start(commands.append)
                    message = JointCmd()
                    subscriptions[-1].callback(message)
                    received.append((commands, message))
                    transport.publish(state, state, state, sequence)
                finally:
                    transport.close()
                self.assertTrue(subscriptions[-1].closed)
                self.assertTrue(publishers[-1].closed)

        self.assertEqual(loopback_initializations, ["127.0.0.1"])
        self.assertEqual(len(robots), 1)
        self.assertEqual(len(subscriptions), 2)
        self.assertEqual(len(publishers), 2)
        self.assertIsNot(subscriptions[0].callback, subscriptions[1].callback)
        self.assertEqual([commands for commands, _ in received], [[message] for _, message in received])
        first, second = [publisher.states[0] for publisher in publishers]
        self.assertIsNot(first, second)
        self.assertEqual([first.header.seq, second.header.seq], [1, 2])
