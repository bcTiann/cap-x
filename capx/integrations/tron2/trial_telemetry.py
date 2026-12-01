"""Measure contact and cube motion without adding a policy input or changing control."""

import json
import math
import time

import mujoco
import numpy as np


class _TableContactMeasurements:
    """Accumulate the positive normal load per left-arm link on each sampled step."""

    def __init__(self, model):
        self.model = model
        body_type = mujoco.mjtObj.mjOBJ_BODY
        self.table_id = mujoco.mj_name2id(model, body_type, "table")
        arm_root_id = mujoco.mj_name2id(model, body_type, "proximal_pitch_L_Link")
        self.available = self.table_id >= 0 and arm_root_id >= 0
        self.arm_bodies = set()
        if self.available:
            self.arm_bodies.add(arm_root_id)
            for body in range(arm_root_id + 1, model.nbody):
                if model.body_parentid[body] in self.arm_bodies:
                    self.arm_bodies.add(body)
        self.force = np.empty(6)
        self.summary: dict[int, tuple[float, int]] = {}

    def sample(self, data):
        if not self.available:
            return False

        body_loads: dict[int, float] = {}
        for index, contact in enumerate(data.contact):
            if contact.efc_address < 0 or contact.geom1 < 0 or contact.geom2 < 0:
                continue
            first, second = self.model.geom_bodyid[contact.geom]
            if first != self.table_id and second != self.table_id:
                continue
            arm_body = second if first == self.table_id else first
            if arm_body not in self.arm_bodies:
                continue
            mujoco.mj_contactForce(self.model, data, index, self.force)
            normal_force_n = float(self.force[0])
            if normal_force_n > 0.0:
                body_loads[arm_body] = body_loads.get(arm_body, 0.0) + normal_force_n

        for body, load in body_loads.items():
            peak_load, loaded_steps = self.summary.get(body, (0.0, 0))
            self.summary[body] = max(peak_load, load), loaded_steps + 1
        return bool(body_loads)


class Tron2TrialTelemetry:
    """Read-only physics observations for one trial, excluded from model input."""

    def __init__(self, low):
        self.low = low
        self.measurements = _TableContactMeasurements(low.model)
        self.first_xyz = None
        self.close_time = None
        self.max_square_displacement = 0.0
        self.samples = 0
        self.contact_samples = 0

    def gripper_closed(self, data):
        if self.close_time is None:
            self.close_time = float(data.time)

    def sample(self, data):
        if self.first_xyz is None:
            return
        self.samples += 1
        self.contact_samples += int(self.measurements.sample(data))
        if self.close_time is None:
            x, y, z = data.xpos[self.low._cube_id]
            squared = (x - self.first_xyz[0]) ** 2 + (y - self.first_xyz[1]) ** 2 + (z - self.first_xyz[2]) ** 2
            self.max_square_displacement = max(self.max_square_displacement, squared)


def record_trial(run, env, trial, seed, launch, config, multi_turn_prompt, output, *, task, variant):
    low = env.low_level_env
    telemetry = Tron2TrialTelemetry(low)
    with low._physics_lock:
        low._trial_telemetry = telemetry
    started = time.monotonic()
    try:
        row = run(env, trial, seed, launch, config, multi_turn_prompt, output)
    finally:
        with low._physics_lock:
            low._trial_telemetry = None
            cube_xyz = low._motor_data.xpos[low._cube_id].tolist()
            loads = telemetry.measurements.summary.copy()
            placement = (
                low.placement_metrics_locked(low._motor_data)
                if task == "cube-stack" and telemetry.first_xyz is not None else {}
            )

    dt = float(low.model.opt.timestep)
    first_xyz = telemetry.first_xyz
    stats = {
        "task": task,
        "prompt_variant": variant,
        "episode_wall_sec": time.monotonic() - started,
        "initial_cube_world_m": first_xyz,
        "final_cube_world_m": cube_xyz if first_xyz is not None else None,
        "final_lift_cm": 100 * (cube_xyz[2] - first_xyz[2]) if first_xyz is not None else None,
        "table_contact_measurement_available": telemetry.measurements.available,
        "table_peak_normal_n": max((peak for peak, _ in loads.values()), default=0.0),
        "table_contact_duration_sim_s": telemetry.contact_samples * dt,
        "table_links": {
            low.model.body(body).name: {"peak_normal_n": peak, "loaded_sim_s": count * dt}
            for body, (peak, count) in loads.items()
        },
        "first_close_sim_s": telemetry.close_time,
        "max_cube_displacement_preclose_mm": 1000 * math.sqrt(telemetry.max_square_displacement),
        "physics_samples": telemetry.samples,
        **placement,
    }
    (output / "physical_metrics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    row.update(stats)
    return row
