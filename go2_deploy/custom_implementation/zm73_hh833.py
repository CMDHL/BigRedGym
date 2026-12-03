"""Fixed-tempo, in-place Go2 squat commands for the released stance-v6 actors."""

import math

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig
from go2_deploy.state import State


class Go2RhythmDeploy(CustomConfig):
    task_name = "go2rhythm"
    proprioception = [
        "base_ang_vel",
        "projected_gravity",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
    ]
    custom_obs_sizes = {
        "squat_phase_obs": 2,
        "squat_freq": 1,
        "squat_amp": 1,
        "squat_center_offset": 1,
    }
    obs_vector = proprioception + list(custom_obs_sizes)

    # Saved stance-v6 settings. FL, FR, RL, RR; hip, thigh, calf.
    default_dof_pos = 4 * [0.0, 0.9494, -1.8988]
    ctrl_freq = 50
    kp = 20.0
    kd = 0.5
    exp_moving_avg = False

    class DeployScaling:
        base_ang_vel = 0.3
        dof_pos_obs = 4 * [1.0472, 2.53075, 0.94247]
        dof_vel = 4 * [2.0, 2.0, 4.0]
        dof_pos_target = 4 * [0.2, 0.3, 0.3]
        squat_freq = 2.0
        squat_amp = 0.05
        squat_center_offset = 0.04
        height_target_offset = 0.08

    frequency_hz = 0.75
    amplitude_m = 0.01
    center_offset_m = 0.0  # relative to 0.27 m
    stand_s = 2.0
    ramp_s = 2.0
    steady_s = 4.0
    advance_s = 0.0

    def get_custom_buffers_dict(self):
        return {
            "rhythm_start": None,
            "rhythm_previous_tick": None,
            "rhythm_phase": 0.0,
            "rhythm_amplitude": 0.0,
        }

    def update_custom_buffers(self, main_controller, t):
        if main_controller._state is not State.CUSTOM_CTRL:
            for name, value in self.get_custom_buffers_dict().items():
                setattr(main_controller, name, value)
            return

        # Recovery and e-stop stop the course control loop. A gap restarts
        # the schedule when the hook never saw a tick outside custom control.
        previous = main_controller.rhythm_previous_tick
        if previous is None or t - previous > 0.25:
            main_controller.rhythm_start = t
        main_controller.rhythm_previous_tick = t

        elapsed = t - main_controller.rhythm_start
        beat_time = max(0.0, elapsed + self.advance_s - self.stand_s)
        ramp_up = beat_time / self.ramp_s
        end = 2 * self.ramp_s + self.steady_s
        ramp_down = (end - beat_time) / self.ramp_s
        envelope = max(0.0, min(1.0, ramp_up, ramp_down))
        main_controller.rhythm_phase = (
            math.tau * self.frequency_hz * beat_time % math.tau
        )
        main_controller.rhythm_amplitude = self.amplitude_m * envelope

    def get_custom_obs_pieces(self):
        return {
            "squat_phase_obs": self._phase_obs,
            "squat_freq": self._frequency_obs,
            "squat_amp": self._amplitude_obs,
            "squat_center_offset": self._center_obs,
        }

    @staticmethod
    def _phase_obs(main_controller, lowstate_msg):
        phase = main_controller.rhythm_phase
        return torch.tensor([math.sin(phase), math.cos(phase)])

    def _frequency_obs(self, main_controller, lowstate_msg):
        return torch.tensor([self.frequency_hz])

    @staticmethod
    def _amplitude_obs(main_controller, lowstate_msg):
        return torch.tensor([main_controller.rhythm_amplitude])

    def _center_obs(self, main_controller, lowstate_msg):
        return torch.tensor([self.center_offset_m])


class Go2RhythmReactiveDeploy(Go2RhythmDeploy):
    task_name = "go2rhythm_reactive"
    custom_obs_sizes = {"height_target_offset": 1}
    obs_vector = Go2RhythmDeploy.proprioception + list(custom_obs_sizes)
    advance_s = 0.013  # Set to zero for uncompensated B′.

    def get_custom_obs_pieces(self):
        return {"height_target_offset": self._height_target_obs}

    def _height_target_obs(self, main_controller, lowstate_msg):
        height_offset = self.center_offset_m - (
            main_controller.rhythm_amplitude * math.cos(main_controller.rhythm_phase)
        )
        return torch.tensor([height_offset])
