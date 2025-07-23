"""
This module contains the water chlorination control environment that is to be used in the
"1st AI for Drinking Water Chlorination Challenge" @ IJCAI-2025.
"""
from typing import Optional, Any
import numpy as np
from epyt_control.envs import EpanetMsxControlEnv
from epyt_control.envs.actions import SpeciesInjectionAction
from epyt_flow.simulation import ScadaData, SensorConfig, ScenarioConfig
from epyt_flow.utils import to_seconds


class WaterChlorinationEnv(EpanetMsxControlEnv):
    """
    Control environment.
    """
    def __init__(self, scenario_config: ScenarioConfig, f_in_contamination_metadata: str,
                 action_space: list[SpeciesInjectionAction]):
        super().__init__(scenario_config=scenario_config,
                         action_space=action_space,
                         rerun_hydraulics_when_reset=False)

        self.__sensor_config_reward = None
        self._f_in_contamination_metadata = f_in_contamination_metadata

    def reset(self, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None
              ) -> tuple[np.ndarray, dict]:
        # Reset
        super().reset(seed, options)

        # Set constant chlorine injection
        #self._scenario_sim.epanet_api.setMSXPattern("CL2PAT", [3000])
        self._scenario_sim.epanet_api.setMSXPattern("CL2PAT1", [500])
        self._scenario_sim.epanet_api.setMSXPattern("CL2PAT2", [10])
        self._scenario_sim.epanet_api.setMSXPattern("CL2PAT3", [10])
        self._scenario_sim.epanet_api.setMSXPattern("CL2PAT4", [10])
        self._scenario_sim.epanet_api.setMSXPattern("CL2PAT5", [10])

        # Skip first three days to give the network time to settle a proper initial state
        time_step = self._scenario_sim.epanet_api.getTimeHydraulicStep()
        n_steps_to_skip = int(to_seconds(days=3) / time_step)

        current_scada_data = None
        for _ in range(n_steps_to_skip):
            current_scada_data, _ = self._next_sim_itr()

        obs = self._get_observation(current_scada_data)

        return obs, {"scada_data": current_scada_data}

    def _compute_reward_function_simple(self, scada_data: ScadaData) -> float:
        """
        Computes the current reward based on the current sensors readings (i.e. SCADA data).
        Sums up (negative) residuals for out of bounds Cl concentrations at nodes -- i.e.
        reward of zero means everythings is okay, while a negative reward denotes Cl concentration
        bound violations
        TODO: Override this method with a "better" reward function!

        Parameters
        ----------
        :class:`epyt_flow.simulation.ScadaData`
            Current sensor readings.

        Returns
        -------
        `float`
            Current reward.
        """
        # TODO: Replace with smth. more reasonable!
        # Sum up (negative) residuals for out of bounds Cl concentrations at nodes -- i.e.
        # reward of zero means everythings is okay, while a negative reward
        # denotes Cl concentration bound violations
        # Regulation Limits (taken from the evaluation metrics)
        upper_cl_bound = .4  # (mg/l)
        lower_cl_bound = .2  # (mg/l)

        if self.__sensor_config_reward is None:
            self.__sensor_config_reward = SensorConfig.create_empty_sensor_config(scada_data.sensor_config)
            self.__sensor_config_reward.bulk_species_node_sensors = {"CL2": scada_data.sensor_config.nodes}
        scada_data.change_sensor_config(self.__sensor_config_reward)

        nodes_quality = scada_data.get_data_bulk_species_node_concentration({"CL2": scada_data.sensor_config.nodes})

            # Identify violations
        low_violations = nodes_quality < lower_cl_bound
        high_violations = nodes_quality > upper_cl_bound
        in_range = (nodes_quality >= lower_cl_bound) & (nodes_quality <= upper_cl_bound)

        # Penalize low concentrations more harshly (quadratic penalty)
        low_diffs = lower_cl_bound - nodes_quality[low_violations]
        low_penalty = np.sum(np.square(low_diffs))

        # Penalize high concentrations linearly
        high_diffs = nodes_quality[high_violations] - upper_cl_bound
        high_penalty = np.sum(high_diffs)

        # Reward for values within bounds
        safe_reward = np.sum(in_range) * 0.1

        # Combine
        total_reward = -low_penalty - high_penalty + safe_reward

        return total_reward

    def _compute_reward_function(self, scada_data: ScadaData) -> float:
        """
        Asymmetric Gaussian reward centered on ideal Cl₂ concentration (0.3 mg/L).
        Penalizes low concentrations more than high ones.
        """
        ideal_cl = 0.3
        sigma = 0.05
        low_concentration_penalty_factor = 1  # Penalize low Cl₂ more

        if self.__sensor_config_reward is None:
            self.__sensor_config_reward = SensorConfig.create_empty_sensor_config(scada_data.sensor_config)
            self.__sensor_config_reward.bulk_species_node_sensors = {"CL2": scada_data.sensor_config.nodes}
        scada_data.change_sensor_config(self.__sensor_config_reward)

        nodes_quality = scada_data.get_data_bulk_species_node_concentration(
            {"CL2": scada_data.sensor_config.nodes}
        )
        cl2_concentrations = nodes_quality
        rewards = np.zeros_like(cl2_concentrations)

        # Masks
        gaussian_mask = (cl2_concentrations >= 0.2) & (cl2_concentrations <= 0.4)
        left_mask = cl2_concentrations < 0.2
        right_mask = cl2_concentrations > 0.4

        # Gaussian in [0.2, 0.4]
        deviations = cl2_concentrations[gaussian_mask] - ideal_cl
        rewards[gaussian_mask] = np.exp(-(deviations ** 2) / (2 * sigma ** 2))

        # Get Gaussian values at boundaries
        reward_at_0_2 = np.exp(-((0.2 - ideal_cl) ** 2) / (2 * sigma ** 2))
        reward_at_0_4 = np.exp(-((0.4 - ideal_cl) ** 2) / (2 * sigma ** 2))

        # Linear left region: from -1 to reward_at_0_2 between 0 and 0.2
        rewards[left_mask] = ((reward_at_0_2 + 1) / 0.2) * cl2_concentrations[left_mask] - 1

        # Linear right region: from reward_at_0_4 to -1 between 0.4 and 0.6
        rewards[right_mask] = -((reward_at_0_4 + 1) / 0.2) * (cl2_concentrations[right_mask] - 0.4) + reward_at_0_4
        mean_reward = np.mean(rewards)
        min_reward = np.min(rewards)

        # Weights must be chosen carefully. Start with a heavy penalty on the min.
        w_mean = 0.7  # Weight for overall performance
        w_min = 0.3   # Weight for the worst-case performance

        final_reward = w_mean * mean_reward + w_min * min_reward
        return float(final_reward)
        #return float(np.mean(rewards))

