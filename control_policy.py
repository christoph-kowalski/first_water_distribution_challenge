"""
This module contains the base class of control policies and a random baseline policy.
"""
from abc import abstractmethod
import numpy as np

from env import WaterChlorinationEnv


class ChlorinationControlPolicy():
    """
    Base class of control policies.
    """
    def __init__(self, env: WaterChlorinationEnv):
        if not isinstance(env, WaterChlorinationEnv):
            raise TypeError("'env' must be an instance of 'WaterChlorinationEnv' "+
                            f"but not of '{type(env)}'")

        self._gym_action_space = env.action_space

    @abstractmethod
    def compute_action(self, observations: np.ndarray) -> np.ndarray:
        """
        Computes and returns an action based on a given observation (i.e. sensor readings).

        Parameters
        ----------
        observations : `numpy.ndarray`
            Observation (i.e. sensor readings)

        Returns
        -------
        `numpy.ndarray`
            Actions (i.e. chlorine injection at each injection pump)
        """
        raise NotImplementedError()

    def __call__(self, observations: np.ndarray) -> np.ndarray:
        return self.compute_action(observations)


class ChlorinationControlPolicyRandom(ChlorinationControlPolicy):
    """
    Random control policy -- picks a random control action in every time step.
    """
    def compute_action(self, observations: np.ndarray) -> np.ndarray:
        return self._gym_action_space.sample()


class StableConstantPolicy(ChlorinationControlPolicy):
    """
    Control policy that applies a constant injection rate at all sources.
    This policy does not use observations; it's a fixed controller.
    """

    def __init__(self, env, injection_rates: np.ndarray):
        super().__init__(env)

        # Ensure the injection rates match the number of controllable sources
        num_actions = len(self._gym_action_space.low)
        if len(injection_rates) != num_actions:
            raise ValueError(f"Length of injection_rates ({len(injection_rates)}) must match "
                             f"the number of actions ({num_actions}).")

        self.injection_rates = np.array(injection_rates)

        # We can also check if the values are within the valid action space bounds
        if not np.all((self.injection_rates >= self._gym_action_space.low) &
                      (self.injection_rates <= self._gym_action_space.high)):
            print("Warning: Provided injection rates are outside the environment's action space bounds.")

    def compute_action(self, observations: np.ndarray) -> np.ndarray:
        # Always return the same, pre-defined injection rates
        return self.injection_rates

class SB3PolicyWrapper(ChlorinationControlPolicy):
    def __init__(self, model, env):
        super().__init__(env)
        self.model = model

    def compute_action(self, observations: np.ndarray) -> np.ndarray:
        action, _ = self.model.predict(observations, deterministic=False)
        return action
