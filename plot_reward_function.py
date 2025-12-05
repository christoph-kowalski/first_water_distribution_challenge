import numpy as np
import matplotlib.pyplot as plt

# Parameters
ideal_cl = 0.3         # Mean of the Gaussian
sigma = 0.1          # Standard deviation (controls width)

# Concentration domain
cl2_concentrations = np.linspace(0.0, 0.6, 500)

# Gaussian reward function
rewards = np.exp(-((cl2_concentrations - ideal_cl) ** 2) / (2 * sigma ** 2))

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(cl2_concentrations, rewards, label='Gaussian Reward Function', color='darkorange')
plt.axvline(ideal_cl, color='green', linestyle='--', label='Ideal Cl₂ (0.3 mg/L)')
plt.axvline(0.2, color='red', linestyle=':', label='Lower Reference (0.2 mg/L)')
plt.axvline(0.4, color='red', linestyle=':', label='Upper Reference (0.4 mg/L)')
plt.title('Gaussian Reward Function (centered at 0.3 mg/L)')
plt.xlabel('Cl₂ Concentration (mg/L)')
plt.ylabel('Reward')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('gaussian_reward_distribution.png')

import numpy as np
import matplotlib.pyplot as plt

# Parameters
ideal_cl = 0.3
sigma = 0.15  # Large sigma -> flatter Gaussian
cl2_concentrations = np.linspace(0.0, 0.6, 500)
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

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(cl2_concentrations, rewards, label='Piecewise Reward Function', color='darkblue')
plt.axvline(0.2, color='red', linestyle=':', label='Boundary 0.2 mg/L')
plt.axvline(ideal_cl, color='green', linestyle='--', label='Ideal 0.3 mg/L')
plt.axvline(0.4, color='red', linestyle=':', label='Boundary 0.4 mg/L')
plt.title('Piecewise Reward: Gaussian in [0.2–0.4], Linear to -1 Outside')
plt.xlabel('Cl₂ Concentration (mg/L)')
plt.ylabel('Reward')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("reward_picewise_gaussian_function.png")


import numpy as np
import matplotlib.pyplot as plt

# Reward function parameters
ideal_cl = 0.3
sigma = 0.3

# Concentration domain
cl2_concentrations = np.linspace(0.0, 1, 500)
rewards = np.zeros_like(cl2_concentrations)

# Gaussian reward in [0.2, 0.4]
gaussian_mask = (cl2_concentrations >= 0.2) & (cl2_concentrations <= 0.4)
deviations = cl2_concentrations[gaussian_mask] - ideal_cl
rewards[gaussian_mask] = np.exp(-(deviations ** 2) / (2 * sigma ** 2))

# Linearly decreasing left of 0.2
left_mask = cl2_concentrations < 0.2
reward_at_0_2 = np.exp(-((0.2 - ideal_cl) ** 2) / (2 * sigma ** 2))
rewards[left_mask] = (cl2_concentrations[left_mask] / 0.2) * reward_at_0_2  # Linear from 0 to reward_at_0_2

# Linearly decreasing right of 0.4
right_mask = cl2_concentrations > 0.4
reward_at_0_4 = np.exp(-((0.4 - ideal_cl) ** 2) / (2 * sigma ** 2))
rewards[right_mask] = ((0.6 - cl2_concentrations[right_mask]) / (0.6 - 0.4)) * reward_at_0_4  # Linear down to 0

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(cl2_concentrations, rewards, label='Hybrid Reward Function', color='blue')
plt.axvline(ideal_cl, color='green', linestyle='--', label='Ideal Cl₂ (0.3 mg/L)')
plt.axvline(0.2, color='red', linestyle=':', label='Threshold 0.2 mg/L')
plt.axvline(0.4, color='red', linestyle=':', label='Threshold 0.4 mg/L')
plt.title('Hybrid Reward Function: Gaussian [0.2–0.4], Linear Outside')
plt.xlabel('Cl₂ Concentration (mg/L)')
plt.ylabel('Reward')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


import numpy as np
import matplotlib.pyplot as plt

# Concentration domain
cl2_concentrations = np.linspace(0.01, 0.59, 500)  # avoid log(0)
rewards = np.zeros_like(cl2_concentrations)

# Define left and right masks
left_mask = cl2_concentrations <= 0.3
right_mask = cl2_concentrations > 0.3

# Parameters for the log functions
epsilon = 1e-5  # small value to avoid log(0)
scale = 10      # controls steepness

# Left side: reward increases toward 0.3
x_left = cl2_concentrations[left_mask]
rewards[left_mask] = 1 + np.log(scale * (x_left - 0.01) + epsilon)
rewards[left_mask] /= np.max(rewards[left_mask])  # Normalize to 1 at 0.3

# Right side: reward decreases from 0.3
x_right = cl2_concentrations[right_mask]
rewards[right_mask] = 1 + np.log(scale * (0.59 - x_right) + epsilon)
rewards[right_mask] /= np.max(rewards[right_mask])  # Normalize to 1 at 0.3

# Combine and clip (if needed)
rewards = np.clip(rewards, -1, 1)

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(cl2_concentrations, rewards, label='Log-Based Reward (joined at 0.3)', color='purple')
plt.axvline(0.2, color='red', linestyle=':', label='Lower Bound (0.2 mg/L)')
plt.axvline(0.3, color='green', linestyle='--', label='Ideal (0.3 mg/L)')
plt.axvline(0.4, color='red', linestyle=':', label='Upper Bound (0.4 mg/L)')
plt.title('Logarithmic Reward Function Meeting at 0.3')
plt.xlabel('Cl₂ Concentration (mg/L)')
plt.ylabel('Reward')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('logarithmic_reward_function.png')
plt.show()







