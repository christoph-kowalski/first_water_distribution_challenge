import numpy as np

# Replace with your actual file path
file_path = 'train_data_100/parallel/trajectory_data_scenario_0.parquet.npz'

# Load the .npz file
data = np.load(file_path, allow_pickle=True)

# Print keys and shapes of each array
print("Contents of the .npz file:")
for key in data.files:
    print(f"{key}: shape = {data[key].shape}")
