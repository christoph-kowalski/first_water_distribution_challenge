import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import joblib
from sklearn.model_selection import train_test_split

# --- Konfiguration ---
LOOKBACK = 12
HORIZON = 15
EPISODE_LENGTH = 864
NUM_OBS_FEATURES = 19
NUM_ACTION_FEATURES = 5
NUM_TOTAL_INPUT_FEATURES = NUM_OBS_FEATURES + NUM_ACTION_FEATURES + 1
obs_index = 3  # Sensor 3

# --- Datei-Pfade ---
DATA_DIR = "./train_data_100/parallel"
SCALER_PATH = "train_data_100/data_scaler_episodic_l12_h15steps_biLSTM_big_net_new.gz"
TEACHER_PATH = "train_data_100/chlorine_predictor_episodic_best_l12_h15steps_biLSTM_big_net_new.h5"
STUDENT_PATH = "train_data_100/chlorine_predictor_episodic_best_STUDENT_l12_h15steps_small_net_new.h5"

# --- Daten laden ---
def load_npz_data(path):
    files = [f for f in os.listdir(path) if f.endswith(".npz")]
    all = []
    for f in files:
        data = np.load(os.path.join(path, f))
        obs = np.stack([data[f"obs_{i}"] for i in range(NUM_OBS_FEATURES)], axis=1)
        act = np.stack([data[f"action_{i}"] for i in range(NUM_ACTION_FEATURES)], axis=1)
        step = data["step"].reshape(-1, 1)
        all.append(np.concatenate([obs, act, step], axis=1))
    return np.concatenate(all, axis=0)

def create_sequences(data, lookback, horizon, episode_len):
    X, y = [], []
    num_episodes = len(data) // episode_len
    for i in range(num_episodes):
        episode = data[i * episode_len:(i + 1) * episode_len]
        for j in range(episode_len - lookback - horizon + 1):
            x = episode[j:j+lookback]
            y_ = episode[j+lookback:j+lookback+horizon, :NUM_OBS_FEATURES]
            X.append(x)
            y.append(y_)
    return np.array(X), np.array(y)

# --- Daten & Modelle vorbereiten ---
import os
print("Lade Daten, Scaler und Modelle...")
raw_data = load_npz_data(DATA_DIR)
scaler = joblib.load(SCALER_PATH)
scaled_data = scaler.transform(raw_data)

X_all, y_all = create_sequences(scaled_data, LOOKBACK, HORIZON, EPISODE_LENGTH)
_, X_val, _, y_val = train_test_split(X_all, y_all, test_size=0.2, shuffle=True, random_state=42)

teacher = load_model(TEACHER_PATH, compile=False)
student = load_model(STUDENT_PATH, compile=False)

print("Berechne Vorhersagen...")
y_teacher = teacher.predict(X_val)
y_student = student.predict(X_val)

# --- Rücktransformation ---
def inverse_to_original(y_scaled):
    dummy = np.zeros((y_scaled.shape[0], NUM_TOTAL_INPUT_FEATURES))
    dummy[:, :NUM_OBS_FEATURES] = y_scaled
    return scaler.inverse_transform(dummy)[:, :NUM_OBS_FEATURES]

# Nur den ersten Zeitschritt aus dem vorhergesagten Horizont nehmen
y_true_1step = y_val[:, 0, :]
y_teacher_1step = y_teacher[:, 0, :]
y_student_1step = y_student[:, 0, :]

y_true_orig = inverse_to_original(y_true_1step)
y_teacher_orig = inverse_to_original(y_teacher_1step)
y_student_orig = inverse_to_original(y_student_1step)

# --- Plotten ---
N = 200  # Anzahl der Punkte im Plot

plt.figure(figsize=(15, 6))
plt.plot(y_true_orig[:N, obs_index], label="Ground Truth", color='black')
plt.plot(y_teacher_orig[:N, obs_index], label="Teacher (BiLSTM)", color='blue', linestyle='--')
plt.plot(y_student_orig[:N, obs_index], label="Student", color='red', linestyle='--')
plt.title(f"Vergleich: Ground Truth vs. Teacher vs. Student – Sensor {obs_index}")
plt.xlabel("Zeitindex (Validation)")
plt.ylabel("Chlorwert [mg/L]")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("comparison_teacher_student_obs3.png", dpi=300)
plt.show()
