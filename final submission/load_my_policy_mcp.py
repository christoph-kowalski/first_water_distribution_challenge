from tensorflow.keras.models import load_model
import joblib
from tensorflow.keras.losses import MeanSquaredError
from mpc_policy import MPCChlorinationPolicy

def load_policy(env):
    model = load_model(
        "train_data_100/chlorine_predictor_episodic_best_STUDENT_l12_h15steps_small_net_new.h5",
        compile=False
    )
    model.compile(optimizer='adam', loss=MeanSquaredError())
    scaler = joblib.load("train_data_100/data_scaler_episodic_l12_h15steps_biLSTM_big_net_new.gz")
    return MPCChlorinationPolicy(env, model, scaler)
