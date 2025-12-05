from env import WaterChlorinationEnv
from control_policy import ChlorinationControlPolicy

from rule_based_policy import PredictiveLeakResponsePolicy
def load_policy(env: WaterChlorinationEnv) -> ChlorinationControlPolicy:
    base_injection = [250, 12.5, 12.5, 12.5, 12.5]
    routing_table = {
        0: [0, 4], 1: [0, 1], 2: [2, 4], 3: [0, 3], 4: [0, 4],
        5: [0, 1], 6: [0, 1], 7: [2, 4], 8: [0, 1], 9: [0, 4],
        10: [0, 4], 11: [0, 2], 12: [0, 2], 13: [0, 4], 14: [0, 4],
        15: [0, 4], 16: [0, 4],
    }
    scaler_path = "data_scaler_episodic_l12_h15steps_biLSTM_big_net_new.gz"
    model_path = "chlorine_predictor_episodic_best_STUDENT_l12_h15steps_small_net_new.h5"
    my_policy = PredictiveLeakResponsePolicy(env, base_injection, routing_table, scaler_path, model_path)
    return my_policy
