import numpy as np

class AnomalyDetector:
    def __init__(self, threshold=5.0):
        self.threshold = threshold

    def detect(self, shared_meaning, cluster_center):
        distance = np.linalg.norm(shared_meaning - cluster_center)
        is_anomaly = distance > self.threshold
        return is_anomaly, distance
