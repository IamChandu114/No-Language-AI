import torch
import numpy as np
from sklearn.cluster import KMeans

from models.autoencoder import AutoEncoder
from models.audio_autoencoder import AudioAutoEncoder
from models.fusion_model import FusionBrain
from reasoning.anomaly_detection import AnomalyDetector

# -------------------------
# LOAD MODELS
# -------------------------
vision_model = AutoEncoder()
audio_model = AudioAutoEncoder()
fusion_model = FusionBrain()

vision_model.eval()
audio_model.eval()
fusion_model.eval()

# -------------------------
# DUMMY INPUT (FOR TESTING)
# -------------------------
vision_latent = torch.randn(1, 512)
audio_latent = torch.randn(1, 512)

# -------------------------
# SHARED MEANING (THIS WAS MISSING)
# -------------------------
with torch.no_grad():
    shared_meaning = fusion_model(vision_latent, audio_latent)

# -------------------------
# KMEANS CLUSTERING
# -------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(shared_meaning.numpy())

# -------------------------
# ANOMALY DETECTION
# -------------------------
detector = AnomalyDetector(threshold=5.0)

is_anomaly, distance = detector.detect(
    shared_meaning.numpy(),
    kmeans.cluster_centers_[clusters[0]]
)

# -------------------------
# OUTPUT
# -------------------------
print("Shared Meaning Shape:", shared_meaning.shape)
print("Cluster ID:", clusters[0])
print("Distance:", distance)

if is_anomaly:
    print("🚨 Anomaly Detected")
else:
    print("✅ Normal Pattern")
