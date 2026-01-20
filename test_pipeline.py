import torch
from PIL import Image
import librosa
from torchvision import transforms
import matplotlib.pyplot as plt
import numpy as np

from models.autoencoder import AutoEncoder
from models.audio_autoencoder import AudioAutoEncoder
from models.fusion_model import FusionBrain

# -------------------------
# Load models
# -------------------------
vision_model = AutoEncoder(latent_dim=512)
audio_model = AudioAutoEncoder(latent_dim=512)

# 🔧 FIX: FusionBrain takes NO keyword args
fusion_model = FusionBrain()

vision_model.eval()
audio_model.eval()
fusion_model.eval()

# -------------------------
# Load image
# -------------------------
img = Image.open("data/images/sample.png").convert("L").resize((28, 28))
img_tensor = transforms.ToTensor()(img).unsqueeze(0)

with torch.no_grad():
    vision_latent = vision_model(img_tensor)

print("Vision Latent Shape:", vision_latent.shape)

# -------------------------
# Load audio
# -------------------------
audio, sr = librosa.load("data/audio/sample.wav", sr=22050)
spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=64)
spec = librosa.power_to_db(spec)
spec_tensor = torch.tensor(spec).unsqueeze(0).unsqueeze(0).float()

with torch.no_grad():
    audio_latent = audio_model(spec_tensor)

print("Audio Latent Shape:", audio_latent.shape)

# -------------------------
# Fusion (Shared Meaning)
# -------------------------
with torch.no_grad():
    shared_meaning = fusion_model(vision_latent, audio_latent)

print("Shared Meaning Shape:", shared_meaning.shape)
print(
    "Sample Shared Meaning Vector (first 5 values):",
    shared_meaning[0][:5].numpy()
)

# -------------------------
# Meaning / Consistency Score
# -------------------------
meaning_score = torch.cosine_similarity(
    vision_latent, audio_latent
).item()

if meaning_score > 0.7:
    verdict = "Strong Multimodal Alignment"
elif meaning_score > 0.4:
    verdict = "Moderate Alignment"
else:
    verdict = "Weak Alignment"

print("\n🧠 MULTIMODAL AI RESULT")
print("Meaning Score:", round(meaning_score, 3))
print("Verdict:", verdict)

# -------------------------
# Bar Graph Visualization
# -------------------------
shared_np = shared_meaning.squeeze().numpy()

plt.figure(figsize=(10, 4))
plt.bar(range(len(shared_np)), shared_np)
plt.title("Shared Meaning Representation (Vision + Audio)")
plt.xlabel("Latent Dimension")
plt.ylabel("Activation Value")
plt.tight_layout()
plt.show()
