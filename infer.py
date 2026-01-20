import torch
import librosa
from models.audio_autoencoder import AudioAutoEncoder

audio, sr = librosa.load("data/audio/test.wav")
spec = librosa.feature.melspectrogram(y=audio, sr=sr)
spec = torch.tensor(spec).unsqueeze(0).unsqueeze(0).float()

model = AudioAutoEncoder()
model.load_state_dict(torch.load("audio_model.pth"))
model.eval()

with torch.no_grad():
    meaning = model.encoder(spec)

print("Audio Meaning Vector Shape:", meaning.shape)
