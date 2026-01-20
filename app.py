import streamlit as st
import torch
from PIL import Image
import librosa
import numpy as np
from torchvision import transforms

# Import your models
from models.autoencoder import AutoEncoder
from models.audio_autoencoder import AudioAutoEncoder
from models.fusion_model import FusionBrain

# -------------------------
# Page Config & Theme
# -------------------------
st.set_page_config(
    page_title="🌐 No-Language AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
body {
    background-color: #0E1117;
    color: #F5F5F5;
}
.stButton>button {
    background-color: #4B6BFB;
    color: white;
    font-size: 16px;
    height: 3em;
}
.stFileUploader>div>div>div>input {
    color: #F5F5F5;
}
</style>
""", unsafe_allow_html=True)

# -------------------------
# Load Models
# -------------------------
@st.cache_resource
def load_models():
    vision_model = AutoEncoder(latent_dim=512)
    audio_model = AudioAutoEncoder(latent_dim=512)
    fusion_model = FusionBrain()  # no args required
    vision_model.eval()
    audio_model.eval()
    fusion_model.eval()
    return vision_model, audio_model, fusion_model

vision_model, audio_model, fusion_model = load_models()

# -------------------------
# Title
# -------------------------
st.title("🌐 No-Language AI: Vision + Audio Fusion")
st.write("Upload an image and an audio file to see the shared meaning vector and meaning score.")

# -------------------------
# Layout: 2 Columns for Upload
# -------------------------
col1, col2 = st.columns(2)

with col1:
    uploaded_image = st.file_uploader("Upload Image 🖼️", type=["png", "jpg", "jpeg"])
    if uploaded_image:
        st.image(uploaded_image, caption="Uploaded Image", use_column_width=True)

with col2:
    uploaded_audio = st.file_uploader("Upload Audio 🎵", type=["wav", "mp3"])
    if uploaded_audio:
        st.audio(uploaded_audio, format="audio/wav")

# -------------------------
# Button to Generate Shared Meaning
# -------------------------
if st.button("Generate Shared Meaning 🧠"):

    if uploaded_image is None or uploaded_audio is None:
        st.error("⚠️ Please upload both image and audio files!")
    else:
        # ----------- Process Image -----------
        img = Image.open(uploaded_image).convert("L").resize((28, 28))
        img_tensor = transforms.ToTensor()(img).unsqueeze(0)

        with torch.no_grad():
            vision_latent = vision_model(img_tensor)

        # ----------- Process Audio -----------
        audio, sr = librosa.load(uploaded_audio, sr=22050)
        spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=64)
        spec = librosa.power_to_db(spec)
        spec_tensor = torch.tensor(spec).unsqueeze(0).unsqueeze(0).float()

        with torch.no_grad():
            audio_latent = audio_model(spec_tensor)

        # ----------- Fusion -----------
        with torch.no_grad():
            shared_meaning = fusion_model(vision_latent, audio_latent)

        # ----------- Display Metrics -----------
        st.subheader("🔹 Latent Representations")
        col3, col4, col5 = st.columns(3)
        col3.metric("Vision Latent", str(vision_latent.shape))
        col4.metric("Audio Latent", str(audio_latent.shape))
        col5.metric("Shared Meaning", str(shared_meaning.shape))

        # ----------- Meaning Score -----------
        meaning_score = torch.cosine_similarity(vision_latent, audio_latent).item()
        if meaning_score > 0.7:
            verdict = "Strong Multimodal Alignment 🟢"
        elif meaning_score > 0.4:
            verdict = "Moderate Alignment 🟡"
        else:
            verdict = "Weak Alignment 🔴"

        st.subheader("🧠 Meaning Score")
        st.write(f"Score: **{round(meaning_score,3)}**")
        st.write(f"Verdict: **{verdict}**")

        # ----------- Bar Graph -----------
        st.subheader("📊 Shared Meaning Vector")
        st.bar_chart(shared_meaning[0].numpy())

        # ----------- Sample first 10 values -----------
        st.subheader("🔹 Sample Shared Meaning Vector (first 10 values)")
        st.write(shared_meaning[0][:10].numpy())

        # ----------- Optional: Spectrogram Preview -----------
        st.subheader("🎶 Audio Spectrogram")
        st.image(spec, caption="Mel-Spectrogram", use_column_width=True, clamp=True)
