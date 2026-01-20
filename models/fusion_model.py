import torch
import torch.nn as nn

class FusionBrain(nn.Module):
    def __init__(self, input_size=1024, output_size=64):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, output_size),
            nn.ReLU()
        )

    def forward(self, vision_latent, audio_latent):
        combined = torch.cat([vision_latent, audio_latent], dim=1)
        return self.fc(combined)
