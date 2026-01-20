import torch
import torch.nn as nn

class AutoEncoder(nn.Module):
    def __init__(self, latent_dim=512):
        super().__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),  # [batch, 32, H/2, W/2]
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), # [batch, 64, H/4, W/4]
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((7,7)),               # always 7x7
            nn.Flatten(),
            nn.Linear(64*7*7, latent_dim),
            nn.ReLU()
        )

        # Decoder (optional)
        self.decoder_fc = nn.Linear(latent_dim, 64*7*7)
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        return z

    def reconstruct(self, z):
        x = self.decoder_fc(z)
        x = x.view(-1, 64, 7, 7)
        x = self.decoder_conv(x)
        return x
