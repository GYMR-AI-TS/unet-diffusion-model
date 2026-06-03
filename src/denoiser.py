from unet_diffusion_model.models.unet import UNet
from unet_diffusion_model.noiser import linear_noise_schedule
import numpy as np
import torch

timesteps = 1000
model = UNet()
betas, alpha_bars = linear_noise_schedule(10e-4, 0.02, timesteps)


def denoise(noised_image, t, betas, alpha_bars):
    x_t = noised_image
    for step in range(t, 0, -1):
        noise = model(x_t, step)
        x0_pred = (
            (x_t - np.sqrt(1 - alpha_bars[step]) * noise) 
            / np.sqrt(alpha_bars[step])
        )
        mu = ((
            (np.sqrt(alpha_bars[step - 1]) * betas[step])
            / (1 - alpha_bars[step]) 
            * x0_pred
        )
        + (
            (np.sqrt(1 - betas[step]) * (1 - alpha_bars[step - 1])) 
            / (1 - alpha_bars[step]) * x_t
        ))
        x_t = mu + np.sqrt(betas[step]) * torch.randn_like(x_t)