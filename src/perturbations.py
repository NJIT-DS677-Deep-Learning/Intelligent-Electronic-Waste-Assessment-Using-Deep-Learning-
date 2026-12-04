import torch

class AddGaussianNoise:

    def __init__(self,std):

        self.std = std

    def __call__(
        self,
        tensor
    ):

        noise = (
            torch.randn_like(tensor)
            * self.std
        )

        return torch.clamp(
            tensor + noise,
            0,
            1
        )
