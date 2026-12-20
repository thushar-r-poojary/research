import torch
import torch.nn as nn
import torch.nn.functional as F


class SRCNN(nn.Module):
    """
    SRCNN single-image super-resolution baseline (Dong et al., 2016).
    Expects bicubic-upsampled input in HR space, OR upsamples LR internally via bicubic
    so it shares the exact same (lr1) -> (hr) interface as other models.
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1, scale: int = 3):
        super().__init__()
        self.scale = scale
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=9, padding=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=5, padding=2),
        )

    def forward(self, lr1: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(lr1, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return self.net(up)


class _EDSRResBlock(nn.Module):
    def __init__(self, channels: int = 64, res_scale: float = 0.1):
        super().__init__()
        self.res_scale = res_scale
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x) * self.res_scale


class EDSR(nn.Module):
    """
    EDSR-style single-image super-resolution baseline (Lim et al., 2017).
    No BatchNorm layers, residual scaling 0.1, PixelShuffle upsampler, and global bicubic skip.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        num_features: int = 64,
        num_blocks: int = 16,
        scale: int = 3,
        res_scale: float = 0.1,
    ):
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(in_channels, num_features, kernel_size=3, padding=1)
        self.body = nn.Sequential(*[_EDSRResBlock(num_features, res_scale=res_scale) for _ in range(num_blocks)])
        self.body_tail = nn.Conv2d(num_features, num_features, kernel_size=3, padding=1)

        if scale == 2:
            self.up = nn.Sequential(
                nn.Conv2d(num_features, num_features * 4, kernel_size=3, padding=1),
                nn.PixelShuffle(2),
            )
        elif scale == 3:
            self.up = nn.Sequential(
                nn.Conv2d(num_features, num_features * 9, kernel_size=3, padding=1),
                nn.PixelShuffle(3),
            )
        elif scale == 4:
            self.up = nn.Sequential(
                nn.Conv2d(num_features, num_features * 4, kernel_size=3, padding=1),
                nn.PixelShuffle(2),
                nn.Conv2d(num_features, num_features * 4, kernel_size=3, padding=1),
                nn.PixelShuffle(2),
            )
        else:
            raise ValueError(f"Unsupported scale factor: {scale}. Use 2, 3, or 4.")

        self.tail = nn.Conv2d(num_features, out_channels, kernel_size=3, padding=1)

    def forward(self, lr1: torch.Tensor) -> torch.Tensor:
        feat = self.head(lr1)
        feat = feat + self.body_tail(self.body(feat))
        res = self.tail(self.up(feat))
        base = F.interpolate(lr1, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return res + base


class EDSRDual(EDSR):
    """
    2-frame EDSR baseline for isolating the gain of TCAF fusion over simple input concatenation.
    Concatenates (lr1, lr2) along channels at the input and keeps the global bicubic skip on lr1.
    """

    def __init__(
        self,
        out_channels: int = 1,
        num_features: int = 64,
        num_blocks: int = 16,
        scale: int = 3,
        res_scale: float = 0.1,
    ):
        super().__init__(
            in_channels=2,
            out_channels=out_channels,
            num_features=num_features,
            num_blocks=num_blocks,
            scale=scale,
            res_scale=res_scale,
        )

    def forward(self, lr1: torch.Tensor, lr2: torch.Tensor) -> torch.Tensor:
        x = torch.cat([lr1, lr2], dim=1)
        feat = self.head(x)
        feat = feat + self.body_tail(self.body(feat))
        res = self.tail(self.up(feat))
        base = F.interpolate(lr1, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return res + base
