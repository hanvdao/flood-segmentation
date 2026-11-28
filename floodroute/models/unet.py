"""U-Net models with dropout that stays switchable at test time (MC dropout).

Two backbones:
  * "unet_small": a self-contained U-Net (no downloads), used in tests and as a light baseline.
  * "smp:<encoder>": segmentation_models_pytorch U-Net, e.g. "smp:resnet34" with ImageNet
    weights; the 6-channel pre+post input is handled by smp's in_channels adaptation.

Output: logits of shape (B, sum(head_classes), H, W); split with `split_heads`.
For SpaceNet 8 the heads are roads (3 classes) and buildings (3 classes).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout, p):
    layers = [
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    ]
    if p > 0:
        layers.append(nn.Dropout2d(p))
    return nn.Sequential(*layers)


class SmallUNet(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, width: int = 32, dropout: float = 0.2):
        super().__init__()
        w = [width * m for m in (1, 2, 4, 8, 16)]
        self.enc = nn.ModuleList()
        c = in_ch
        for i, wi in enumerate(w):
            self.enc.append(_block(c, wi, dropout if i >= 3 else 0.0))
            c = wi
        self.up = nn.ModuleList([nn.ConvTranspose2d(w[i], w[i - 1], 2, stride=2) for i in range(4, 0, -1)])
        self.dec = nn.ModuleList([_block(w[i - 1] * 2, w[i - 1], dropout) for i in range(4, 0, -1)])
        self.head = nn.Conv2d(w[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < 4:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for up, dec in zip(self.up, self.dec):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], 1))
        return self.head(x)


class SMPWithDropout(nn.Module):
    def __init__(self, encoder: str, in_ch: int, out_ch: int, dropout: float, pretrained: bool):
        super().__init__()
        import segmentation_models_pytorch as smp

        self.net = smp.Unet(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                            in_channels=in_ch, classes=out_ch)
        # Dropout before the segmentation head so MC dropout has something to sample.
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        feats = self.net.encoder(x)
        dec = self.net.decoder(feats) if _decoder_takes_list() else self.net.decoder(*feats)
        return self.net.segmentation_head(self.drop(dec))


def _decoder_takes_list() -> bool:
    import segmentation_models_pytorch as smp

    major, minor = (int(v) for v in smp.__version__.split(".")[:2])
    return (major, minor) >= (0, 5)


def build_model(backbone: str, in_ch: int, head_classes: list[int], dropout: float = 0.2,
                pretrained: bool = True, width: int = 32) -> nn.Module:
    out_ch = sum(head_classes)
    if backbone == "unet_small":
        return SmallUNet(in_ch, out_ch, width=width, dropout=dropout)
    if backbone.startswith("smp:"):
        return SMPWithDropout(backbone[4:], in_ch, out_ch, dropout, pretrained)
    raise ValueError(f"Unknown backbone {backbone}")


def split_heads(logits: torch.Tensor, head_classes: list[int]) -> list[torch.Tensor]:
    return list(torch.split(logits, head_classes, dim=1))


def enable_mc_dropout(model: nn.Module) -> None:
    """Eval mode for BatchNorm, train mode for dropout layers."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.train()
