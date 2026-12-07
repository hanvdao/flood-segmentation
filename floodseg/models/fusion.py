"""Multimodal segmentation models: early, mid (gated) and late fusion of S1, S2 and DEM.

All models take the batch dict from floodseg.data.common (modality tensors + `avail`) and
return logits (B, n_classes, H, W). Missing modalities arrive as zeros with avail = 0:
  * early fusion sees zeros plus the availability flags as extra input channels;
  * mid fusion masks the missing modality out of a per-pixel softmax gate at every scale;
  * late fusion averages only the per-modality predictions that are present.
A Dropout2d before the head stays switchable at test time for MC dropout.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.common import CHANNELS, MODALITIES


def make_encoder(name: str, in_ch: int, pretrained: bool):
    import segmentation_models_pytorch as smp

    return smp.encoders.get_encoder(name, in_channels=in_ch, depth=5, weights="imagenet" if pretrained else None)


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNetDecoder(nn.Module):
    """Takes encoder features [f0 (stride 1), f1 (2), ..., f5 (32)] and returns stride-1 features."""

    def __init__(self, enc_channels: list[int], dec_channels=(256, 128, 64, 32, 16)):
        super().__init__()
        skips = list(enc_channels[1:-1])[::-1] + [0]  # f4, f3, f2, f1, then none
        cin = enc_channels[-1]
        self.blocks = nn.ModuleList()
        for skip, cout in zip(skips, dec_channels):
            self.blocks.append(ConvBlock(cin + skip, cout))
            cin = cout
        self.out_channels = dec_channels[-1]

    def forward(self, feats):
        x = feats[-1]
        skips = feats[1:-1][::-1]
        for i, block in enumerate(self.blocks):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            if i < len(skips):
                x = torch.cat([x, skips[i]], 1)
            x = block(x)
        return x


class Head(nn.Module):
    def __init__(self, cin, n_classes, dropout):
        super().__init__()
        self.drop = nn.Dropout2d(dropout)
        self.conv = nn.Conv2d(cin, n_classes, 1)

    def forward(self, x):
        return self.conv(self.drop(x))


def stack(batch, mods):
    return torch.cat([batch[m] for m in mods], 1)


class EarlyFusion(nn.Module):
    def __init__(self, modalities, n_classes=3, encoder="resnet34", pretrained=True, dropout=0.2, gate=None):
        super().__init__()
        self.mods = list(modalities)
        in_ch = sum(CHANNELS[m] for m in self.mods) + len(self.mods)  # + availability flags
        self.encoder = make_encoder(encoder, in_ch, pretrained)
        self.decoder = UNetDecoder(self.encoder.out_channels)
        self.head = Head(self.decoder.out_channels, n_classes, dropout)

    def forward(self, batch):
        x = stack(batch, self.mods)
        idx = [MODALITIES.index(m) for m in self.mods]
        flags = batch["avail"][:, idx][:, :, None, None].expand(-1, -1, *x.shape[-2:])
        return self.head(self.decoder(self.encoder(torch.cat([x, flags], 1))))


class GatedFusion(nn.Module):
    """Per-pixel softmax over modalities; unavailable modalities get zero weight.
    gated=False (ablation): no learned scores, every available modality gets equal weight
    (a masked mean), with the same projection afterwards."""

    def __init__(self, ch, n_mod, gated=True):
        super().__init__()
        self.gated = gated
        self.score = nn.ModuleList([nn.Conv2d(ch, 1, 1) for _ in range(n_mod)] if gated else [])
        self.proj = nn.Sequential(nn.Conv2d(ch, ch, 1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True))

    def forward(self, feats, avail):
        if self.gated:
            s = torch.cat([sc(f) for sc, f in zip(self.score, feats)], 1)  # (B, M, h, w)
        else:
            B, _, h, w_ = feats[0].shape
            s = feats[0].new_zeros(B, len(feats), h, w_)
        s = s.masked_fill(avail[:, :, None, None] < 0.5, -1e4)
        w = torch.softmax(s, 1)
        fused = sum(w[:, i:i + 1] * f for i, f in enumerate(feats))
        return self.proj(fused), w


class MidFusion(nn.Module):
    def __init__(self, modalities, n_classes=3, encoder="resnet34", pretrained=True, dropout=0.2, gate=True):
        super().__init__()
        self.mods = list(modalities)
        self.encoders = nn.ModuleDict({m: make_encoder(encoder, CHANNELS[m], pretrained) for m in self.mods})
        chs = self.encoders[self.mods[0]].out_channels
        # level 0 is the raw input (not used by the decoder), so fusion starts at level 1
        self.fuse = nn.ModuleList([nn.Identity()] + [GatedFusion(c, len(self.mods), gate) for c in chs[1:]])
        self.decoder = UNetDecoder(chs)
        self.head = Head(self.decoder.out_channels, n_classes, dropout)
        self.last_gates = None

    def forward(self, batch):
        idx = [MODALITIES.index(m) for m in self.mods]
        avail = batch["avail"][:, idx]
        per_mod = [self.encoders[m](batch[m]) for m in self.mods]
        fused, gates = [], []
        for level, f in enumerate(self.fuse):
            feats = [pm[level] for pm in per_mod]
            if level == 0:
                fused.append(feats[0])
                continue
            out, w = f(feats, avail)
            fused.append(out)
            gates.append(w.mean((2, 3)))
        self.last_gates = torch.stack(gates, 1).detach()  # (B, levels, M): which modality was trusted
        return self.head(self.decoder(fused))


class LateFusion(nn.Module):
    def __init__(self, modalities, n_classes=3, encoder="resnet34", pretrained=True, dropout=0.2, gate=None):
        super().__init__()
        self.mods = list(modalities)
        self.branches = nn.ModuleDict()
        for m in self.mods:
            enc = make_encoder(encoder, CHANNELS[m], pretrained)
            dec = UNetDecoder(enc.out_channels)
            self.branches[m] = nn.ModuleDict({"enc": enc, "dec": dec, "head": Head(dec.out_channels, n_classes, dropout)})

    def forward(self, batch):
        idx = [MODALITIES.index(m) for m in self.mods]
        avail = batch["avail"][:, idx]
        logits = torch.stack([self.branches[m]["head"](self.branches[m]["dec"](self.branches[m]["enc"](batch[m])))
                              for m in self.mods], 1)  # (B, M, C, H, W)
        w = avail / avail.sum(1, keepdim=True).clamp(min=1)
        # average log-probabilities of present modalities (product of experts)
        return (F.log_softmax(logits, 2) * w[:, :, None, None, None]).sum(1)


FUSION = {"early": EarlyFusion, "mid": MidFusion, "late": LateFusion}


def build_model(cfg: dict) -> nn.Module:
    m = cfg["model"]
    return FUSION[m["fusion"]](m["modalities"], m.get("n_classes", 3), m.get("encoder", "resnet34"),
                               m.get("pretrained", True), m.get("dropout", 0.2), m.get("gate", True))


def enable_mc_dropout(model: nn.Module) -> None:
    model.eval()
    for mod in model.modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout2d)):
            mod.train()


def modality_dropout(batch: dict, mods: list[str], p: float, generator=None) -> dict:
    """Training-time robustness: drop each modality with probability p (per sample), keeping
    at least one present. Dropped modalities are zeroed and flagged unavailable."""
    if p <= 0:
        return batch
    B = batch["avail"].shape[0]
    idx = [MODALITIES.index(m) for m in mods]
    keep = torch.rand(B, len(idx), generator=generator, device=batch["avail"].device) >= p
    present = batch["avail"][:, idx] > 0.5
    keep = keep & present
    none = ~keep.any(1)
    if none.any():  # restore one present modality at random
        for b in torch.nonzero(none).flatten().tolist():
            cand = torch.nonzero(present[b]).flatten()
            if len(cand):
                keep[b, cand[torch.randint(len(cand), (1,)).item()]] = True
    out = dict(batch)
    out["avail"] = batch["avail"].clone()
    for j, m in enumerate(mods):
        k = keep[:, j].float()
        out[m] = batch[m] * k[:, None, None, None]
        out["avail"][:, idx[j]] = k * batch["avail"][:, idx[j]]
    return out
