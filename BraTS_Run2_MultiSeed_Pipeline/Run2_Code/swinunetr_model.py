import torch
import torch.nn as nn
from typing import Optional
from torch.utils.checkpoint import checkpoint as _ckpt
from monai.networks.nets import SwinUNETR
from timm.layers import DropPath


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def kaiming_init(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, (nn.Conv3d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.GroupNorm, nn.LayerNorm)):
            if getattr(m, "weight", None) is not None:
                nn.init.ones_(m.weight)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)


class CBAM3D(nn.Module):
    def __init__(self, channels, reduction=8, kernel_size=7):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv3d(channels, reduced, 1, bias=False),
            nn.GELU(),
            nn.Conv3d(reduced, channels, 1, bias=False),
        )
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        self.channel_gate = nn.Sigmoid()
        self.spatial = nn.Sequential(
            nn.Conv3d(2, 1, kernel_size, padding=kernel_size // 2, bias=False),
            nn.GroupNorm(1, 1),
            nn.Sigmoid()
        )
        self.gamma_c = nn.Parameter(torch.zeros(1))
        self.gamma_s = nn.Parameter(torch.zeros(1))
        self.out_norm = nn.GroupNorm(8, channels)

    def forward(self, x):
        avg = self.mlp(self.avg_pool(x))
        max_ = self.mlp(self.max_pool(x))
        ch_att = self.channel_gate(avg + max_)
        x_c = x * (1 + self.gamma_c * ch_att)
        sa_in = torch.cat([x_c.mean(1, True), x_c.max(1, True)[0]], 1)
        sp_att = self.spatial(sa_in)
        x_s = x_c * (1 + self.gamma_s * sp_att)
        return self.out_norm(x + x_s)


class SepConv3D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, groups=8):
        super().__init__()
        self.depthwise = nn.Conv3d(in_ch, in_ch, kernel_size, stride,
                                   padding=kernel_size // 2, groups=in_ch, bias=False)
        self.pointwise = nn.Conv3d(in_ch, out_ch, 1, bias=False)
        self.norm = nn.GroupNorm(groups, out_ch)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return self.act(self.norm(x))


class DecoderBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, drop_path=0.0, use_cbam=True):
        super().__init__()
        self.conv1 = SepConv3D(in_ch, out_ch)
        self.conv2 = SepConv3D(out_ch, out_ch)
        self.cbam = CBAM3D(out_ch) if use_cbam else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.proj = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.out_norm = nn.GroupNorm(8, out_ch)
        self.act = nn.GELU()
        kaiming_init(self)

    def forward(self, x):
        res = self.proj(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.cbam(x)
        x = res + self.drop_path(x)
        return self.act(self.out_norm(x))


class SwinUNETRHybridX(nn.Module):
    def __init__(self, in_channels=4, out_channels=4, feature_size=48,
                 deep_supervision=True, drop_path_rate=0.2, use_checkpoint=True,
                 full_res_head=True, checkpoint_decoder=True):
        super().__init__()




        self.checkpoint_decoder = checkpoint_decoder

        self.encoder = SwinUNETR(
            in_channels=in_channels, out_channels=out_channels,
            feature_size=feature_size, use_checkpoint=use_checkpoint,
        )
        if hasattr(self.encoder, "conv_out"):
            self.encoder.conv_out = nn.Identity()

        F = feature_size
        c_e1, c_e2, c_e3, c_e4, c_bn = F, 2 * F, 4 * F, 8 * F, 16 * F


        self.proj_bottleneck = nn.Conv3d(c_bn, c_e4, kernel_size=1, bias=False)
        nn.init.kaiming_normal_(self.proj_bottleneck.weight, nonlinearity="relu")

        self.dec4 = DecoderBlock3D(c_e4, c_e3, drop_path_rate / 2)
        self.dec3 = DecoderBlock3D(c_e3, c_e2, drop_path_rate / 4)
        self.dec2 = DecoderBlock3D(c_e2, c_e1, drop_path_rate / 8)
        self.dec1 = DecoderBlock3D(c_e1, c_e1 // 2, drop_path_rate / 16)







        self.full_res_head = full_res_head
        if full_res_head:
            self.stem_proj = nn.Conv3d(F, c_e1 // 2, kernel_size=1, bias=False)
            nn.init.kaiming_normal_(self.stem_proj.weight, nonlinearity="relu")
            self.dec0 = DecoderBlock3D(c_e1 // 2, c_e1 // 2, 0.0, use_cbam=False)

        self.final = nn.Conv3d(c_e1 // 2, out_channels, 1)

        self.deep_supervision = deep_supervision
        if deep_supervision:
            self.aux1 = nn.Conv3d(c_e3, out_channels, 1)
            self.aux2 = nn.Conv3d(c_e2, out_channels, 1)

        for m in [self.dec4, self.dec3, self.dec2, self.dec1, self.final]:
            kaiming_init(m)
        if deep_supervision:
            kaiming_init(self.aux1)
            kaiming_init(self.aux2)

    @staticmethod
    def _up_to(src, tgt):
        if src.shape[2:] != tgt.shape[2:]:
            return nn.functional.interpolate(src, size=tgt.shape[2:],
                                             mode="trilinear", align_corners=False)
        return src

    def _run(self, fn, *args):
        if self.checkpoint_decoder and self.training and torch.is_grad_enabled():
            return _ckpt(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward(self, x):
        swin = self.encoder.swinViT
        e1 = self._run(swin.patch_embed, x)
        e2 = e1
        for blk in getattr(swin, "layers1", []):
            e2 = blk(e2)
        e3 = e2
        for blk in getattr(swin, "layers2", []):
            e3 = blk(e3)
        e4 = e3
        for blk in getattr(swin, "layers3", []):
            e4 = blk(e4)
        bottleneck = e4
        for blk in getattr(swin, "layers4", []):
            bottleneck = blk(bottleneck)

        up = self._up_to
        b = up(self.proj_bottleneck(bottleneck), e4)
        d4 = self._run(lambda a, s: self.dec4(a + s), b, e4)
        d3 = self._run(lambda a, s: self.dec3(up(a, s) + s), d4, e3)
        d2 = self._run(lambda a, s: self.dec2(up(a, s) + s), d3, e2)
        d1 = self._run(lambda a, s: self.dec1(up(a, s) + s), d2, e1)
        if self.full_res_head:

            e0 = self._run(lambda inp: self.stem_proj(self.encoder.encoder1(inp)), x)
            out = self._run(lambda d, s: self.final(self.dec0(up(d, s) + s)), d1, e0)
        else:
            out = self.final(d1)

        if self.deep_supervision:
            return out, self.aux1(d4), self.aux2(d3)
        return out


def get_swinunetr_hybrid(in_channels=None, out_channels=4, feature_size=48,
                         deep_supervision=True, device: Optional[torch.device] = None,
                         full_res_head=None, checkpoint_decoder=None):
    if in_channels is None:
        try:
            from config import IN_CHANNELS as in_channels
        except Exception:
            in_channels = 4
    if full_res_head is None:
        try:
            from config import FULL_RES_HEAD as full_res_head
        except Exception:
            full_res_head = True
    if checkpoint_decoder is None:
        try:
            from config import GRAD_CHECKPOINT_DECODER as checkpoint_decoder
        except Exception:
            checkpoint_decoder = True
    model = SwinUNETRHybridX(in_channels=in_channels, out_channels=out_channels,
                             feature_size=feature_size, deep_supervision=deep_supervision,
                             full_res_head=full_res_head,
                             checkpoint_decoder=checkpoint_decoder)
    if device is not None:
        model.to(device)
    return model


def load_checkpoint(model: nn.Module, path: str, map_location="cpu", verbose=True):
    sd = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(sd, dict):
        for k in ("state_dict", "model", "ema"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    own = model.state_dict()
    ok, skipped, expanded = {}, [], []
    for k, v in sd.items():
        if k not in own:
            skipped.append(k)
        elif own[k].shape == v.shape:
            ok[k] = v
        elif (v.ndim == own[k].ndim and v.ndim >= 2 and v.shape[0] == own[k].shape[0]
              and v.shape[2:] == own[k].shape[2:] and v.shape[1] < own[k].shape[1]):




            w = torch.zeros_like(own[k])
            w[:, :v.shape[1]] = v
            ok[k] = w
            expanded.append(k)
        else:
            skipped.append(k)
    missing = [k for k in own if k not in ok]
    model.load_state_dict(ok, strict=False)
    if verbose:
        print(f"[ckpt] loaded {len(ok)}/{len(own)} tensors from {path}")
        if missing:
            print(f"[ckpt] {len(missing)} new/uninitialised tensors (e.g. {missing[:3]})")
        if expanded:
            print(f"[ckpt] {len(expanded)} input layers expanded to new channel count: {expanded}")
        if skipped:
            print(f"[ckpt] {len(skipped)} checkpoint tensors skipped (shape/name mismatch, e.g. {skipped[:3]})")
    return len(ok), missing, skipped


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_swinunetr_hybrid(4, 4, 48, device=device)
    x = torch.randn(1, 4, 64, 64, 64, device=device)
    with torch.no_grad():
        y = model(x)
    print("Output:", [t.shape for t in y] if isinstance(y, tuple) else y.shape)
    print(f"Params: {count_parameters(model)/1e6:.2f} M")
