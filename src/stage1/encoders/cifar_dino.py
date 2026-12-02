import torch
from torch import nn

from nanodino.export import load_backbone

from . import register_encoder

# Per-channel pixel mean / std that nanoDINO normalizes with, by the dataset recorded in the checkpoint (configs/*.yaml there)
PIXEL_STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}


@register_encoder()
class CifarDinoViT(nn.Module):
    """Frozen nanoDINO teacher backbone (ViT-Tiny/4, 32x32 -> 8x8 patch tokens of dim 192).

    ``normalize=True`` drops the final LayerNorm's affine, as ``Dinov2withNorm`` does for the official RAE.
    Returns patch tokens only (CLS and register tokens are dropped).
    ``layers`` (0-based block indices) averages the final-LayerNorm patch tokens of several blocks, as RAEv2's
    ``DINOv2MultiLayerSimpleAddEncoder`` (https://github.com/nanovisionx/RAEv2, CC BY-NC 4.0); None = last block only.
    """

    def __init__(self, ckpt_path: str, normalize: bool = True, layers: list[int] | None = None):
        super().__init__()
        self.encoder, self.meta = load_backbone(ckpt_path)
        self.image_mean, self.image_std = PIXEL_STATS[self.meta["dataset"]]  # the stats nanoDINO trained with
        if normalize:
            self.encoder.norm = nn.LayerNorm(self.encoder.embed_dim, eps=self.encoder.norm.eps, elementwise_affine=False)
        self.encoder.requires_grad_(False)
        self.patch_size = self.encoder.patch_size
        self.hidden_size = self.encoder.embed_dim
        self.layers = None if layers is None else sorted(int(i) for i in layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.layers is None:
            return self.encoder.forward_features(x)["patch_tokens"]
        e, r, outs = self.encoder, self.encoder.num_register_tokens, []
        h = e.prepare_tokens(x)
        for i, blk in enumerate(e.blocks[: self.layers[-1] + 1]):
            h = blk(h)
            if i in self.layers:
                outs.append(e.norm(h)[:, 1 + r :])
        return torch.stack(outs).mean(0)
