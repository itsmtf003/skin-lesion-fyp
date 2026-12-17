"""E03 proposed model: Hybrid EfficientNet-B0 + ViT-Small.

Structure, step by step:
1. Input B x 3 x 224 x 224.
2. EfficientNet-B0, with its head removed, gives final features B x 1280 x 7 x 7.
3. A 1x1 convolution projects 1280 channels to 384.
4. Flatten the 7x7 grid to 49 spatial tokens, each width 384.
5. A ViT-Small encoder runs on those tokens. The pretrained class token is
   kept, and the pretrained 14x14 positional grid is interpolated to 7x7.
   This interpolation is documented here because it is a change from the
   base paper, not a claim that the base paper did it this way.
6. After encoding, remove the class token. Reshape the 49 tokens to B x 384 x 7 x 7.
7. A 3x3 convolution refines 384 to 256 channels, with normalisation and GELU.
8. Global average pooling, then an MLP head, gives B x 4 logits.

Pretrained weights: EfficientNet-B0 and the ViT-Small encoder load from timm
when available. The 1x1 projection, the refinement convolution, and the MLP
head are new layers and are initialised from scratch. Their initialisation is
recorded in the run folder at training time.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _interpolate_pos_encoding(pos_embed, target_grid=7):
    """Interpolate a ViT positional embedding from 14x14 to target_grid x target_grid.

    pos_embed shape is (1, 1 + 14*14, width). The first token is the class token
    and is kept as it is. The other 196 tokens are reshaped to 14x14, resized
    with bicubic interpolation, then flattened back to target_grid*target_grid.
    Returns (1, 1 + target_grid*target_grid, width).
    """
    assert pos_embed.dim() == 3, f"Expected 3D pos embed, got {tuple(pos_embed.shape)}"
    cls_token = pos_embed[:, :1, :]
    grid_tokens = pos_embed[:, 1:, :]
    num_tokens = grid_tokens.shape[1]
    old_grid = int(math.sqrt(num_tokens))
    assert old_grid * old_grid == num_tokens, f"Pos grid is not square: {num_tokens} tokens"
    width = grid_tokens.shape[2]
    grid = grid_tokens.reshape(1, old_grid, old_grid, width).permute(0, 3, 1, 2)
    resized = F.interpolate(grid, size=(target_grid, target_grid), mode="bicubic", align_corners=False)
    flat = resized.permute(0, 2, 3, 1).reshape(1, target_grid * target_grid, width)
    return torch.cat([cls_token, flat], dim=1)


class HybridEfficientNetViT(nn.Module):
    """EfficientNet-B0 features, ViT-Small encoder, conv refinement, MLP head."""

    def __init__(self, num_classes=4, pretrained=True, proj_dim=384, refine_dim=256):
        super().__init__()
        import timm

        self.proj_dim = proj_dim
        self.refine_dim = refine_dim
        self.num_classes = num_classes

        # CNN backbone, head removed. forward_features gives B x 1280 x 7 x 7.
        self.cnn = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
        # ViT-Small, used for its encoder blocks and positional embedding only.
        # num_classes=0 removes its head; we add our own head below.
        self.vit = timm.create_model("vit_small_patch16_224", pretrained=pretrained, num_classes=0)

        self.projection = nn.Conv2d(1280, proj_dim, kernel_size=1)
        self.refinement = nn.Sequential(
            nn.Conv2d(proj_dim, refine_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, refine_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(refine_dim, refine_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(refine_dim, num_classes),
        )

    def forward(self, x):
        assert x.dim() == 4 and x.shape[1] == 3, f"Expected B x 3 x 224 x 224, got {tuple(x.shape)}"
        batch = x.shape[0]

        # Step 2: CNN features.
        feats = self.cnn.forward_features(x)
        assert feats.shape[1:] == (1280, 7, 7), f"Expected B x 1280 x 7 x 7, got {tuple(feats.shape)}"

        # Step 3 and 4: project and flatten to 49 tokens.
        projected = self.projection(feats)
        assert projected.shape[1:] == (self.proj_dim, 7, 7), f"Projection failed: {tuple(projected.shape)}"
        tokens = projected.flatten(2).transpose(1, 2)
        assert tokens.shape[1:] == (49, self.proj_dim), f"Expected B x 49 x 384, got {tuple(tokens.shape)}"

        # Step 5: add class token and interpolated positional embedding, run encoder.
        cls_token = self.vit.cls_token.expand(batch, -1, -1)
        pos_embed = _interpolate_pos_encoding(self.vit.pos_embed, target_grid=7)
        assert pos_embed.shape[1:] == (50, self.proj_dim), f"Pos embed failed: {tuple(pos_embed.shape)}"
        encoded_input = torch.cat([cls_token, tokens], dim=1) + pos_embed
        encoded = self.vit.blocks(encoded_input)
        encoded = self.vit.norm(encoded)

        # Step 6: drop the class token, reshape to B x 384 x 7 x 7.
        spatial = encoded[:, 1:, :].transpose(1, 2).reshape(batch, self.proj_dim, 7, 7)
        assert spatial.shape[1:] == (self.proj_dim, 7, 7), f"Reshape failed: {tuple(spatial.shape)}"

        # Step 7 and 8: refinement, pooling, head.
        refined = self.refinement(spatial)
        assert refined.shape[1:] == (self.refine_dim, 7, 7), f"Refinement failed: {tuple(refined.shape)}"
        pooled = refined.mean(dim=(2, 3))
        assert pooled.shape[1:] == (self.refine_dim,), f"Pooling failed: {tuple(pooled.shape)}"
        logits = self.head(pooled)
        assert logits.shape == (batch, self.num_classes), f"Expected B x 4 logits, got {tuple(logits.shape)}"
        return logits


def build_hybrid(num_classes=4, pretrained=True):
    """Build the hybrid model. Returns HybridEfficientNetViT."""
    return HybridEfficientNetViT(num_classes=num_classes, pretrained=pretrained)
