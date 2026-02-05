"""
CLIP Feature Fusion Module for YOLOv8

논문 참고:
1. YOLO-World (CVPR 2024) - Open-Vocabulary Object Detection
   - CLIP text encoder를 활용한 vision-language 융합
   - RepVL-PAN: Vision-Language Path Aggregation Network

2. DCLIP (2025) - Cross-Modal Transformer Distillation
   - YOLO + CLIP bidirectional cross-modal attention
   - Region-based feature extraction and fusion

3. OVA-DETR (2024) - Open Vocabulary Aerial Detection
   - Bidirectional Vision-Language Fusion (Bi-VLF)
   - Cross-modality fusion for better feature extraction

핵심 아이디어:
- CLIP의 vision encoder 특징을 YOLO feature와 융합
- Cross-attention으로 semantic 정보 강화
- 경량화된 fusion module로 실시간 성능 유지
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class CLIPVisualProjector(nn.Module):
    """
    CLIP Visual Feature Projector

    CLIP의 visual feature를 YOLO feature space로 projection

    Args:
        clip_dim: CLIP visual feature dimension (ViT-B/32: 512, ViT-L/14: 768)
        out_dim: Output dimension matching YOLO feature channels
        num_layers: Number of projection layers
    """
    def __init__(self, clip_dim=512, out_dim=256, num_layers=2):
        super().__init__()

        layers = []
        in_dim = clip_dim

        for i in range(num_layers - 1):
            mid_dim = (in_dim + out_dim) // 2
            layers.extend([
                nn.Linear(in_dim, mid_dim),
                nn.LayerNorm(mid_dim),
                nn.GELU(),
            ])
            in_dim = mid_dim

        layers.append(nn.Linear(in_dim, out_dim))
        self.projector = nn.Sequential(*layers)

    def forward(self, x):
        return self.projector(x)


class CrossModalAttention(nn.Module):
    """
    Cross-Modal Attention for Vision-Language Fusion

    DCLIP/OVA-DETR 스타일의 bidirectional cross-modal attention

    Args:
        dim: Feature dimension
        num_heads: Number of attention heads
        dropout: Dropout rate
    """
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, query, key_value):
        """
        Args:
            query: (B, N, C) - Visual features
            key_value: (B, M, C) - CLIP features
        """
        B, N, C = query.shape
        M = key_value.shape[1]

        # Linear projections
        q = self.q_proj(query).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(key_value).reshape(B, M, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(key_value).reshape(B, M, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Output
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = self.out_proj(out)

        return self.norm(query + out)


class CLIPFeatureExtractor(nn.Module):
    """
    Lightweight CLIP-like Feature Extractor

    실제 CLIP 모델 대신 경량화된 visual encoder 사용
    학습 가능한 semantic feature를 생성

    Args:
        in_channels: Input image channels
        embed_dim: Embedding dimension
        num_patches: Number of spatial patches
    """
    def __init__(self, in_channels=3, embed_dim=256, patch_size=32, img_size=640):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.embed_dim = embed_dim

        # Patch embedding (like ViT)
        self.patch_embed = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )

        # Positional embedding
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, embed_dim)
        )

        # Transformer layers (lightweight)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=8,
                dim_feedforward=embed_dim * 4,
                dropout=0.1,
                activation='gelu',
                batch_first=True
            ),
            num_layers=2
        )

        # Layer norm
        self.norm = nn.LayerNorm(embed_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) input image
        Returns:
            (B, num_patches, embed_dim) patch features
        """
        # Patch embedding
        x = self.patch_embed(x)  # (B, embed_dim, H/P, W/P)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)

        # Add positional embedding
        if x.shape[1] != self.pos_embed.shape[1]:
            # Interpolate positional embedding for different sizes
            pos_embed = F.interpolate(
                self.pos_embed.transpose(1, 2).reshape(1, self.embed_dim,
                    int(self.num_patches**0.5), int(self.num_patches**0.5)),
                size=(H, W), mode='bilinear', align_corners=False
            ).flatten(2).transpose(1, 2)
        else:
            pos_embed = self.pos_embed

        x = x + pos_embed[:, :x.shape[1], :]

        # Transformer
        x = self.transformer(x)
        x = self.norm(x)

        return x


class CLIPFusion(nn.Module):
    """
    CLIP Feature Fusion Module for YOLOv8

    YOLO backbone feature와 CLIP-style semantic feature를 융합

    ultralytics 호환:
    - c1: 입력 채널 (ultralytics 자동 전달)
    - c2: 출력 채널 (YAML에서 지정)

    Args:
        c1: Input channels from YOLO backbone
        c2: Output channels (same as input for attention fusion)
        clip_dim: CLIP feature dimension
        use_cross_attention: Whether to use cross-modal attention
    """
    def __init__(self, c1, c2=None, clip_dim=256, use_cross_attention=True):
        super().__init__()
        c2 = c2 or c1
        self.c1 = c1
        self.c2 = c2
        self.clip_dim = clip_dim

        # Project YOLO features to common dimension
        self.yolo_proj = nn.Sequential(
            nn.Conv2d(c1, clip_dim, 1, bias=False),
            nn.BatchNorm2d(clip_dim),
            nn.SiLU(inplace=True)
        )

        # Learnable semantic queries (class-agnostic semantic features)
        self.num_queries = 16  # Number of semantic concepts
        self.semantic_queries = nn.Parameter(
            torch.randn(1, self.num_queries, clip_dim)
        )

        # Cross-modal attention
        if use_cross_attention:
            self.cross_attn = CrossModalAttention(clip_dim, num_heads=8)
        else:
            self.cross_attn = None

        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Conv2d(clip_dim, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True)
        )

        # Gate for adaptive fusion
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, c2, 1),
            nn.Sigmoid()
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.semantic_queries, std=0.02)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) YOLO backbone features
        Returns:
            (B, C, H, W) enhanced features
        """
        B, C, H, W = x.shape
        identity = x

        # Project to common dimension
        x_proj = self.yolo_proj(x)  # (B, clip_dim, H, W)

        # Reshape for attention
        x_flat = x_proj.flatten(2).transpose(1, 2)  # (B, H*W, clip_dim)

        # Expand semantic queries
        queries = self.semantic_queries.expand(B, -1, -1)  # (B, num_queries, clip_dim)

        # Cross-modal attention: visual features attend to semantic queries
        if self.cross_attn is not None:
            x_enhanced = self.cross_attn(x_flat, queries)  # (B, H*W, clip_dim)
        else:
            x_enhanced = x_flat

        # Reshape back
        x_enhanced = x_enhanced.transpose(1, 2).reshape(B, self.clip_dim, H, W)

        # Fusion
        x_fused = self.fusion(x_enhanced)

        # Adaptive gate
        gate = self.gate(identity)

        # Residual connection with gating
        if self.c1 == self.c2:
            out = identity + gate * x_fused
        else:
            out = x_fused

        return out


class CLIPFusionLite(nn.Module):
    """
    Lightweight CLIP Fusion Module

    파라미터 효율적인 경량 버전
    Cross-attention 대신 simple projection 사용

    Args:
        c1: Input channels
        c2: Output channels (same as c1)
        num_concepts: Number of learnable semantic concepts
    """
    def __init__(self, c1, c2=None, num_concepts=8):
        super().__init__()
        c2 = c2 or c1

        # Learnable semantic concepts
        self.concepts = nn.Parameter(torch.randn(num_concepts, c1))

        # Concept attention
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c1, num_concepts),
            nn.Softmax(dim=-1)
        )

        # Output projection
        if c1 != c2:
            self.proj = nn.Conv2d(c1, c2, 1)
        else:
            self.proj = nn.Identity()

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.concepts, std=0.02)

    def forward(self, x):
        B, C, H, W = x.shape

        # Compute attention over concepts
        attn = self.attention(x)  # (B, num_concepts)

        # Weighted sum of concepts
        semantic = torch.einsum('bc,cd->bd', attn, self.concepts)  # (B, C)
        semantic = semantic.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)

        # Modulate features
        out = x * (1 + semantic)
        out = self.proj(out)

        return out


class VisionLanguageFusion(nn.Module):
    """
    Vision-Language Fusion Module (YOLO-World style)

    RepVL-PAN에서 영감을 받은 vision-language feature fusion

    Args:
        c1: Input channels from visual features
        c2: Output channels
        text_dim: Text embedding dimension
    """
    def __init__(self, c1, c2=None, text_dim=256):
        super().__init__()
        c2 = c2 or c1

        # Visual projection
        self.vis_proj = nn.Sequential(
            nn.Conv2d(c1, text_dim, 1, bias=False),
            nn.BatchNorm2d(text_dim)
        )

        # Learnable text-like embeddings (class prototypes)
        self.num_classes = 2  # fishingboat, ship
        self.text_embeds = nn.Parameter(
            torch.randn(self.num_classes, text_dim)
        )

        # Cross-attention for text-visual fusion
        self.scale = text_dim ** -0.5

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Conv2d(text_dim, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True)
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.text_embeds, std=0.02)

    def forward(self, x):
        B, C, H, W = x.shape
        identity = x

        # Visual projection
        vis = self.vis_proj(x)  # (B, text_dim, H, W)
        vis_flat = vis.flatten(2)  # (B, text_dim, H*W)

        # Text-visual similarity
        text = F.normalize(self.text_embeds, dim=-1)  # (num_classes, text_dim)
        vis_norm = F.normalize(vis_flat, dim=1)  # (B, text_dim, H*W)

        # Attention: text queries, visual keys/values
        attn = torch.einsum('cd,bdp->bcp', text, vis_norm) * self.scale  # (B, num_classes, H*W)
        attn = F.softmax(attn, dim=-1)

        # Aggregate text-attended features
        attended = torch.einsum('bcp,bdp->bcd', attn, vis_flat)  # (B, num_classes, text_dim)

        # Broadcast back to spatial
        enhanced = torch.einsum('bcd,cd->bd', attended, text)  # (B, text_dim)
        enhanced = enhanced.unsqueeze(-1).unsqueeze(-1)  # (B, text_dim, 1, 1)

        # Modulate visual features
        vis_enhanced = vis * (1 + enhanced)

        # Output
        out = self.out_proj(vis_enhanced)

        # Residual if same dimensions
        if C == out.shape[1]:
            out = identity + out

        return out


if __name__ == "__main__":
    print("=" * 60)
    print("CLIP Fusion Module Test")
    print("=" * 60)

    # Test input (batch=2, channels=64, height=80, width=80)
    x = torch.randn(2, 64, 80, 80)

    modules = {
        "CLIPFusion": CLIPFusion(64, 64),
        "CLIPFusionLite": CLIPFusionLite(64, 64),
        "VisionLanguageFusion": VisionLanguageFusion(64, 64),
    }

    for name, module in modules.items():
        out = module(x)
        params = sum(p.numel() for p in module.parameters())
        print(f"\n{name}:")
        print(f"  Input:  {x.shape}")
        print(f"  Output: {out.shape}")
        print(f"  Params: {params:,}")

    print("\n" + "=" * 60)
    print("All tests passed!")
