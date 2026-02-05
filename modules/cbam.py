"""
CBAM (Convolutional Block Attention Module) for YOLOv8

논문 참고:
1. CBAM: Convolutional Block Attention Module (ECCV 2018)
   - 원본 논문: https://arxiv.org/abs/1807.06521
   - Channel Attention + Spatial Attention 순차 적용

2. YOLOv8-AM (ICONIP 2024, IEEE Access 2025) - 손목 골절 탐지
   - ResBlock + CBAM (ResCBAM): mAP50 +2.2% 향상
   - GitHub: https://github.com/RuiyangJu/Fracture_Detection_Improved_YOLOv8

3. YOLO-RACE (2025) - Dense Object Detection
   - CARAFE + ResBlock + CBAM 결합

4. AGW-YOLOv8 (2024) - 수중 탐지
   - CBAM + GSConv + WIoU

5. YOLOv5-CBAM-C3TR (2024) - 사과 잎 질병
   - CBAM + Transformer: mAP@0.5 +8.25%

핵심 아이디어:
- Channel Attention: "what" to focus (어떤 채널이 중요한지)
- Spatial Attention: "where" to focus (어디가 중요한지)
- 순차 적용으로 feature refinement
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """
    Channel Attention Module

    "What" to focus - 어떤 채널(특징)이 중요한지 학습

    Args:
        channels: 입력 채널 수
        reduction: 채널 축소 비율 (기본값: 16)
        pool_types: 사용할 pooling 타입 리스트
    """
    def __init__(self, channels, reduction=16, pool_types=['avg', 'max']):
        super().__init__()
        self.channels = channels
        self.pool_types = pool_types

        mid_channels = max(8, channels // reduction)

        # Shared MLP
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channels, 1, bias=False)
        )

        # Pooling layers
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

    def forward(self, x):
        channel_att_sum = None

        for pool_type in self.pool_types:
            if pool_type == 'avg':
                pool_out = self.avg_pool(x)
            elif pool_type == 'max':
                pool_out = self.max_pool(x)

            channel_att = self.mlp(pool_out)

            if channel_att_sum is None:
                channel_att_sum = channel_att
            else:
                channel_att_sum = channel_att_sum + channel_att

        # Sigmoid activation
        scale = torch.sigmoid(channel_att_sum)

        return x * scale


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module

    "Where" to focus - 공간적으로 어디가 중요한지 학습

    Args:
        kernel_size: Convolution kernel size (기본값: 7)
    """
    def __init__(self, kernel_size=7):
        super().__init__()

        padding = kernel_size // 2

        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, x):
        # Channel-wise pooling
        avg_out = torch.mean(x, dim=1, keepdim=True)  # (B, 1, H, W)
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # (B, 1, H, W)

        # Concatenate
        concat = torch.cat([avg_out, max_out], dim=1)  # (B, 2, H, W)

        # Convolution + Sigmoid
        scale = torch.sigmoid(self.bn(self.conv(concat)))

        return x * scale


class CBAM(nn.Module):
    """
    CBAM: Convolutional Block Attention Module

    Channel Attention → Spatial Attention 순차 적용

    ultralytics 호환:
    - c1: 입력 채널 (ultralytics가 자동 전달)
    - c2: 출력 채널 (YAML에서 지정, 스케일링 적용됨)

    Args:
        c1: 입력 채널 수 (ultralytics 자동 전달)
        c2: 출력 채널 수 (사용 안함, 입력=출력)
        reduction: Channel Attention reduction ratio
        kernel_size: Spatial Attention kernel size
        no_spatial: Spatial Attention 비활성화 옵션
    """
    def __init__(self, c1, c2=None, reduction=16, kernel_size=7, no_spatial=False):
        super().__init__()
        # c2는 무시하고 c1 사용 (입력 채널 = 출력 채널)
        channels = c1
        self.channel_attention = ChannelAttention(channels, reduction)

        if not no_spatial:
            self.spatial_attention = SpatialAttention(kernel_size)
        else:
            self.spatial_attention = None

    def forward(self, x):
        # Channel Attention
        x = self.channel_attention(x)

        # Spatial Attention
        if self.spatial_attention is not None:
            x = self.spatial_attention(x)

        return x


class ResCBAM(nn.Module):
    """
    ResBlock + CBAM (YOLOv8-AM 논문 기반)

    Residual connection으로 학습 안정성 향상
    mAP50: +2.2% 향상 (YOLOv8-AM 논문)

    Args:
        c1: 입력 채널 수
        c2: 출력 채널 수
        reduction: CBAM reduction ratio
        kernel_size: Spatial Attention kernel size
    """
    def __init__(self, c1, c2=None, reduction=16, kernel_size=7):
        super().__init__()
        c2 = c2 or c1

        self.cbam = CBAM(c1, reduction=reduction, kernel_size=kernel_size)

        # Skip connection (채널 수가 다를 경우 1x1 conv)
        if c1 != c2:
            self.skip = nn.Conv2d(c1, c2, 1, bias=False)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        return self.skip(x) + self.cbam(x)


class CBAM_ECA(nn.Module):
    """
    CBAM with Efficient Channel Attention

    ECA (Efficient Channel Attention) 사용으로 파라미터 감소

    Args:
        c1: 입력 채널 수
        kernel_size: ECA kernel size (adaptive하게 계산)
        spatial_kernel: Spatial Attention kernel size
    """
    def __init__(self, c1, c2=None, kernel_size=None, spatial_kernel=7):
        super().__init__()

        # Adaptive kernel size (ECA 논문 기반)
        if kernel_size is None:
            t = int(abs((torch.log2(torch.tensor(c1).float()) + 1) / 2))
            kernel_size = t if t % 2 else t + 1
            kernel_size = max(3, kernel_size)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.spatial_attention = SpatialAttention(spatial_kernel)

    def forward(self, x):
        # ECA (Efficient Channel Attention)
        y = self.avg_pool(x)  # (B, C, 1, 1)
        y = y.squeeze(-1).transpose(-1, -2)  # (B, 1, C)
        y = self.conv(y)  # (B, 1, C)
        y = y.transpose(-1, -2).unsqueeze(-1)  # (B, C, 1, 1)
        x = x * torch.sigmoid(y)

        # Spatial Attention
        x = self.spatial_attention(x)

        return x


class CBAM_Lite(nn.Module):
    """
    Lightweight CBAM

    경량화 버전 - 모바일/엣지 디바이스용

    Args:
        c1: 입력 채널 수
        reduction: 채널 축소 비율 (더 큰 값 사용)
        kernel_size: Spatial Attention kernel size (작은 값 사용)
    """
    def __init__(self, c1, c2=None, reduction=32, kernel_size=3):
        super().__init__()

        mid_channels = max(4, c1 // reduction)

        # Simplified Channel Attention (only avg pool)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(c1, mid_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, c1, 1, bias=False),
            nn.Sigmoid()
        )

        # Simplified Spatial Attention (smaller kernel)
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Channel Attention (simplified)
        ca = self.fc(self.avg_pool(x))
        x = x * ca

        # Spatial Attention (simplified)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        sa = self.spatial_conv(torch.cat([avg_out, max_out], dim=1))
        x = x * sa

        return x


class GAM(nn.Module):
    """
    Global Attention Mechanism (GAM)

    YOLOv8-AM 논문에서 CBAM과 비교된 어텐션 모듈

    Args:
        c1: 입력 채널 수
        c2: 출력 채널 수
        reduction: 채널 축소 비율
    """
    def __init__(self, c1, c2=None, reduction=4):
        super().__init__()
        c2 = c2 or c1
        mid = max(8, c1 // reduction)

        # Channel Attention
        self.channel_attention = nn.Sequential(
            nn.Linear(c1, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, c1)
        )

        # Spatial Attention
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(c1, mid, kernel_size=7, padding=3),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, c2, kernel_size=7, padding=3),
            nn.BatchNorm2d(c2)
        )

    def forward(self, x):
        b, c, h, w = x.size()

        # Channel Attention
        x_permute = x.permute(0, 2, 3, 1).contiguous().view(b, -1, c)
        x_att = self.channel_attention(x_permute).view(b, h, w, c)
        x_channel_att = x_att.permute(0, 3, 1, 2).contiguous()
        x = x * x_channel_att

        # Spatial Attention
        x_spatial_att = torch.sigmoid(self.spatial_attention(x))
        x = x * x_spatial_att

        return x


class ShuffleAttention(nn.Module):
    """
    Shuffle Attention (SA)

    YOLOv8-AM 논문에서 CBAM과 비교된 어텐션 모듈

    Args:
        c1: 입력 채널 수
        groups: 그룹 수
    """
    def __init__(self, c1, c2=None, groups=8):
        super().__init__()
        self.groups = groups
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # Channel Attention
        self.cweight = nn.Parameter(torch.zeros(1, c1 // (2 * groups), 1, 1))
        self.cbias = nn.Parameter(torch.ones(1, c1 // (2 * groups), 1, 1))

        # Spatial Attention
        self.sweight = nn.Parameter(torch.zeros(1, c1 // (2 * groups), 1, 1))
        self.sbias = nn.Parameter(torch.ones(1, c1 // (2 * groups), 1, 1))

        self.sigmoid = nn.Sigmoid()
        self.gn = nn.GroupNorm(c1 // (2 * groups), c1 // (2 * groups))

    @staticmethod
    def channel_shuffle(x, groups):
        b, c, h, w = x.shape
        x = x.reshape(b, groups, -1, h, w)
        x = x.permute(0, 2, 1, 3, 4)
        x = x.reshape(b, -1, h, w)
        return x

    def forward(self, x):
        b, c, h, w = x.shape

        # Group into subfeatures
        x = x.reshape(b * self.groups, -1, h, w)
        x_0, x_1 = x.chunk(2, dim=1)

        # Channel Attention
        xn = self.avg_pool(x_0)
        xn = self.cweight * xn + self.cbias
        xn = x_0 * self.sigmoid(xn)

        # Spatial Attention
        xs = self.gn(x_1)
        xs = self.sweight * xs + self.sbias
        xs = x_1 * self.sigmoid(xs)

        # Concatenate and shuffle
        out = torch.cat([xn, xs], dim=1)
        out = out.reshape(b, -1, h, w)
        out = self.channel_shuffle(out, 2)

        return out


if __name__ == "__main__":
    print("=" * 60)
    print("CBAM Module Test")
    print("=" * 60)

    # 테스트 입력
    x = torch.randn(2, 64, 32, 32)

    modules = {
        "CBAM": CBAM(64),
        "ResCBAM": ResCBAM(64),
        "CBAM_ECA": CBAM_ECA(64),
        "CBAM_Lite": CBAM_Lite(64),
        "GAM": GAM(64),
        "ShuffleAttention": ShuffleAttention(64),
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
