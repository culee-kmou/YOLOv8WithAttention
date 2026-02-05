"""
Coordinate Attention Module for YOLOv8
Based on: "Coordinate Attention for Efficient Mobile Network Design" (CVPR 2021)

논문 참고:
1. YOLO-CCS (2024) - Vehicle detection with CA
2. YOLOv5s-CA (2023) - Underwater target detection
3. Improved YOLOv8 for Aerial Imagery (2024) - C2f_CA module
4. YOLOv8-CAW (2024) - CA + Wise-IoU integration

핵심 아이디어:
- Channel attention과 spatial attention을 효율적으로 결합
- H, W 방향으로 분리된 1D pooling으로 위치 정보 보존
- 모바일 네트워크에서도 효율적으로 동작
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CoordAtt(nn.Module):
    """
    Coordinate Attention Module

    CA는 채널 어텐션에 위치 정보를 임베딩하여
    더 정확한 위치 인식이 가능한 어텐션 메커니즘

    Args:
        c1 (int): 입력 채널 수
        c2 (int): 출력 채널 수 (기본값: c1과 동일)
        reduction (int): 채널 축소 비율 (기본값: 32)
    """
    def __init__(self, c1, c2=None, reduction=32):
        super().__init__()
        c2 = c2 or c1
        self.c1 = c1
        self.c2 = c2

        # 중간 채널 수 (최소 8채널 보장)
        mid_channels = max(8, c1 // reduction)

        # Spatial pooling (H, W 방향 분리)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))  # (B, C, H, 1)
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))  # (B, C, 1, W)

        # Shared 1x1 conv for dimension reduction
        self.conv1 = nn.Conv2d(c1, mid_channels, kernel_size=1, stride=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = nn.SiLU(inplace=True)  # YOLOv8 기본 활성화 함수

        # Separate 1x1 conv for H and W attention
        self.conv_h = nn.Conv2d(mid_channels, c2, kernel_size=1, stride=1, bias=False)
        self.conv_w = nn.Conv2d(mid_channels, c2, kernel_size=1, stride=1, bias=False)

    def forward(self, x):
        identity = x
        b, c, h, w = x.size()

        # Step 1: 공간 정보를 H, W 방향으로 분리 인코딩
        # X_h: (B, C, H, 1) - 높이 방향 정보
        x_h = self.pool_h(x)
        # X_w: (B, C, 1, W) -> permute -> (B, C, W, 1) - 너비 방향 정보
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        # Step 2: H와 W 특징을 concatenate
        # y: (B, C, H+W, 1)
        y = torch.cat([x_h, x_w], dim=2)

        # Step 3: 공유 변환 (차원 축소 + 비선형 변환)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        # Step 4: H와 W 특징 분리
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)  # (B, mid, W, 1) -> (B, mid, 1, W)

        # Step 5: 각 방향별 attention weight 생성 (sigmoid로 0~1 정규화)
        a_h = self.conv_h(x_h).sigmoid()  # (B, C, H, 1)
        a_w = self.conv_w(x_w).sigmoid()  # (B, C, 1, W)

        # Step 6: Attention 적용 (element-wise multiplication)
        # Broadcasting: (B,C,H,W) * (B,C,H,1) * (B,C,1,W) = (B,C,H,W)
        out = identity * a_h * a_w

        return out


class CoordAttV2(nn.Module):
    """
    Coordinate Attention V2 - Enhanced version

    개선사항:
    - Depthwise separable convolution 추가
    - Skip connection 강화
    - LayerNorm 옵션
    """
    def __init__(self, c1, c2=None, reduction=32, use_layernorm=False):
        super().__init__()
        c2 = c2 or c1
        mid_channels = max(8, c1 // reduction)

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        # Depthwise + Pointwise (더 효율적인 특징 추출)
        self.dw_conv = nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1,
                                  groups=c1, bias=False)
        self.pw_conv = nn.Conv2d(c1, mid_channels, kernel_size=1, bias=False)

        if use_layernorm:
            self.norm = nn.GroupNorm(1, mid_channels)  # LayerNorm equivalent
        else:
            self.norm = nn.BatchNorm2d(mid_channels)

        self.act = nn.SiLU(inplace=True)

        self.conv_h = nn.Conv2d(mid_channels, c2, kernel_size=1, bias=False)
        self.conv_w = nn.Conv2d(mid_channels, c2, kernel_size=1, bias=False)

        # Skip connection을 위한 projection (채널 수가 다를 경우)
        self.skip = nn.Identity() if c1 == c2 else nn.Conv2d(c1, c2, 1, bias=False)

    def forward(self, x):
        identity = self.skip(x)
        b, c, h, w = x.size()

        # Enhanced feature extraction
        x_feat = self.dw_conv(x)

        x_h = self.pool_h(x_feat)
        x_w = self.pool_w(x_feat).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.pw_conv(y)
        y = self.norm(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_h * a_w

        return out


class h_sigmoid(nn.Module):
    """Hard Sigmoid activation"""
    def __init__(self, inplace=True):
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    """Hard Swish activation"""
    def __init__(self, inplace=True):
        super().__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CoordAttLite(nn.Module):
    """
    Lightweight Coordinate Attention

    YOLO-ELWNet 논문 참고 - 경량화 버전
    모바일/엣지 디바이스용 최적화
    """
    def __init__(self, c1, c2=None, reduction=32):
        super().__init__()
        c2 = c2 or c1
        mid_channels = max(8, c1 // reduction)

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        # 단일 shared conv
        self.conv = nn.Sequential(
            nn.Conv2d(c1, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            h_swish()  # Hard Swish for efficiency
        )

        self.conv_h = nn.Conv2d(mid_channels, c2, 1, bias=False)
        self.conv_w = nn.Conv2d(mid_channels, c2, 1, bias=False)

    def forward(self, x):
        identity = x
        b, c, h, w = x.size()

        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        # Hard sigmoid for efficiency
        a_h = (self.conv_h(x_h) + 3).clamp(0, 6) / 6
        a_w = (self.conv_w(x_w) + 3).clamp(0, 6) / 6

        return identity * a_h * a_w


if __name__ == "__main__":
    # 테스트
    print("=" * 50)
    print("Coordinate Attention Module Test")
    print("=" * 50)

    # 입력 텐서 생성 (batch=2, channels=64, height=32, width=32)
    x = torch.randn(2, 64, 32, 32)

    # 각 버전 테스트
    models = {
        "CoordAtt": CoordAtt(64),
        "CoordAttV2": CoordAttV2(64),
        "CoordAttLite": CoordAttLite(64),
    }

    for name, model in models.items():
        out = model(x)
        params = sum(p.numel() for p in model.parameters())
        print(f"\n{name}:")
        print(f"  Input:  {x.shape}")
        print(f"  Output: {out.shape}")
        print(f"  Params: {params:,}")

    print("\n" + "=" * 50)
    print("All tests passed!")
