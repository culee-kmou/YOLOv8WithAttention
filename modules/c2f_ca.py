"""
C2f_CA Module - YOLOv8 C2f with Coordinate Attention

논문 참고:
1. "Improved YOLOv8 algorithms for small object detection in aerial imagery" (2024)
   - C2f에 CA 통합하여 C2f_CA 모듈 생성

2. "YOLOv5s-CA: A Modified YOLOv5s Network with Coordinate Attention" (MDPI 2023)
   - C3 모듈과 CA 결합 방식 참고

3. "Research on Small Object Detection Algorithm Based on YOLOv8" (ACM 2024)
   - Backbone에 CA 추가하여 핵심 특징에 집중
"""

import torch
import torch.nn as nn
from .coord_attention import CoordAtt, CoordAttV2, CoordAttLite


def autopad(k, p=None, d=1):
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))


class Bottleneck(nn.Module):
    """Standard bottleneck."""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class BottleneckCA(nn.Module):
    """Bottleneck with Coordinate Attention."""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5, reduction=32):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.ca = CoordAtt(c2, reduction=reduction)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.ca(self.cv2(self.cv1(x)))
        return x + y if self.add else y


class C2f(nn.Module):
    """CSP Bottleneck with 2 convolutions (YOLOv8 기본 C2f)."""
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C2f_CA(nn.Module):
    """
    C2f with Coordinate Attention (논문 기반 구현)

    CA 적용 위치 옵션:
    1. output: C2f 출력에 CA 적용 (기본값, 가장 일반적)
    2. bottleneck: 각 Bottleneck에 CA 적용
    3. both: 둘 다 적용

    Args:
        c1: 입력 채널
        c2: 출력 채널
        n: Bottleneck 반복 횟수
        shortcut: residual connection 사용 여부
        g: groups
        e: expansion ratio
        ca_position: CA 적용 위치 ('output', 'bottleneck', 'both')
        reduction: CA reduction ratio
    """
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5,
                 ca_position='output', reduction=32):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        # Bottleneck 선택
        if ca_position in ['bottleneck', 'both']:
            self.m = nn.ModuleList(
                BottleneckCA(self.c, self.c, shortcut, g, k=(3, 3), e=1.0, reduction=reduction)
                for _ in range(n)
            )
        else:
            self.m = nn.ModuleList(
                Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0)
                for _ in range(n)
            )

        # Output CA
        if ca_position in ['output', 'both']:
            self.ca = CoordAtt(c2, reduction=reduction)
        else:
            self.ca = nn.Identity()

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        out = self.cv2(torch.cat(y, 1))
        return self.ca(out)


class C2f_CA_V2(nn.Module):
    """
    C2f with Enhanced Coordinate Attention

    개선사항:
    - CoordAttV2 사용 (depthwise conv 포함)
    - Feature refinement 추가
    """
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, reduction=32):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n))
        self.ca = CoordAttV2(c2, reduction=reduction)

        # Feature refinement (선택적)
        self.refine = nn.Sequential(
            Conv(c2, c2, 3, 1, g=c2),  # Depthwise
            Conv(c2, c2, 1, 1)  # Pointwise
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        out = self.cv2(torch.cat(y, 1))
        out = self.ca(out)
        return self.refine(out) + out  # Residual refinement


class C2f_CA_Lite(nn.Module):
    """
    Lightweight C2f with Coordinate Attention

    경량화 버전 - 모바일/엣지 디바이스용
    """
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, reduction=32):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n))
        self.ca = CoordAttLite(c2, reduction=reduction)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        out = self.cv2(torch.cat(y, 1))
        return self.ca(out)


class C3_CA(nn.Module):
    """
    C3 with Coordinate Attention (YOLOv5 style)

    YOLOv5s-CA 논문 참고
    """
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, reduction=32):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))
        self.ca = CoordAtt(c2, reduction=reduction)

    def forward(self, x):
        return self.ca(self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1)))


class SPPF_CA(nn.Module):
    """Spatial Pyramid Pooling - Fast with Coordinate Attention."""
    def __init__(self, c1, c2, k=5, reduction=32):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.ca = CoordAtt(c2, reduction=reduction)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.ca(self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1)))


if __name__ == "__main__":
    print("=" * 60)
    print("C2f_CA Module Test")
    print("=" * 60)

    # 테스트 입력
    x = torch.randn(2, 64, 32, 32)

    modules = {
        "C2f (baseline)": C2f(64, 128, n=2),
        "C2f_CA (output)": C2f_CA(64, 128, n=2, ca_position='output'),
        "C2f_CA (bottleneck)": C2f_CA(64, 128, n=2, ca_position='bottleneck'),
        "C2f_CA (both)": C2f_CA(64, 128, n=2, ca_position='both'),
        "C2f_CA_V2": C2f_CA_V2(64, 128, n=2),
        "C2f_CA_Lite": C2f_CA_Lite(64, 128, n=2),
        "C3_CA": C3_CA(64, 128, n=2),
        "SPPF_CA": SPPF_CA(64, 128),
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
