"""
C2f_CBAM Module - YOLOv8 C2f with CBAM Integration

논문 참고:
1. YOLOv8-AM (ICONIP 2024) - ResCBAM 구조
2. YOLO-RACE (2025) - ResBlock + CBAM
3. PDSC-YOLOv8n (2024) - Backbone 마지막에 CBAM
4. YOLOv5-CBAM-C3TR (2024) - C3 + CBAM + Transformer
"""

import torch
import torch.nn as nn
from .cbam import CBAM, ResCBAM, CBAM_Lite, GAM, ShuffleAttention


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


class BottleneckCBAM(nn.Module):
    """
    Bottleneck with CBAM (YOLOv8-AM 스타일)

    Bottleneck 출력에 CBAM 적용
    """
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5, reduction=16):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.cbam = CBAM(c2, reduction=reduction)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cbam(self.cv2(self.cv1(x)))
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


class C2f_CBAM(nn.Module):
    """
    C2f with CBAM (논문 기반 구현)

    CBAM 적용 위치 옵션:
    1. output: C2f 출력에 CBAM 적용 (PDSC-YOLOv8n 스타일)
    2. bottleneck: 각 Bottleneck에 CBAM 적용 (YOLOv8-AM 스타일)
    3. both: 둘 다 적용

    Args:
        c1: 입력 채널
        c2: 출력 채널
        n: Bottleneck 반복 횟수
        shortcut: residual connection 사용 여부
        g: groups
        e: expansion ratio
        cbam_position: CBAM 적용 위치
        reduction: CBAM reduction ratio
    """
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5,
                 cbam_position='output', reduction=16):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        # Bottleneck 선택
        if cbam_position in ['bottleneck', 'both']:
            self.m = nn.ModuleList(
                BottleneckCBAM(self.c, self.c, shortcut, g, k=(3, 3), e=1.0, reduction=reduction)
                for _ in range(n)
            )
        else:
            self.m = nn.ModuleList(
                Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0)
                for _ in range(n)
            )

        # Output CBAM
        if cbam_position in ['output', 'both']:
            self.cbam = CBAM(c2, reduction=reduction)
        else:
            self.cbam = nn.Identity()

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        out = self.cv2(torch.cat(y, 1))
        return self.cbam(out)


class C2f_ResCBAM(nn.Module):
    """
    C2f with ResCBAM (YOLOv8-AM 논문 - ResBlock + CBAM)

    Residual connection으로 학습 안정성 향상
    """
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, reduction=16):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n))
        self.cbam = ResCBAM(c2, reduction=reduction)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        out = self.cv2(torch.cat(y, 1))
        return self.cbam(out)


class C2f_GAM(nn.Module):
    """
    C2f with GAM (Global Attention Mechanism)

    YOLOv8-AM 논문에서 비교된 어텐션 모듈
    """
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, reduction=4):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n))
        self.gam = GAM(c2, reduction=reduction)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        out = self.cv2(torch.cat(y, 1))
        return self.gam(out)


class C2f_SA(nn.Module):
    """
    C2f with Shuffle Attention

    YOLOv8-AM 논문에서 비교된 어텐션 모듈
    """
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, groups=8):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n))
        self.sa = ShuffleAttention(c2, groups=groups)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        out = self.cv2(torch.cat(y, 1))
        return self.sa(out)


class C3_CBAM(nn.Module):
    """
    C3 with CBAM (YOLOv5 style)

    YOLOv5-CBAM-C3TR 논문 참고
    """
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, reduction=16):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))
        self.cbam = CBAM(c2, reduction=reduction)

    def forward(self, x):
        return self.cbam(self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1)))


class SPPF_CBAM(nn.Module):
    """
    SPPF with CBAM

    AGW-YOLOv8 스타일 - SPPF 이후 CBAM 적용
    """
    def __init__(self, c1, c2, k=5, reduction=16):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cbam = CBAM(c2, reduction=reduction)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cbam(self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1)))


if __name__ == "__main__":
    print("=" * 60)
    print("C2f_CBAM Module Test")
    print("=" * 60)

    # 테스트 입력
    x = torch.randn(2, 64, 32, 32)

    modules = {
        "C2f (baseline)": C2f(64, 128, n=2),
        "C2f_CBAM (output)": C2f_CBAM(64, 128, n=2, cbam_position='output'),
        "C2f_CBAM (bottleneck)": C2f_CBAM(64, 128, n=2, cbam_position='bottleneck'),
        "C2f_ResCBAM": C2f_ResCBAM(64, 128, n=2),
        "C2f_GAM": C2f_GAM(64, 128, n=2),
        "C2f_SA": C2f_SA(64, 128, n=2),
        "C3_CBAM": C3_CBAM(64, 128, n=2),
        "SPPF_CBAM": SPPF_CBAM(64, 128),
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
