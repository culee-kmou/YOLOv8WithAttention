"""
Custom modules for YOLOv8 with Attention Mechanisms
- Coordinate Attention (CA)
- CBAM (Convolutional Block Attention Module)
"""

from .coord_attention import CoordAtt, CoordAttV2, CoordAttLite
from .c2f_ca import (
    C2f, C2f_CA, C2f_CA_V2, C2f_CA_Lite,
    C3_CA, SPPF_CA, Conv, Bottleneck, BottleneckCA
)
from .cbam import (
    CBAM, ChannelAttention, SpatialAttention,
    ResCBAM, CBAM_ECA, CBAM_Lite, GAM, ShuffleAttention
)
from .c2f_cbam import (
    C2f_CBAM, C2f_ResCBAM, C2f_GAM, C2f_SA,
    C3_CBAM, SPPF_CBAM, BottleneckCBAM
)

__all__ = [
    # Coordinate Attention modules
    'CoordAtt', 'CoordAttV2', 'CoordAttLite',
    # C2f variants with CA
    'C2f', 'C2f_CA', 'C2f_CA_V2', 'C2f_CA_Lite',
    'C3_CA', 'SPPF_CA', 'Conv', 'Bottleneck', 'BottleneckCA',
    # CBAM modules
    'CBAM', 'ChannelAttention', 'SpatialAttention',
    'ResCBAM', 'CBAM_ECA', 'CBAM_Lite', 'GAM', 'ShuffleAttention',
    # C2f variants with CBAM
    'C2f_CBAM', 'C2f_ResCBAM', 'C2f_GAM', 'C2f_SA',
    'C3_CBAM', 'SPPF_CBAM', 'BottleneckCBAM'
]
