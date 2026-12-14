"""New input schema for the unchanged compact U-Net implementation."""

from .config_v2 import UNetConfigV2
from .model import CompactUNet


class CompactUNetV2(CompactUNet):
    supported_input_channels = frozenset({24, 25})
    architecture_version = "rdsbench.unet-geofield.v2"
    v1_checkpoint_compatible = False

    def __init__(self, config: UNetConfigV2 | None = None, *, init_seed: int) -> None:
        config = UNetConfigV2() if config is None else config
        if not isinstance(config, UNetConfigV2):
            raise TypeError("CompactUNetV2 requires UNetConfigV2")
        super().__init__(config, init_seed=init_seed)
