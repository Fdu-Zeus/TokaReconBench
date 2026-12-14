"""New channel binding; no change to the pinned official FNO forward kernel."""

from .config_v2 import FNOConfigV2
from .model import FNOModel


class FNOModelV2(FNOModel):
    supported_input_channels = frozenset({24, 25})
    architecture_version = "rdsbench.fno-geofield.v2"
    v1_checkpoint_compatible = False

    def __init__(self, config: FNOConfigV2 | None = None, *, init_seed: int) -> None:
        config = FNOConfigV2() if config is None else config
        if not isinstance(config, FNOConfigV2):
            raise TypeError("FNOModelV2 requires FNOConfigV2")
        super().__init__(config, init_seed=init_seed)
