"""Explicit six-carrier extension of GeoField-v1; v1 schemas stay frozen.

Channels 0--17 retain the v1 meanings.  For each CS/PF type, the three
additional channels are local effective-coil averages of the *already
supplied* Token nturns, multiplier and polarity.  They do not reconstruct or
multiply effective ampere-turns.  Raster mixtures are not invertible.
"""

from __future__ import annotations

from .schema import GEOFIELD_CHANNEL_NAMES, GEOTOKEN_VERSION, QUERY_FEATURE_NAMES


GEOFIELD_VERSION_V2 = "GeoField-v2"
BASIC_VIEW_BUILDER_VERSION_V2 = "rdsbench.basic-view-builder.v2"
PHYSICS_AUGMENTED_VIEW_BUILDER_VERSION_V2 = "rdsbench.physics-augmented-view-builder.v2"
COIL_CARRIER_CONTRACT_VERSION_V2 = "rdsbench.coil-quantity-carriers.v2"
COIL_CARRIER_FEATURE_NAMES = ("nturns", "multiplier", "polarity")
COIL_CARRIER_CHANNEL_NAMES = tuple(
    f"{coil_type}_{feature}_effective_mean"
    for coil_type in ("cs", "pf")
    for feature in COIL_CARRIER_FEATURE_NAMES
)
GEOFIELD_CHANNEL_NAMES_V2 = GEOFIELD_CHANNEL_NAMES + COIL_CARRIER_CHANNEL_NAMES
GEOFIELD_CHANNEL_UNITS_V2 = ("1",) * len(GEOFIELD_CHANNEL_NAMES_V2)
GEOFIELD_CHANNEL_INDEX_V2 = {
    name: index for index, name in enumerate(GEOFIELD_CHANNEL_NAMES_V2)
}
GEOFIELD_AUGMENTED_VERSION_V2 = "GeoField-v2-PhysicsAugmented"
GEOTOKEN_AUGMENTED_VERSION_V2 = "GeoToken-v1-PhysicsAugmented"
GEOFIELD_AUGMENTED_CHANNEL_NAMES_V2 = GEOFIELD_CHANNEL_NAMES_V2 + ("psi_vac",)
QUERY_AUGMENTED_FEATURE_NAMES_V2 = QUERY_FEATURE_NAMES + ("psi_vac",)

REPRESENTATION_LIMITATIONS_V2 = (
    "Overlapping raster mixtures do not recover individual coil/sensor records.",
    "The six new carriers cover installed AND valid coils; inactive coil "
    "decomposition metadata remains token-only.",
    "Coil installed density is aggregate; type, validity and count associations "
    "are not individually invertible.",
    "Sensor orientation_valid and sigma have no independent raster channel; "
    "orientation and precision carriers do not recover all per-sensor metadata.",
    "Zero carrier density includes empty, masked and below-epsilon support; "
    "it is not a provider qualification statement.",
    "A carrier check does not qualify source mapping, scale, split, normalization "
    "or complete token-field information equivalence.",
)


def coil_carrier_contract_v2() -> dict[str, object]:
    """Return a new JSON-ready description; no mutable global contract state."""

    return {
        "version": COIL_CARRIER_CONTRACT_VERSION_V2,
        "geotoken_version": GEOTOKEN_VERSION,
        "geofield_version": GEOFIELD_VERSION_V2,
        "token_features": COIL_CARRIER_FEATURE_NAMES,
        "field_channels": COIL_CARRIER_CHANNEL_NAMES,
        "coil_types": ("cs", "pf"),
        "effective_mask": "same_coil_type AND installed AND valid",
        "kernel": "shared Gaussian splat with R/Z RMS variance addition",
        "numerator": "sum(kernel * effective_mask * token_feature)",
        "denominator": "sum(kernel * effective_mask)",
        "normalization": "numerator / denominator when denominator > splat.epsilon",
        "zero_denominator_behavior": "exact zero when denominator <= splat.epsilon",
        "ampere_turn_behavior": "use supplied effective ampere_turn without remultiplication",
        "scope": "explicit coil-decomposition quantity carriers, not lossless equivalence",
        "representation_limitations": REPRESENTATION_LIMITATIONS_V2,
    }
