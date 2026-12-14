"""Official Git blob content and its CRLF checkout at one pinned GNOT commit."""

import hashlib

UPSTREAM_COMMIT = "5ee2e6925a43f9a340a6016bad4da2c82a452cbe"
# SHA-256 digests in order: original LF bytes, Windows CRLF checkout.
UPSTREAM_FILES = {
    "models/mmgpt.py": (
        "4e0440dc129c8649d439755097429b052b7376bdb00d007427a9d80502d8bcf8",
        "4a592af53bf8d2578942932eae7b5e5b061fb6776e056e2541f2591f15276755",
    ),
    "models/mlp.py": (
        "2489c039ae06087fa4ff4929071b1dff07bee1e29e0078c990d40e42345f1cb7",
        "0c22d7f5efa349d9a64f5cfce3ac6c87c4767da82404b1caa95aa7c6d1c0cd9d",
    ),
    "utils.py": (
        "58a3b6eca8b9c6e2a048f633f929f268caae7a3f4ef98e5c031f3de27e94a77a",
        "43d01f3edc3baebc18e09b995613771806535c9d922c165c578c1d66b5033e35",
    ),
}


def verified(relative: str, data: bytes) -> bool:
    """Only the two byte-for-byte verified representations are accepted."""
    return hashlib.sha256(data).hexdigest() in UPSTREAM_FILES[relative]
