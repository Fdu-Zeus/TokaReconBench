# Numerical sources

LOCK.json records the exact bundled SetONet and PlaNet files; each retains its
upstream LICENSE. Five SetONet comments received ASCII-only normalization to
remove non-ASCII punctuation and notation; `LOCK.json` records both the
upstream and bundled hashes, and executable tokens are unchanged. FNO/GINO use
the pinned neuraloperator dependency. GNOT is obtained directly from its
upstream by `python scripts/fetch_gnot.py`; its three file hashes and commit are
fixed in that script and the adapter.
