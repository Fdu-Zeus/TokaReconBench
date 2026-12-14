"""Device-agnostic model plugins consuming only canonical benchmark views.

The package root stays importable without the optional ML environment so that
provenance and policy checks can run before PyTorch is installed.  Runtime
types are imported explicitly from :mod:`rdsbench.models.base`.
"""
