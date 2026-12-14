"""Instance-local GINO execution adapter for NeuralOperator 2.0.0 CSR sums.

The official integral-transform forward function is retained with one local
global binding: its CSR reduction calls PyTorch's native segmented reduction.
No package module, neighborhood, kernel, parameter or state-dict name changes.
"""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from types import FunctionType, MethodType

import torch


ADAPTER_ID = 'neuralop-2.0.0-native-csr-segment-reduce-v1'
UPSTREAM_INTEGRAL_SHA256 = 'e95c698adf158b80ab2fe1c4ac34e989a84d8496032a155bce76ca95b2a006d4'
UPSTREAM_CSR_SHA256 = 'dc9ceddbf08813be23ab141feee877caa8f459923d80f678e7106fc07ea15a74'


def segment_csr_native(src, indptr, reduction, use_scatter=False):
    """Same ordered CSR sum/mean, including zero-valued empty neighborhoods."""
    if reduction not in ('sum', 'mean'):
        raise ValueError('reduce must be one of mean, sum')
    if use_scatter:
        raise ValueError('native CSR adapter requires the frozen no-torch-scatter path')
    if src.ndim == 2:
        if indptr.ndim != 1:
            raise ValueError('unbatched CSR requires one offset row')
        axis, offsets = 0, indptr
    elif src.ndim == 3:
        if indptr.ndim != 2 or indptr.shape[0] not in (1, src.shape[0]):
            raise ValueError('batched CSR requires shared offset rows')
        if not torch.equal(indptr, indptr[:1].expand_as(indptr)):
            raise ValueError('NeuralOperator native CSR uses one shared neighborhood per batch')
        axis, offsets = 1, indptr[:1].expand(src.shape[0], -1).contiguous()
    else:
        raise ValueError('GINO CSR features must be [edges,channels] or [batch,edges,channels]')
    result = torch.segment_reduce(src, 'sum', offsets=offsets, axis=axis)
    if reduction == 'mean':
        counts = (offsets[..., 1:] - offsets[..., :-1]).clamp_min(1)
        result = result / counts.unsqueeze(-1)
    # The pinned official fallback allocates torch.zeros without a dtype.
    return result.to(torch.get_default_dtype())


def rebind_reduction(forward, reducer):
    """Clone the pinned function's globals for one instance, never monkeypatch."""
    function = getattr(forward, '__func__', forward)
    bindings = dict(function.__globals__)
    bindings['segment_csr'] = reducer
    cloned = FunctionType(function.__code__, bindings, function.__name__,
                          function.__defaults__, function.__closure__)
    cloned.__kwdefaults__ = function.__kwdefaults__
    return cloned


def enable_native_csr(model):
    """Opt one fresh GINO instance into the verified execution adapter."""
    import neuralop
    from neuralop.layers.integral_transform import IntegralTransform
    from neuralop.layers.segment_csr import segment_csr
    if neuralop.__version__ != '2.0.0' or getattr(model, 'model_name', None) != 'gino':
        raise ValueError('this execution adapter is specific to registered GINO / neuralop 2.0.0')
    for obj, expected in ((IntegralTransform, UPSTREAM_INTEGRAL_SHA256),
                          (segment_csr, UPSTREAM_CSR_SHA256)):
        if hashlib.sha256(Path(inspect.getfile(obj)).read_bytes()).hexdigest() != expected:
            raise ValueError('installed NeuralOperator numerical source differs from audited SHA')
    transforms = [model.backend.gno_in.integral_transform, model.backend.gno_out.integral_transform]
    identity = {
        'id': ADAPTER_ID,
        'backend': 'torch_segment_reduce_v1',
        'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'upstream_integral_sha256': UPSTREAM_INTEGRAL_SHA256,
        'upstream_csr_sha256': UPSTREAM_CSR_SHA256,
        'neighborhood_and_radius_changed': False,
        'kernel_and_weighting_changed': False,
        'state_dict_compatible': True,
    }
    if getattr(model, 'unified_execution_adapter', None) == identity:
        for transform in transforms:
            function = transform.forward.__func__
            reducer = function.__globals__.get('segment_csr')
            if function.__code__ is not IntegralTransform.forward.__code__ or \
                    not callable(reducer) or reducer.__code__.co_code != segment_csr_native.__code__.co_code:
                raise ValueError('registered CSR instance binding changed')
        return model
    for transform in transforms:
        if type(transform) is not IntegralTransform or transform.use_torch_scatter:
            raise ValueError('only the registered official native integral transforms are eligible')
        if transform.forward.__func__ is not IntegralTransform.forward:
            raise ValueError('integral-transform forward already adapted')
    function = rebind_reduction(IntegralTransform.forward, segment_csr_native)
    for transform in transforms:
        transform.forward = MethodType(function, transform)
    model.unified_execution_adapter = identity
    return model
