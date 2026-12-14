"""Batched native-grid loss; derivative coordinates may vary between records."""
import torch


def native_loss(prediction, target, mask, r, z, *, field_weight=1., gradient_weight=.05):
    """Return weighted pseudo-Huber field/gradient terms per native record.

    Defaults preserve the original recipe. Physical GS terms live in gs.py.
    """
    if prediction.shape != target.shape or mask.shape != target.shape:
        raise ValueError("prediction, target and mask must have identical native shapes")
    error = torch.where(mask, prediction - target, 0.)
    field = ((torch.sqrt(1 + error.square()) - 1) * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)
    if gradient_weight == 0:
        return field_weight * field
    def coefficients(axis):
        if axis.ndim == 1: axis = axis[None]
        left, right = axis[:, 1:-1] - axis[:, :-2], axis[:, 2:] - axis[:, 1:-1]
        return (-right / (left * (left + right)), (right - left) / (left * right),
                left / (right * (left + right)))
    ar, br, cr = coefficients(r)
    az, bz, cz = coefficients(z)
    dr = ar[:, None] * error[:, 1:-1, :-2] + br[:, None] * error[:, 1:-1, 1:-1] + cr[:, None] * error[:, 1:-1, 2:]
    dz = az[:, :, None] * error[:, :-2, 1:-1] + bz[:, :, None] * error[:, 1:-1, 1:-1] + cz[:, :, None] * error[:, 2:, 1:-1]
    support = mask[:, 1:-1, 1:-1] & mask[:, :-2, 1:-1] & mask[:, 2:, 1:-1] & mask[:, 1:-1, :-2] & mask[:, 1:-1, 2:]
    penalty = torch.sqrt(1 + dr.square()) + torch.sqrt(1 + dz.square()) - 2
    gradient = torch.where(support, penalty, 0.).sum((1, 2)) / support.sum((1, 2)).clamp_min(1)
    return field_weight * field + gradient_weight * gradient
