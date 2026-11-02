"""Converting PARNET output between log space and probability space.

The model returns **log-probabilities over position**, not logits. Three facts make the
conversion worth a function rather than a method call:

1. ``target`` and ``control`` are normalised along the length axis, but ``total`` is not
   for log-space-mixed models such as the released 21M, where the mixing coefficient is
   added as an unbounded logit and shifts the whole profile by a constant. Its raw values
   reach ``+721``, and float32 ``exp`` overflows above ``88.7``, so ``.exp()`` returns
   ``inf``. ``softmax`` subtracts the maximum first and removes exactly that offset.
2. Padded positions must be excluded from the normalisation, which a bare ``softmax``
   call does not do.
3. float16 is unsafe here and should fail loudly rather than silently underflow.

Use :func:`to_probs` rather than ``.exp()`` or ``.softmax(-1)``. ``forward(to_probs=True)``
is implemented as a call to it, so the two routes cannot drift apart.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

__all__ = ['to_probs', 'TRACKS']

#: The output keys that carry a profile over position.
TRACKS = ('target', 'control', 'total')

#: Floating dtypes whose ``exp`` keeps the range PARNET produces. float16 rounds to zero
#: below about -17.3, which is inside the range at L >= 10,000, so real positions would
#: underflow to exact zeros and become indistinguishable from padding.
_SAFE_DTYPES = (torch.float32, torch.float64, torch.bfloat16)


def _check_dtype(track: torch.Tensor) -> None:
    if track.dtype not in _SAFE_DTYPES:
        raise TypeError(
            f'to_probs does not accept {track.dtype}: its exp underflows to zero inside the '
            'range PARNET produces, so real positions would become indistinguishable from '
            'padding. Cast to float32, float64 or bfloat16 first.'
        )


def _looks_like_probabilities(track: torch.Tensor) -> bool:
    """Has this track already been converted?

    A probability profile is non-negative and sums to 1 along the length axis. A log-space
    track cannot pass both tests: a normalised one is non-positive everywhere, so its sum
    is far below 1, and an offset `total` sums to roughly its length times the offset. The
    two spaces are nowhere near each other, so this is a cheap and unambiguous check.
    """
    if bool((track < 0).any()):
        return False
    with torch.no_grad():
        return bool((track.float().sum(dim=-1) - 1.0).abs().max() < 1e-2)


def _one(track: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    _check_dtype(track)
    if _looks_like_probabilities(track):
        raise ValueError(
            'this track is already a probability distribution over position: it is '
            'non-negative and sums to 1 along the length axis. Converting twice does not '
            'fail on its own -- it flattens the profile towards uniform while still summing '
            'to 1 -- so it is refused here instead. forward() returns probabilities by '
            'default; pass to_probs=False if you want the log space to convert yourself.'
        )
    if mask is None:
        return track.softmax(dim=-1)
    if mask.dim() != 2:
        raise ValueError(f'mask must be (batch, length); got shape {tuple(mask.shape)}')
    if bool(mask.all()):
        return track.softmax(dim=-1)
    # Send padded positions to -inf before the softmax, so they receive no probability and
    # the real positions sum to 1 on their own. They come back as exactly 0.0, which is the
    # true probability of a position that does not exist.
    return track.masked_fill(~mask.bool().unsqueeze(1), float('-inf')).softmax(dim=-1)


def to_probs(
    outputs: Mapping[str, torch.Tensor] | torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor] | torch.Tensor:
    """Convert log-space tracks to probabilities over position.

    Args:
        outputs: The dict returned by :meth:`parnet.models.RBPNet.forward`, or a single
            ``(batch, tasks, length)`` track.
        mask: ``(batch, length)`` bool, True at real positions. For the dict form it is
            taken from ``outputs['mask']`` unless given here.

    Returns:
        The same shape as the input: a dict with ``target``, ``control`` and ``total``
        converted and every other key passed through, or a single converted track.
        Padded positions are exactly ``0.0``.

    Raises:
        TypeError: If the track is float16.

    Example:
        >>> probs = to_probs(out)                            # doctest: +SKIP
        >>> total = to_probs(out["total"], mask=out["mask"])  # doctest: +SKIP
    """
    if isinstance(outputs, torch.Tensor):
        return _one(outputs, mask)

    if mask is None:
        mask = outputs.get('mask')
    converted = dict(outputs)
    for track in TRACKS:
        if track in converted and isinstance(converted[track], torch.Tensor):
            converted[track] = _one(converted[track], mask)
    return converted
