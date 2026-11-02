"""Padding, in nucleotide space and kept separate from tokenization.

Tokenizing and padding are different decisions. Tokenizing is a lookup with one right
answer; padding is a modelling choice about where the real sequence sits inside the
window, and a sequence-to-signal model is position-sensitive, so getting it wrong shifts
every prediction. Folding padding into the tokenizer hides that choice behind a boolean.

Padding happens **before** tokenization, on the strings themselves, so that what you hand
the model is a sequence like any other and you can print it and see exactly what was added
and where. The pad character gets its own token id, so the ids still describe themselves
and :meth:`parnet.tokenization.RnaTokenizer.decode` can recover the original sequence.

The centre convention here is **ceil-left, floor-right**, matching the pre-padded 600 nt
source data and ``parnet_additional_utils.patch_datasets``. Note that
``parnet.data.datasets.ListDataset`` uses the opposite tie-break (floor-left, ceil-right);
for odd total padding the two disagree by one nucleotide. This module follows the data.

Padding is not free. An all-zero one-hot column is inert in the first convolution and not
afterwards: biases and batch-norm give the padded region activations comparable to real
sequence, and the dilated stack carries them back into it. Measured on the 21M, padding a
300 nt sequence to 600 moves the embedding by up to 0.55 at every position, the furthest
included, because the receptive field is wider than the window. Pad as little as possible
and never compare profiles padded to different lengths.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from parnet.tokenization import PAD_CHAR

__all__ = ['pad', 'pad_sizes', 'PAD_SIDE_CODES', 'Side']

#: Where the real sequence sits inside the window.
Side = Literal['left', 'right', 'center']

#: ``meta['pad_side']`` codes used by the dataset layer, mapped to the names used here.
#: ``-1`` and ``None`` both mean "do not pad".
PAD_SIDE_CODES: dict[int, Side | None] = {0: 'center', 1: 'left', 2: 'right', -1: None}

_SIDES: tuple[Side, ...] = ('left', 'right', 'center')


def _normalise_side(side: Side | int | None) -> Side | None:
    if isinstance(side, bool):  # bool is an int subclass; reject it explicitly
        raise ValueError(f'side must be one of {list(_SIDES)}, a pad_side code, or None; got {side!r}')
    if isinstance(side, int):
        if side not in PAD_SIDE_CODES:
            raise ValueError(f'unknown pad_side code {side!r}; known codes are {sorted(PAD_SIDE_CODES)}')
        return PAD_SIDE_CODES[side]
    if side is None or side in _SIDES:
        return side
    raise ValueError(f'side must be one of {list(_SIDES)}, a pad_side code, or None; got {side!r}')


def pad_sizes(length: int, target: int, side: Side | int | None) -> tuple[int, int]:
    """Return ``(left, right)`` padding for one sequence.

    ``center`` puts the extra nucleotide on the **left** when the total padding is odd,
    which is the convention the 600 nt source tiles were built with.
    """
    name = _normalise_side(side)
    deficit = target - length
    if deficit < 0:
        raise ValueError(
            f'sequence of length {length} is longer than the target {target}; '
            'padding does not truncate, so shorten the sequence yourself if that is what you want'
        )
    if name is None or deficit == 0:
        return 0, 0
    if name == 'left':
        return deficit, 0
    if name == 'right':
        return 0, deficit
    return deficit - deficit // 2, deficit // 2  # center: ceil-left, floor-right


def pad(
    sequences: str | Sequence[str],
    *,
    side: Side | int | None | Sequence[Side | int | None] = 'right',
    length: int | None = None,
    pad_char: str = PAD_CHAR,
) -> list[str]:
    """Pad nucleotide sequences to a common length, as strings.

    Args:
        sequences: A single sequence or a sequence of them.
        side: ``"left"``, ``"right"``, ``"center"``, a ``pad_side`` code from
            :data:`PAD_SIDE_CODES`, or ``None`` for no padding. Pass one value for all
            sequences, or one value per sequence.
        length: Target length. Defaults to the longest sequence present.
        pad_char: Character written into padded positions. The default is
            :data:`parnet.tokenization.PAD_CHAR`, which the tokenizer maps to its own id.

    Returns:
        A list of padded sequences, all of the same length, ready for the tokenizer.

    Raises:
        ValueError: If ``side`` is not recognised, if a per-sequence ``side`` list does not
            match the number of sequences, or if a sequence is longer than ``length``.

    Example:
        >>> pad(["ACGU", "AC"], side="center")
        ['ACGU', '-AC-']
    """
    if isinstance(sequences, str):
        sequences = [sequences]
    items = list(sequences)
    if len(items) == 0:
        raise ValueError('no sequences given')
    if not all(isinstance(s, str) for s in items):
        raise ValueError('pad() works on strings; tokenize after padding, not before')
    if len(pad_char) != 1:
        raise ValueError(f'pad_char must be a single character, got {pad_char!r}')

    lengths = [len(s) for s in items]
    target = max(lengths) if length is None else length

    if isinstance(side, (str, int)) or side is None:
        sides: list = [side] * len(items)
    else:
        sides = list(side)
        if len(sides) != len(items):
            raise ValueError(
                f'got {len(sides)} sides for {len(items)} sequences; pass one side, or a '
                'sequence of sides matching the number of sequences'
            )

    padded: list[str] = []
    for item, own_length, own_side in zip(items, lengths, sides):
        left, right = pad_sizes(own_length, target, own_side)
        if left + right + own_length != target:
            raise ValueError(
                f'sequence of length {own_length} cannot reach {target} with side={own_side!r}; '
                'side=None means no padding, so it cannot be combined with a longer target'
            )
        padded.append(pad_char * left + item + pad_char * right)
    return padded
