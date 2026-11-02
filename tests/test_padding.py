"""Tests for padding, which happens in nucleotide space before tokenization."""

import pytest
import torch

from parnet.padding import PAD_SIDE_CODES, pad, pad_sizes
from parnet.tokenization import PAD_CHAR, PAD_INDEX, RnaTokenizer, TokenizationError


@pytest.fixture
def tok():
    return RnaTokenizer()


# -- the tokenizer does not pad, and always returns one shape ------------------------


def test_equal_lengths_stack(tok):
    out = tok(['ACGT', 'UGCA'])
    assert out['input_ids'].shape == (2, 4)
    assert 'attention_mask' not in out, 'padding carries its own id; nothing travels alongside'


def test_ragged_is_refused_and_both_ways_out_are_named(tok):
    with pytest.raises(TokenizationError) as e:
        tok(['ACGT', 'AC'])
    msg = str(e.value)
    assert 'parnet.padding.pad' in msg, 'the padding route must be named'
    assert 'one at a time' in msg, 'the looping route must be named'


def test_batched_is_gone_and_says_so(tok):
    with pytest.raises(TokenizationError, match='batched= was removed'):
        tok(['ACGT', 'AC'], batched=False)


# -- padding happens on strings -------------------------------------------------------


def test_pad_returns_strings():
    assert pad(['ACGU', 'AC'], side='right') == ['ACGU', 'AC--']


def test_right_padding_puts_the_sequence_first():
    assert pad(['ACGT', 'AC'], side='right')[1] == 'AC--'


def test_left_padding_puts_the_sequence_last():
    assert pad(['ACGT', 'AC'], side='left')[1] == '--AC'


def test_a_single_string_is_accepted():
    assert pad('AC', length=4, side='right') == ['AC--']


def test_pad_char_is_configurable():
    assert pad(['ACGU', 'AC'], side='right', pad_char='N') == ['ACGU', 'ACNN']


def test_pad_char_must_be_one_character():
    with pytest.raises(ValueError, match='single character'):
        pad(['AC'], length=4, pad_char='--')


def test_pad_refuses_pre_tokenized_input():
    with pytest.raises(ValueError, match='tokenize after padding'):
        pad([[0, 1, 2]], length=4)


# -- sides ----------------------------------------------------------------------------


def test_centre_tie_break_is_ceil_left():
    """The 600 nt source tiles were built ceil-left, floor-right; follow the data.

    parnet.data.datasets.ListDataset uses the opposite tie-break. For odd total padding
    the two differ by one nucleotide, which is a real shift in a position-sensitive model.
    """
    assert pad_sizes(length=2, target=5, side='center') == (2, 1)
    assert pad_sizes(length=3, target=6, side='center') == (2, 1)
    assert pad_sizes(length=2, target=6, side='center') == (2, 2), 'even padding is symmetric'


def test_centre_padding_on_an_odd_deficit():
    assert pad(['ACGTA', 'AC'], side='center')[1] == '--AC-'


# -- the dataset layer's integer codes ------------------------------------------------


def test_pad_side_codes_match_the_dataset_layer():
    """meta['pad_side']: 0=center, 1=left, 2=right, -1=none."""
    assert PAD_SIDE_CODES == {0: 'center', 1: 'left', 2: 'right', -1: None}


@pytest.mark.parametrize(
    ('code', 'expected'),
    [(0, (2, 1)), (1, (3, 0)), (2, (0, 3)), (-1, (0, 0))],
)
def test_codes_and_names_agree(code, expected):
    assert pad_sizes(length=2, target=5, side=code) == expected
    assert pad_sizes(length=2, target=5, side=PAD_SIDE_CODES[code]) == expected


def test_a_bool_is_not_a_pad_side_code():
    """True would otherwise silently mean code 1, i.e. left."""
    with pytest.raises(ValueError, match='pad_side code'):
        pad_sizes(length=2, target=5, side=True)


def test_unknown_code_is_rejected():
    with pytest.raises(ValueError, match='unknown pad_side code'):
        pad_sizes(length=2, target=5, side=7)


def test_unknown_name_is_rejected():
    with pytest.raises(ValueError, match="got 'middle'"):
        pad_sizes(length=2, target=5, side='middle')


# -- per-sequence sides ----------------------------------------------------------------


def test_each_sequence_can_have_its_own_side():
    assert pad(['AC', 'AC', 'AC'], side=['left', 'right', 'center'], length=4) == [
        '--AC',
        'AC--',
        '-AC-',
    ]


def test_wrong_number_of_sides_is_rejected():
    with pytest.raises(ValueError, match='matching the number of sequences'):
        pad(['AC', 'AC'], side=['left'])


# -- targets ----------------------------------------------------------------------------


def test_default_target_is_the_longest():
    assert [len(s) for s in pad(['ACGTA', 'AC'])] == [5, 5]


def test_explicit_target_longer_than_every_sequence():
    out = pad(['ACGT', 'AC'], side='right', length=10)
    assert [len(s) for s in out] == [10, 10]
    assert sum(c != PAD_CHAR for s in out for c in s) == 6


def test_padding_never_truncates():
    with pytest.raises(ValueError, match='does not truncate'):
        pad(['ACGTACGT'], length=4)


def test_side_none_with_a_longer_target_is_an_error():
    """None means 'do not pad', which cannot also mean 'reach this length'."""
    with pytest.raises(ValueError, match='cannot be combined'):
        pad(['ACGT', 'AC'], side=None)


# -- round trip ---------------------------------------------------------------------------


def test_padded_strings_tokenize_to_the_pad_id(tok):
    ids = tok(pad(['ACGT', 'AC'], side='right'))['input_ids']
    assert ids[1].tolist() == [0, 1, PAD_INDEX, PAD_INDEX]


def test_padding_is_the_all_zero_column_to_the_model(tok):
    """PAD and N are the same column once one-hot; the distinction lives on the ids."""
    from parnet.tokenization import ids_to_onehot

    oh = ids_to_onehot(tok(pad(['ACGT', 'AC'], side='right'))['input_ids'])
    assert torch.equal(oh[1, :, 2:], torch.zeros(4, 2))
    assert oh[1, :, :2].sum() == 2
