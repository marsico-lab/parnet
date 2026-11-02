"""Padding has its own id, the model can read it, and the output space is explicit."""

import functools
import warnings

import pytest
import torch

from parnet.outputs import to_probs
from parnet.padding import pad
from parnet.tokenization import N_CHANNELS, PAD_INDEX, RnaTokenizer, ids_to_onehot


def _small_model():
    from parnet import layers
    from parnet.models import RBPNet

    torch.manual_seed(0)
    model = RBPNet(
        num_tasks=2,
        layers=2,
        embedding_dim=8,
        use_projection=False,
        head_layer=functools.partial(
            layers.TargetControlMix,
            mix_coeff_layer=layers.PooledProbMixCoeff,
            use_maximum_target_control_logprob=True,  # convex rule takes a unit-range coefficient
        ),
    )
    return model.eval()


@pytest.fixture
def tok():
    return RnaTokenizer()


def test_padding_is_not_n(tok):
    """The two mean different things, so they are different ids."""
    assert PAD_INDEX != tok.encode('N')[0]
    assert PAD_INDEX >= N_CHANNELS


def test_padding_and_n_are_the_same_column_to_the_model():
    """They must be: the released models take four input channels."""
    oh = ids_to_onehot(torch.tensor([[0, 4, PAD_INDEX]]))
    assert oh.shape == (1, 4, 3)
    assert torch.equal(oh[0, :, 1], torch.zeros(4)), 'N'
    assert torch.equal(oh[0, :, 2], torch.zeros(4)), 'padding'


def test_decode_returns_the_original_sequence(tok):
    ids = tok(pad(['ACGUACGU', 'ACG'], side='center'))['input_ids']
    assert tok.decode(ids[0]) == 'ACGUACGU'
    assert tok.decode(ids[1]) == 'ACG', 'padding dropped, original recovered'


def test_decode_can_show_the_padding(tok):
    ids = tok(pad(['ACGU', 'AC'], side='left'))['input_ids']
    assert tok.decode(ids[1], keep_padding=True) == '--AC'


def test_decode_does_not_restore_t(tok):
    """T and U share an id; U is what comes back, and that is the only loss."""
    assert tok.decode(tok('ACGT')['input_ids'][0]) == 'ACGU'


# -- the output contract ----------------------------------------------------------------


def test_mask_is_always_present_for_ids(tok):
    model = _small_model()
    ids = tok(pad(['ACGUACGUAC', 'ACGU'], side='right'))['input_ids']
    with torch.no_grad():
        out = model(input_ids=ids)
    assert out['mask'].shape == ids.shape
    assert out['mask'].dtype == torch.bool
    assert torch.equal(out['mask'], ids != PAD_INDEX)


def test_mask_is_all_true_for_onehot_input(tok):
    """Padding is not derivable from a one-hot, so every position is reported as real."""
    model = _small_model()
    onehot = ids_to_onehot(tok(pad(['ACGU', 'AC'], side='right'))['input_ids'])
    with torch.no_grad():
        out = model(onehot)
    assert out['mask'].shape == (2, 4)
    assert bool(out['mask'].all()), 'key presence is never used as information'


def test_to_probs_is_the_default(tok):
    model = _small_model()
    ids = tok(pad(['ACGUACGUAC', 'ACGU'], side='right'))['input_ids']
    with torch.no_grad():
        out = model(input_ids=ids)
    total = out['target'].sum(-1)
    assert torch.allclose(total, torch.ones_like(total), atol=1e-5), 'probabilities by default'


def test_nothing_is_spent_on_padding(tok):
    """A distribution over positions should not include positions that do not exist."""
    model = _small_model()
    ids = tok(pad(['ACGUACGUAC', 'ACGU'], side='right'))['input_ids']
    keep = ids != PAD_INDEX
    with torch.no_grad():
        out = model(input_ids=ids, to_probs=True)
    on_pad = out['target'].masked_fill(keep.unsqueeze(1), 0.0).sum()
    assert float(on_pad) == 0.0, 'padded positions must receive no probability'


def test_exclude_padding_false_reproduces_the_whole_window_softmax(tok):
    model = _small_model()
    ids = tok(pad(['ACGUACGUAC', 'ACGU'], side='right'))['input_ids']
    keep = ids != PAD_INDEX
    with torch.no_grad():
        out = model(input_ids=ids, to_probs=True, exclude_padding=False)
    spent = out['target'].masked_fill(keep.unsqueeze(1), 0.0).sum()
    assert float(spent) > 0.0, 'this is what training actually normalised over'


def test_mask_padding_still_works_but_warns(tok):
    model = _small_model()
    ids = tok(pad(['ACGUACGUAC', 'ACGU'], side='right'))['input_ids']
    with torch.no_grad(), pytest.warns(DeprecationWarning, match='exclude_padding'):
        out = model(input_ids=ids, to_probs=True, mask_padding=False)
    keep = ids != PAD_INDEX
    assert float(out['target'].masked_fill(keep.unsqueeze(1), 0.0).sum()) > 0.0


# -- the helper is the flag --------------------------------------------------------------


def test_converting_afterwards_is_identical_to_the_flag(tok):
    """forward(to_probs=True) is a call to to_probs, so the two routes cannot drift."""
    model = _small_model()
    ids = tok(pad(['ACGUACGUAC', 'ACGU'], side='right'))['input_ids']
    with torch.no_grad():
        inline = model(input_ids=ids, to_probs=True)
        raw = model(input_ids=ids, to_probs=False)
    after = to_probs(raw)
    for track in ('target', 'control', 'total'):
        assert torch.equal(inline[track], after[track]), track


def test_to_probs_accepts_a_single_track(tok):
    model = _small_model()
    ids = tok(pad(['ACGUACGUAC', 'ACGU'], side='right'))['input_ids']
    with torch.no_grad():
        raw = model(input_ids=ids, to_probs=False)
    one = to_probs(raw['total'], mask=raw['mask'])
    assert torch.equal(one, to_probs(raw)['total'])


def test_to_probs_passes_other_keys_through(tok):
    model = _small_model()
    ids = tok(pad(['ACGU', 'AC'], side='right'))['input_ids']
    with torch.no_grad():
        raw = model(input_ids=ids, to_probs=False)
    converted = to_probs(raw)
    assert set(converted) == set(raw)
    assert torch.equal(converted['mix_coeff'], raw['mix_coeff'])


def test_to_probs_rejects_float16():
    """float16 exp underflows inside the range the model produces at long L."""
    with pytest.raises(TypeError, match='float16'):
        to_probs(torch.zeros(1, 2, 8, dtype=torch.float16))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64, torch.bfloat16])
def test_to_probs_accepts_the_safe_dtypes(dtype):
    out = to_probs(torch.zeros(1, 2, 8, dtype=dtype))
    assert out.dtype == dtype


def test_unnormalised_total_warns_once(tok, monkeypatch):
    """The .exp() trap: warn where the object is created, not where it is misused."""
    import parnet.models as models_module

    monkeypatch.setattr(models_module, '_WARNED_UNNORMALISED', False)
    model = _small_model()
    ids = tok(['ACGUACGU'])['input_ids']
    with torch.no_grad():
        # A convex head is normalised, so force the condition the warning is about.
        out = model(input_ids=ids, to_probs=False)
        out['total'] = out['total'] + 50.0
        with pytest.warns(UserWarning, match='parnet.to_probs'):
            models_module._warn_once_if_unnormalised(out)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            models_module._warn_once_if_unnormalised(out)  # second time is silent


def test_converting_twice_is_refused(tok):
    """Softmaxing a probability profile flattens it towards uniform and still sums to 1."""
    model = _small_model()
    ids = tok(pad(['ACGUACGUAC', 'ACGU'], side='right'))['input_ids']
    with torch.no_grad():
        out = model(input_ids=ids)  # already probabilities
    with pytest.raises(ValueError, match='already a probability distribution'):
        to_probs(out)
    with pytest.raises(ValueError, match='already a probability distribution'):
        to_probs(out['target'], mask=out['mask'])


def test_log_space_is_not_mistaken_for_probabilities(tok):
    """The guard must not fire on the thing it exists to convert."""
    model = _small_model()
    ids = tok(['ACGUACGUAC'])['input_ids']
    with torch.no_grad():
        raw = model(input_ids=ids, to_probs=False)
    converted = to_probs(raw)
    assert torch.allclose(converted['target'].sum(-1), torch.ones(1, 2), atol=1e-5)
