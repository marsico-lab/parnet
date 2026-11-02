import functools
import warnings

import captum
import gin
import torch
import torch.nn as nn

import parnet.tokenization as _tokenization
from parnet.layers import ResConvBlock1D, StemConv1D, TargetControlMix, _LegacyStateMixin
from parnet.utils import sequence_to_onehot

_WARNED_UNNORMALISED = False


def _warn_once_if_unnormalised(outputs: dict) -> None:
    """Warn the first time a log-space `total` is returned that does not sum to 1.

    Log-space mixing adds an unbounded coefficient to an already-normalised target
    profile, which shifts the whole thing by a constant. The result is still the right
    shape, but it is not a log-probability, and `.exp()` on it overflows float32. Users
    reach for `.exp()` because it is the obvious inverse of `.log()`, so the warning fires
    where the object is created rather than where it is misused.

    Once per process: this is a property of the model, not of the call.
    """
    global _WARNED_UNNORMALISED
    if _WARNED_UNNORMALISED:
        return
    total = outputs.get('total')
    if total is None or not torch.is_floating_point(total):
        return
    with torch.no_grad():
        offset = torch.logsumexp(total.float(), dim=-1)
        if bool((offset.abs() > 1e-3).any()):
            _WARNED_UNNORMALISED = True
            warnings.warn(
                "this model's `total` track is NOT normalised in log space: the mixing "
                'coefficient is added as an unbounded logit, which shifts the profile by a '
                'constant (up to several hundred). Do not call .exp() on it -- it overflows '
                'float32 to inf. Use parnet.to_probs(outputs) instead. `target` and '
                '`control` are unaffected.',
                UserWarning,
                stacklevel=3,
            )


def _deprecated_from_sequence(replacement: str):
    """Mark a convenience method that takes raw strings as deprecated.

    These methods route through :func:`parnet.utils.sequence_to_onehot`, which turns a
    lowercase sequence into an all-zero tensor and then returns a confident prediction from
    it. That is not fixable without changing what the method accepts, so the method goes
    instead: the tokenizer raises on the same input. The warning names the replacement
    rather than only the problem, because a deprecation nobody can act on is noise.
    """

    def decorate(method):
        @functools.wraps(method)
        def wrapper(self, *args, **kwargs):
            warnings.warn(
                f'{method.__name__} is deprecated and will be removed at 1.0. Tokenize '
                f'explicitly instead:\n'
                f'    encoded = RnaTokenizer()(sequences)\n'
                f'    {replacement}\n'
                f'Until it is removed this method still silently accepts a lowercase '
                f'sequence as all-N and returns a confident prediction for it.',
                DeprecationWarning,
                stacklevel=2,
            )
            return method(self, *args, **kwargs)

        return wrapper

    return decorate


@gin.configurable()
class RBPNet(_LegacyStateMixin, nn.Module):
    """Implements the RBPNet model as described in Horlacher et al. (2023), DOI: https://doi.org/10.1186/s13059-023-03015-7."""

    def __init__(
        self,
        num_tasks: int = None,
        layers: int = 9,
        dilation: int = 1.75,
        stem_layer: nn.Module = StemConv1D,
        body_layer: nn.Module = ResConvBlock1D,
        head_layer: nn.Module = TargetControlMix,
        embedding_dim: int = 128,
        use_projection: bool = True,
    ):
        """Initializes RBPNet.

        Args:
            num_tasks (int): Number of tasks (i.e. eCLIP tracks).
            layers (int, optional): Number of body layer, e.g. residual blocks. Defaults to 9.
            dilation (float, optional): Dilation coeff. for convolutions in the body layers. The i'th body layer will have a coeff. of floor(dilation**i). Defaults to 1.75.
            head_layer (nn.Module, optional): Layer to use for the output head. Defaults to LinearProjection.
            use_projection (bool, optional): Whether to apply the linear projection layer
                between body and head. When False, the head reads the body's own output
                directly (identity in place of the projection conv). Previously only
                achievable by monkey-patching model.projection after construction (see
                parnet_additional_utils.load_parnet_model's bypass_projection, used for
                legacy checkpoints predating this layer) -- exposed here as a real
                constructor/gin argument instead. Defaults to True.
        """
        super().__init__()

        if num_tasks is None:
            # We could infer this from the dataset, but let's keep it explicit for now.
            raise ValueError('num_tasks must be specified in the gin config file.')

        self.stem = stem_layer()
        self.body = nn.Sequential(*[body_layer(dilation=int(dilation**i)) for i in range(layers)])

        # final linear projection layer to produce sequence embeddings
        if use_projection:
            self.projection = nn.LazyConv1d(embedding_dim, kernel_size=1, bias=False, padding='same')
        else:
            self.projection = nn.Identity()

        if head_layer is None:
            raise ValueError('head_layer must be specified.')
        self.head = head_layer(num_tasks)

        # Dummy forward pass to initialize weights. Not strictly required, but allows us
        # to print a proper summary of the model with pytorch_lightning and get the correct
        # number of parameters.
        _ = self(torch.zeros(2, 4, 100, dtype=torch.float32))

    def forward(
        self,
        sequence: torch.Tensor | None = None,
        *,
        to_probs: bool = True,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        exclude_padding: bool = True,
        mask_padding: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict the target, control and total tracks.

        By default the tracks come back as **probabilities over position**, which is the
        space they can be read and compared in. Pass `to_probs=False` to get the head
        output unmodified, which is what training uses.

        In log space the tracks are log-probabilities, not logits.
        `target` and `control` are normalised along the length axis.
        `total` is normalised too for convex mixing, but not for log-space mixing such as the released 21M, where the mixing coefficient is added as an unbounded logit and shifts the whole profile by a constant; its `exp()` overflows, so convert with `parnet.to_probs` rather than by hand.

        Args:
            sequence: One-hot sequences of shape (batch, channels, length).
            to_probs: Return probabilities over position instead of log-probabilities. Defaults to True.
                Implemented as a call to `parnet.to_probs`, so converting afterwards gives an identical result.
            input_ids: Token ids of shape (batch, length), as an alternative to `sequence`.
                Padding carries its own id, so these are self-describing and no mask has to be passed with them.
            attention_mask: Accepted for symmetry with the tokenizer and unused; padding is read from `input_ids` instead.
            exclude_padding: With `to_probs`, normalise over real positions only, so no probability is spent on positions that do not exist.
                Padded positions come back as exactly 0.0. Requires `input_ids`; a one-hot input has already lost the distinction between padding and `N`, and is a silent no-op.
                Set it False to reproduce training-time normalisation, which ran over the whole window.
            mask_padding: Deprecated name for `exclude_padding`.

        Returns:
            `target`, `control` and `total` of shape (batch, tasks, length), `mix_coeff` and `target_weight` of shape (batch, tasks), and `mask` of shape (batch, length).
            `mask` is always present, and is all-True when padding is not derivable from the input.
        """
        if mask_padding is not None:
            warnings.warn(
                'mask_padding was renamed exclude_padding and will be removed at 1.0.',
                DeprecationWarning,
                stacklevel=2,
            )
            exclude_padding = mask_padding
        if sequence is None and input_ids is None:
            raise ValueError('pass either a one-hot `sequence` (B, 4, L) or `input_ids` (B, L)')
        if sequence is not None and input_ids is not None:
            raise ValueError('pass `sequence` or `input_ids`, not both')
        # Keep the ids: once they are a one-hot, padding and N are the same column.
        padding_ids = input_ids
        if sequence is None:
            sequence = input_ids
        # `attention_mask` is accepted for API symmetry with the tokenizer's output and is
        # deliberately unused: padding is encoded as N, an all-zero column, which already
        # contributes nothing to any convolution.
        del attention_mask

        # Accept either the (B, 4, L) float one-hot this model has always taken, or the
        # (B, L) integer ids produced by parnet.tokenization.RnaTokenizer, so that
        # `model(**tokenizer(seqs))` works without the caller one-hotting by hand. Ids are
        # distinguished by rank and dtype, never by value, so a 2-D float tensor is still
        # rejected downstream rather than silently reinterpreted.
        if sequence.dim() == 2 and not torch.is_floating_point(sequence):
            from parnet.tokenization import ids_to_onehot

            sequence = ids_to_onehot(sequence)

        x = self.stem(sequence)
        x = self.body(x)
        # `projection` is None when the model has none, which is the case for every
        # currently released checkpoint. Guarding here keeps the knowledge of whether a
        # projection exists in the model rather than in a config that could disagree
        # with the weights.
        if self.projection is not None:
            x = self.projection(x)

        x = self.head(x)

        if isinstance(x, torch.Tensor):
            x = {'total': x}

        # `mask` is always present, so callers never infer which positions are real from
        # the presence or absence of a key. Padding carries its own id, so `input_ids` is
        # enough to derive it; a one-hot input has already lost the distinction, and every
        # position is then reported as real.
        if padding_ids is not None:
            mask = padding_ids != _tokenization.PAD_INDEX
        else:
            mask = torch.ones(sequence.shape[0], sequence.shape[-1], dtype=torch.bool, device=sequence.device)
        x['mask'] = mask

        if to_probs:
            from parnet.outputs import to_probs as _to_probs

            # An all-True mask means 'treat every position as real', which is the
            # whole-window softmax training used. Passing None here would instead let
            # the helper fall back to x['mask'] and silently re-enable exclusion.
            x = _to_probs(x, mask=mask if exclude_padding else torch.ones_like(mask))
        else:
            _warn_once_if_unnormalised(x)
        return x

    @classmethod
    def from_pretrained(cls, stem, *, map_location='cpu', strict: bool = True):
        """Load a model saved as ``<stem>.safetensors`` + ``<stem>.config.json``.

        Returns the model in eval mode. See :mod:`parnet.pretrained` for the format and
        for why the weights, not the config, decide whether a projection exists.
        """
        from parnet.pretrained import from_pretrained as _from_pretrained

        return _from_pretrained(stem, map_location=map_location, strict=strict)

    def save_pretrained(self, stem, *, name=None, extra=None):
        """Write this model as ``<stem>.safetensors`` + ``<stem>.config.json``."""
        from parnet.pretrained import save_pretrained as _save_pretrained

        return _save_pretrained(self, stem, name=name, extra=extra)

    @_deprecated_from_sequence('model(**encoded)')
    def predict_from_sequence(self, sequences: str | list[str], *, to_probs: bool = True) -> dict[str, torch.Tensor]:
        """Predicts RBP binding probabilities from a sequence.

        Args:
            sequence (str): Sequence(s) to predict from.
            to_probs (bool, optional): Whether to convert logits to probabilities. Defaults to False.

        Returns:
            torch.Tensor: Predicted binding probabilities.
        """

        if isinstance(sequences, str):
            sequences = [sequences]

        # one-hot encode sequence(s)
        sequence_onehot = torch.stack([sequence_to_onehot(s) for s in sequences]).float()

        return self.forward(sequence_onehot, to_probs=to_probs)

    def embed(self, sequence: torch.Tensor, aggregation: str | None = None) -> torch.Tensor:
        """Returns sequence embeddings.

        Args:
            sequence (torch.Tensor): Batched one-hot encoded sequences.
            aggregation (str, optional): One of 'mean' or 'center'. Defaults to None.
        """
        x = self.stem(sequence)
        x = self.body(x)
        # Same guard as forward(): `projection` is None for checkpoints that have none,
        # which is every released model loaded from a legacy pickle. Calling None(x)
        # here would raise TypeError from inside embed() with no useful message.
        if self.projection is not None:
            x = self.projection(x)

        if aggregation is None:
            return x

        if aggregation == 'mean':
            return x.mean(dim=-1)
        elif aggregation == 'center':
            return x[:, :, x.shape[-1] // 2]
        else:
            raise ValueError('aggregation must be one of "mean", "center" or None.')

    @_deprecated_from_sequence("model.embed(encoded['input_ids'])")
    def embed_from_sequence(self, sequences: str | list[str], aggregation: str = None):
        if isinstance(sequences, str):
            sequences = [sequences]

        # one-hot encode sequence(s)
        sequence_onehot = torch.stack([sequence_to_onehot(s) for s in sequences]).float()

        return self.embed(sequence_onehot, aggregation=aggregation)

    def explain(self, sequence: torch.Tensor, task_idx: int, track='target'):
        """Returns attribution maps for the given task and track.

        Args:
            sequence (torch.Tensor): Batched one-hot encoded sequences of shape (batch_size, num_channels, sequence_length).
            task_idx (int): Index of the task to explain.
            track (str, optional): Track to explain. Defaults to 'target'.
        """
        # NOTE: In the future we should support explaination for all tasks and tracks at once.

        def _explain_forward(inputs):
            pred = self.forward(inputs)[track][:, task_idx, :].softmax(dim=-1)
            return (pred * pred.detach()).sum(dim=-1)

        return captum.attr.InputXGradient(_explain_forward).attribute(sequence)

    def explain_from_sequence(self, sequences, task_idx: int, track='target'):
        if isinstance(sequences, str):
            sequences = [sequences]

        # one-hot encode sequence(s)
        sequence_onehot = torch.stack([sequence_to_onehot(s) for s in sequences]).float()

        return self.explain(sequence_onehot, task_idx, track=track)
