"""Validate DPHuBERT physical pruning against its deterministic masked model.

The upstream factory is supplied by the caller; no upstream implementation is
copied. A failed comparison never replaces the destination checkpoint.
"""
from copy import deepcopy
import math
import os
from pathlib import Path
import tempfile


def export_checked(model, config, model_factory, examples, output, *, rtol, atol):
    """Export only after strict reconstruction and numerical feature parity.

    ``examples`` yields the original loader's waveform tensors on the model's
    device. Tolerances are explicit verification choices. Returned diagnostics
    apply only to the supplied inputs, not to unseen audio or detection quality.
    The caller's model and configuration are left untouched.
    """
    import torch

    if not all(math.isfinite(value) and value >= 0 for value in (rtol, atol)):
        raise ValueError('Parity tolerances must be finite and nonnegative')
    parameter = next(model.parameters())

    def reconstruct(settings, state):
        # Old weight_norm modules contain non-leaf tensors and cannot reliably
        # be deep-copied. Rebuild from the upstream factory and strict state.
        # Construction must not advance the caller's CPU RNG.
        with torch.random.fork_rng(devices=[]):
            rebuilt = model_factory(**deepcopy(settings))
        rebuilt.to(device=parameter.device, dtype=parameter.dtype)
        rebuilt.load_state_dict(state, strict=True)
        return rebuilt.eval()

    reference = reconstruct(config, model.state_dict())
    # Compile deterministic soft masks before pruning a copy of the same state.
    # Do not replace nonzero masks by ones.
    batches = iter(examples)
    try:
        first = next(batches)
    except StopIteration as error:
        raise ValueError('Export requires at least one verification batch') from error
    with torch.inference_mode():
        reference(first)
    pruned = reconstruct(config, reference.state_dict())
    with torch.no_grad():
        conv, attention, feed_forward, heads, remaining_heads, widths = pruned.prune()
    exported_config = deepcopy(config)
    exported_config.update(
        extractor_conv_layer_config=conv,
        encoder_use_attention=attention,
        encoder_use_feed_forward=feed_forward,
        encoder_ff_interm_features=widths,
        extractor_prune_conv_channels=False,
        encoder_prune_attention_heads=False,
        encoder_prune_attention_layer=False,
        encoder_prune_feed_forward_intermediate=False,
        encoder_prune_feed_forward_layer=False,
    )
    if 'encoder_remaining_heads' in exported_config:
        exported_config['encoder_remaining_heads'] = remaining_heads
    else:
        exported_config['encoder_num_heads'] = heads
    # Upstream prune mutates tensor shapes; rebuild to refresh shape attributes.
    restored = reconstruct(exported_config, pruned.state_dict())

    count = 0
    max_error = 0.0

    def compare(waveforms):
        nonlocal count, max_error
        with torch.inference_mode():
            expected, expected_lengths = reference(waveforms)
            actual, actual_lengths = restored(waveforms)
        if not torch.isfinite(expected).all() or not torch.isfinite(actual).all():
            raise ValueError('Nonfinite output in export verification')
        try:
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
            if expected_lengths is None:
                if actual_lengths is not None:
                    raise AssertionError('Output lengths differ')
            else:
                torch.testing.assert_close(actual_lengths, expected_lengths, rtol=0, atol=0)
        except AssertionError as error:
            raise ValueError('Pruned export failed parity; checkpoint was not written') from error
        max_error = max(max_error, (actual - expected).abs().max().item())
        count += 1

    compare(first)
    for waveforms in batches:
        compare(waveforms)
    diagnostics = dict(verified_batches=count, rtol=rtol, atol=atol,
                       max_abs_error=max_error)
    artifact = dict(config=exported_config,
                    state_dict={key: value.detach().cpu() for key, value in restored.state_dict().items()},
                    export_verification=diagnostics)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix='.pruned-', delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(artifact, stream)
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return diagnostics
