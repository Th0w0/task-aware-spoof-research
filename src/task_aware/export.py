"""Export DPHuBERT physical pruning with structural and disk reload checks.

The upstream factory is supplied by the caller; no upstream implementation is
copied. Masked/pruned drift is diagnostic; invalid exports never replace the
destination checkpoint.
"""
from copy import deepcopy
import math
import os
from pathlib import Path
import tempfile


def export_checked(model, config, model_factory, examples, output, *, rtol, atol):
    """Export after strict reconstruction and serialization verification.

    ``examples`` yields the original loader's waveform tensors on the model's
    device. Tolerances classify masked/pruned drift and verify disk reload;
    masked/pruned drift alone never prevents export. Returned diagnostics apply
    only to the supplied inputs, not to unseen audio or detection quality.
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
    masked_model_allclose = True

    def compare(waveforms):
        nonlocal count, max_error, masked_model_allclose
        with torch.inference_mode():
            expected, expected_lengths = reference(waveforms)
            actual, actual_lengths = restored(waveforms)
        if not torch.isfinite(expected).all() or not torch.isfinite(actual).all():
            raise ValueError('Nonfinite output in export verification')
        if actual.shape != expected.shape:
            raise ValueError('Pruned output shape differs from masked model')
        try:
            if expected_lengths is None:
                if actual_lengths is not None:
                    raise AssertionError('Output lengths differ')
            else:
                torch.testing.assert_close(actual_lengths, expected_lengths, rtol=0, atol=0)
        except AssertionError as error:
            raise ValueError('Pruned output lengths differ; checkpoint was not written') from error
        masked_model_allclose &= torch.allclose(actual, expected, rtol=rtol, atol=atol)
        max_error = max(max_error, (actual - expected).abs().max().item())
        count += 1

    compare(first)
    for waveforms in batches:
        compare(waveforms)
    diagnostics = dict(verified_batches=count, rtol=rtol, atol=atol,
                       max_abs_error=max_error,
                       masked_model_allclose=masked_model_allclose,
                       serialization_verified=True)
    artifact = dict(config=exported_config,
                    state_dict={key: value.detach().cpu() for key, value in restored.state_dict().items()},
                    export_verification=diagnostics)
    for value in artifact['state_dict'].values():
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite state in pruned export')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix='.pruned-', delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(artifact, stream)
        # Check the actual serialized checkpoint before atomic publication.
        loaded = torch.load(temporary, map_location='cpu', weights_only=True)
        disk_model = reconstruct(loaded['config'], loaded['state_dict'])
        for key, value in artifact['state_dict'].items():
            torch.testing.assert_close(loaded['state_dict'][key], value, rtol=0, atol=0)
        with torch.inference_mode():
            expected, expected_lengths = restored(first)
            actual, actual_lengths = disk_model(first)
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        if expected_lengths is None:
            if actual_lengths is not None:
                raise ValueError('Output lengths changed after serialization')
        else:
            torch.testing.assert_close(actual_lengths, expected_lengths, rtol=0, atol=0)
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return diagnostics
