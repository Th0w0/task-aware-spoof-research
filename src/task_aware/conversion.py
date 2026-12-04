"""Checked TorchAudio wav2vec2 -> DPHuBERT conversion without Base defaults.

Fairseq -> TorchAudio remains the official TorchAudio importer's job. This
module verifies the next boundary and does not replace a Fairseq parity check.
"""
from copy import deepcopy
import math
import os
from pathlib import Path
import tempfile


def dphubert_config(source):
    """Read the unpruned TorchAudio architecture; preserve its raw waveform input."""
    import torch

    conv = source.feature_extractor.conv_layers
    transformer = source.encoder.transformer
    layers = transformer.layers
    if not len(conv) or not len(layers):
        raise ValueError('Expected nonempty wav2vec2 convolution and Transformer stacks')
    if any(type(layer.attention).__name__ != 'SelfAttention' for layer in layers):
        raise ValueError('Only standard wav2vec2 attention is supported, not WavLM')

    def uniform(values, name):
        values = list(values)
        if any(value != values[0] for value in values):
            raise ValueError(f'DPHuBERT requires a shared {name}')
        return values[0]

    first_norm = conv[0].layer_norm
    if isinstance(first_norm, torch.nn.GroupNorm):
        mode = 'group_norm'
        if any(layer.layer_norm is not None for layer in conv[1:]):
            raise ValueError('Unsupported convolution normalization layout')
    elif all(isinstance(layer.layer_norm, torch.nn.LayerNorm) for layer in conv):
        mode = 'layer_norm'
    else:
        raise ValueError('Unsupported convolution normalization layout')
    norm_first = uniform((layer.layer_norm_first for layer in layers), 'normalization order')
    if transformer.layer_norm_first != (not norm_first):
        raise ValueError('Unsupported Transformer stack normalization order')
    dropout = uniform([transformer.dropout.p] + [layer.dropout.p for layer in layers]
                      + [layer.feed_forward.output_dropout.p for layer in layers], 'dropout')
    pos = transformer.pos_conv_embed.conv
    projection = source.encoder.feature_projection
    return dict(
        extractor_mode=mode,
        extractor_conv_layer_config=[(layer.conv.out_channels, layer.conv.kernel_size[0],
                                      layer.conv.stride[0]) for layer in conv],
        extractor_conv_bias=uniform((layer.conv.bias is not None for layer in conv), 'conv bias setting'),
        encoder_embed_dim=projection.projection.out_features,
        encoder_projection_dropout=projection.dropout.p,
        encoder_pos_conv_kernel=pos.kernel_size[0], encoder_pos_conv_groups=pos.groups,
        encoder_num_layers=len(layers), encoder_use_attention=[True] * len(layers),
        encoder_use_feed_forward=[True] * len(layers),
        encoder_num_heads=[layer.attention.num_heads for layer in layers],
        encoder_head_dim=uniform((layer.attention.head_dim for layer in layers), 'attention head dimension'),
        encoder_attention_dropout=uniform((layer.attention.dropout for layer in layers), 'attention dropout'),
        encoder_ff_interm_features=[layer.feed_forward.intermediate_dense.out_features for layer in layers],
        encoder_ff_interm_dropout=uniform((layer.feed_forward.intermediate_dropout.p for layer in layers),
                                         'intermediate dropout'),
        encoder_dropout=dropout, encoder_layer_norm_first=norm_first,
        encoder_layer_drop=transformer.layer_drop,
        aux_num_out=None if source.aux is None else source.aux.out_features,
        # TorchAudio's model consumes the tensors it receives without waveform
        # normalization. Preserve this boundary, not a guessed Fairseq task flag.
        normalize_waveform=False,
        extractor_prune_conv_channels=False, encoder_prune_attention_heads=False,
        encoder_prune_attention_layer=False, encoder_prune_feed_forward_intermediate=False,
        encoder_prune_feed_forward_layer=False,
    )


def convert_torchaudio_checked(source, model_factory, examples, output, *, rtol, atol):
    """Convert and save only after strict weights, features and disk reload checks.

    The caller supplies the pinned upstream DPHuBERT factory and waveform batches
    from the original loader. No gates or pruning are introduced here. This
    conversion must preserve outputs: unlike pruning it changes no architecture.
    """
    import torch

    if not all(math.isfinite(value) and value >= 0 for value in (rtol, atol)):
        raise ValueError('Conversion tolerances must be finite and nonnegative')
    config = dphubert_config(source)
    first_parameter = next(source.parameters())
    if any(parameter.device != first_parameter.device or parameter.dtype != first_parameter.dtype
           for parameter in source.parameters()):
        raise ValueError('Conversion requires a single parameter device and dtype')
    with torch.random.fork_rng(devices=[]):
        converted = model_factory(**deepcopy(config))
    converted.to(device=first_parameter.device, dtype=first_parameter.dtype)
    source_modules = dict(source.named_modules())
    target_modules = dict(converted.named_modules())
    for name, module in source_modules.items():
        if isinstance(module, (torch.nn.LayerNorm, torch.nn.GroupNorm)):
            target = target_modules.get(name)
            if target is None or module.eps != target.eps:
                raise ValueError(f'Normalization epsilon mismatch at {name}')
    state = dict(source.state_dict())
    position_prefix = 'encoder.transformer.pos_conv_embed.conv.'
    modern_keys = [position_prefix + 'parametrizations.weight.original0',
                   position_prefix + 'parametrizations.weight.original1']
    if any(key in state for key in modern_keys):
        parametrizations = source.encoder.transformer.pos_conv_embed.conv.parametrizations.weight
        if (not all(key in state for key in modern_keys) or len(parametrizations) != 1
                or type(parametrizations[0]).__name__ != '_WeightNorm'
                or parametrizations[0].dim != 2):
            raise ValueError('Unsupported positional convolution parametrization')
        # PyTorch's documented compatibility hook maps legacy g/v to
        # original0/original1. DPHuBERT needs the reverse key representation.
        for current, legacy in zip(modern_keys, ('weight_g', 'weight_v')):
            key = position_prefix + legacy
            if key in state:
                raise ValueError('Ambiguous positional weight normalization keys')
            state[key] = state.pop(current)
    target_state = converted.state_dict()
    # DPHuBERT adds an all-ones, nontrainable CNN mask-folding buffer/parameter.
    # Every other key must agree; no strict=False or arbitrary key dropping.
    extra = set(target_state) - set(state)
    if extra != {'feature_extractor.dummy_weight'} or set(state) - set(target_state):
        raise ValueError('Unexpected state keys at TorchAudio/DPHuBERT boundary')
    state['feature_extractor.dummy_weight'] = torch.ones_like(target_state['feature_extractor.dummy_weight'])
    converted.load_state_dict(state, strict=True)
    converted.eval()
    modes = [(module, module.training) for module in source.modules()]
    batches = 0
    max_error = 0.0
    first = None
    try:
        source.eval()
        for waveforms in examples:
            if first is None:
                first = waveforms
            with torch.inference_mode():
                expected, expected_lengths = source(waveforms)
                actual, actual_lengths = converted(waveforms)
                expected_layers, _ = source.extract_features(waveforms)
                actual_layers, _ = converted.extract_features(waveforms)
            if len(expected_layers) != config['encoder_num_layers'] or len(actual_layers) != len(expected_layers) + 1:
                raise ValueError('Unexpected intermediate feature indexing')
            for target, reference in [(actual, expected)] + list(zip(actual_layers[1:], expected_layers)):
                if not torch.isfinite(target).all() or not torch.isfinite(reference).all():
                    raise ValueError('Nonfinite features in conversion')
                torch.testing.assert_close(target, reference, rtol=rtol, atol=atol)
                max_error = max(max_error, (target - reference).abs().max().item())
            if expected_lengths is None:
                if actual_lengths is not None:
                    raise ValueError('Output lengths changed during conversion')
            else:
                torch.testing.assert_close(actual_lengths, expected_lengths, rtol=0, atol=0)
            batches += 1
    finally:
        for module, training in modes:
            module.training = training
    if batches == 0:
        raise ValueError('Conversion requires at least one verification batch')
    diagnostics = dict(verified_batches=batches, verified_layers=config['encoder_num_layers'],
                       max_abs_error=max_error, rtol=rtol, atol=atol,
                       torch_version=str(torch.__version__))
    artifact = dict(config=config, state_dict={key: value.detach().cpu()
                    for key, value in converted.state_dict().items()}, conversion_verification=diagnostics)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix='.converted-', delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(artifact, stream)
        loaded = torch.load(temporary, map_location='cpu', weights_only=True)
        with torch.random.fork_rng(devices=[]):
            reloaded = model_factory(**loaded['config'])
        reloaded.to(device=first_parameter.device, dtype=first_parameter.dtype)
        reloaded.load_state_dict(loaded['state_dict'], strict=True)
        reloaded.eval()
        with torch.inference_mode():
            expected, _ = converted(first)
            actual, _ = reloaded(first)
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return diagnostics
