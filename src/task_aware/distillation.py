"""Task-Aware Eq. 2/5 on top of the pinned, caller-supplied DistillModule.

No upstream implementation is copied or modified. Movement scores are supplied
per HardConcrete gate element; computing them from the checkpoint pair and
choosing parameter membership is a separate stage. Scientific coefficients and
the continuous-gate interpretation have no defaults here.
"""
import math
from collections.abc import Mapping

import torch
from torch import nn


def _number(value, name, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (value <= 0 if positive else value < 0)):
        raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}')
    return float(value)


class LayerwiseDistillLoss(nn.Module):
    """Make the layer reduction explicit for the original stacked-feature loss.

    The pinned DistillLoss averages over the layer dimension. Eq. 1 sums layer
    losses, so ``sum`` multiplies that original loss and its reported components
    by the number of aligned layers. This scales KD only, never prior/constraint.
    MSE/cosine weights and raw/log_sig cosine conventions remain explicit choices
    of the caller's original criterion; this wrapper does not select them.
    """

    def __init__(self, criterion, *, reduction):
        super().__init__()
        if reduction not in {'sum', 'mean'}:
            raise ValueError('Distillation layer reduction must be sum or mean')
        if isinstance(criterion, LayerwiseDistillLoss):
            raise ValueError('Do not wrap a layerwise loss twice')
        self.criterion = criterion
        self.reduction = reduction

    @property
    def l2_weight(self):
        return self.criterion.l2_weight

    @property
    def l1_weight(self):
        return self.criterion.l1_weight

    @property
    def cos_weight(self):
        return self.criterion.cos_weight

    @property
    def cos_type(self):
        return self.criterion.cos_type

    def forward(self, inputs, targets):
        if inputs.ndim != 4 or targets.shape != inputs.shape or inputs.shape[1] == 0:
            raise ValueError('KD requires matching (batch, layer, time, feature) tensors')
        loss, components = self.criterion(inputs, targets)
        factor = inputs.shape[1] if self.reduction == 'sum' else 1
        return loss * factor, tuple(component * factor for component in components)


class MovementPrior(nn.Module):
    """Fixed inverse-movement weights and differentiable per-unit retention.

    ``scores`` maps student-relative gate module paths to 1-D movement scores,
    ordered exactly as that gate's log_alpha. Coverage must include every enabled
    gate; no guessed unit membership or implicit zero scores are allowed.

    ``retention_probability`` uses P(z>0)=sigmoid(log_alpha+bias), the elementwise
    quantity underlying upstream l0_norm(). ``forward_mask`` uses the SAME gate
    outputs as the student forward (relaxed samples in train, compiled soft masks
    in eval). Both are explicit interpretations; the paper does not specify which
    continuous estimator its implementation uses. Forward-mask mode requires
    each declared gate to execute exactly once; skipped layerdrop gates reject.
    """

    def __init__(self, student, *, scores, coefficient, epsilon, gate_estimator):
        super().__init__()
        self.coefficient = _number(coefficient, 'Prior coefficient')
        self.epsilon = _number(epsilon, 'Prior epsilon', positive=True)
        if gate_estimator not in {'retention_probability', 'forward_mask'}:
            raise ValueError('Explicit gate estimator required: retention_probability or forward_mask')
        self.gate_estimator = gate_estimator
        if not isinstance(scores, Mapping) or not scores:
            raise ValueError('Nonempty per-gate movement scores required')
        enabled = {name: gate for name, gate in student.named_modules()
                   if isinstance(getattr(gate, 'log_alpha', None), nn.Parameter)}
        if set(scores) != set(enabled):
            raise ValueError('Movement score paths must cover exactly the enabled student gates')
        self.gate_paths = tuple(sorted(enabled))
        for index, path in enumerate(self.gate_paths):
            gate = enabled[path]
            if not hasattr(gate, 'bias') or gate.log_alpha.ndim != 1:
                raise ValueError(f'Not a supported HardConcrete gate: {path}')
            raw = torch.as_tensor(scores[path])
            if raw.dtype == torch.bool or raw.is_complex() or raw.shape != gate.log_alpha.shape:
                raise ValueError(f'Invalid per-unit movement score shape/type: {path}')
            values = raw.detach().to(device=gate.log_alpha.device, dtype=gate.log_alpha.dtype).clone()
            self._weights(values, path)
            self.register_buffer(f'scores_{index}', values)

    def _weights(self, scores, path):
        if not torch.isfinite(scores).all() or (scores < 0).any():
            raise ValueError(f'Movement scores must be finite and nonnegative: {path}')
        weights = (scores + self.epsilon).reciprocal()
        if not torch.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError(f'Inverse movement weights overflow/underflow: {path}')
        return weights

    def gates(self, student):
        enabled = {name for name, gate in student.named_modules()
                   if isinstance(getattr(gate, 'log_alpha', None), nn.Parameter)}
        if enabled != set(self.gate_paths):
            raise ValueError('Student gate topology changed after prior construction')
        return {path: student.get_submodule(path) for path in self.gate_paths}

    def forward(self, student, *, masks=None):
        gates = self.gates(student)
        if self.gate_estimator == 'forward_mask' and (masks is None or set(masks) != set(gates)):
            raise ValueError('Forward-mask prior requires exactly one observed output per gate')
        penalties = []
        for index, (path, gate) in enumerate(gates.items()):
            scores = getattr(self, f'scores_{index}')
            if scores.shape != gate.log_alpha.shape or scores.device != gate.log_alpha.device:
                raise ValueError(f'Prior/gate shape or device mismatch: {path}')
            if self.gate_estimator == 'retention_probability':
                retention = (gate.log_alpha + gate.bias).sigmoid()
            else:
                retention = masks[path]
            if (retention.shape != scores.shape or not torch.isfinite(retention).all()
                    or (retention < 0).any() or (retention > 1).any()):
                raise ValueError(f'Invalid gate retention values: {path}')
            penalties.append((self._weights(scores, path) * retention).sum())
        penalty = torch.stack(penalties).sum()
        if not torch.isfinite(penalty):
            raise ValueError('Movement penalty overflowed; check scores and epsilon')
        return penalty


def with_movement_prior(distill_module_class):
    """Return a joint-training subclass of the caller's original DistillModule.

    Pass the pinned ``lightning.DistillModule`` class explicitly; this module
    never guesses/imports an upstream checkout. Constructor keyword arguments
    remain the original ones, plus explicit movement score/settings and layer
    reduction. Use the original module with LayerwiseDistillLoss for further
    distillation without gates/prior. Original loaders and optimizer semantics
    remain unchanged; the Trainer/data entrypoint is a separate integration.
    """

    class TaskAwareDistillModule(distill_module_class):
        def __init__(self, *, movement_scores, prior_coefficient, prior_epsilon,
                     gate_estimator, distill_layer_reduction, **kwargs):
            if kwargs.get('use_reg') is not True:
                raise ValueError('Movement prior wrapper is for joint pruning with use_reg=True')
            kwargs['distill_loss'] = LayerwiseDistillLoss(
                kwargs['distill_loss'], reduction=distill_layer_reduction)
            super().__init__(**kwargs)
            teacher_parameters = {id(parameter) for parameter in self.teacher_model.parameters()}
            student_parameters = {id(parameter) for parameter in self.student_model.parameters()}
            projection_parameters = {id(parameter) for parameter in self.distill_linear_projs.parameters()}
            if teacher_parameters & (student_parameters | projection_parameters):
                raise ValueError('Teacher parameters must be independent of student/projections')
            self.movement_prior = MovementPrior(
                self.student_model, scores=movement_scores, coefficient=prior_coefficient,
                epsilon=prior_epsilon, gate_estimator=gate_estimator)
            self._base_total_key = None
            self._calibration_metrics = None

        def log_dict(self, dictionary, *args, **kwargs):
            if self._calibration_metrics is not None:
                self._calibration_metrics.update(dictionary)
                return
            # Original _step logs its base total. Suppress only that metric while
            # it runs; logging both totals would double-count validation means.
            if self._base_total_key is not None:
                dictionary = {key: value for key, value in dictionary.items()
                              if key != self._base_total_key}
            if dictionary:
                return super().log_dict(dictionary, *args, **kwargs)

        def calibration_terms(self, batch, batch_idx):
            """Return original KD and raw movement from ONE student forward.

            Original _step exposes differentiable loss tensors through its log
            dictionary. Capture them without a Trainer/logging side effect;
            do not reconstruct KD or resample HardConcrete masks for the prior.
            The Lagrangian is deliberately excluded from these two terms.
            """
            if (self._calibration_metrics is not None or self._base_total_key is not None
                    or self._trainer is not None):
                raise ValueError('Calibration requires an unattached, idle module')
            self._calibration_metrics = {}
            try:
                self._step(batch, batch_idx, 'calibration')
                return (self._calibration_metrics['calibration_loss_distill'],
                        self._calibration_metrics['calibration_loss_movement'])
            finally:
                self._calibration_metrics = None

        def _step(self, batch, batch_idx, mode):
            if self._base_total_key is not None:
                raise RuntimeError('Task-Aware steps cannot be reentrant')
            masks = {}
            handles = []

            def capture(path):
                def hook(gate, inputs, output):
                    if path in masks:
                        raise ValueError(f'Gate executed more than once in student forward: {path}')
                    # Keep the original autograd graph and sample; never detach
                    # or invoke the gate a second time for the penalty.
                    masks[path] = output
                return hook

            self._base_total_key = f'{mode}_loss'
            try:
                if self.movement_prior.gate_estimator == 'forward_mask':
                    for path, gate in self.movement_prior.gates(self.student_model).items():
                        handles.append(gate.register_forward_hook(capture(path)))
                base_loss = super()._step(batch, batch_idx, mode)
                penalty = self.movement_prior(self.student_model, masks=masks)
                weighted_prior = self.movement_prior.coefficient * penalty
                loss = base_loss + weighted_prior
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite Task-Aware loss; check explicit prior/KD settings')
            finally:
                for handle in handles:
                    handle.remove()
                self._base_total_key = None
            self.log_dict({f'{mode}_loss': loss,
                           f'{mode}_loss_movement': penalty,
                           f'{mode}_loss_movement_weighted': weighted_prior})
            return loss

    return TaskAwareDistillModule
