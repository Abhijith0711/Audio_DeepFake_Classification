import torch
import torch.nn as nn
import torch.nn.functional as F

_JS_EPS = 1e-6


def _as_distribution(p, eps=_JS_EPS):
    """Two-class probabilities, clamped and renormalized, in FP32."""
    p = p.float()
    if p.ndim == 1:
        p = p.clamp(eps, 1.0 - eps)
        p = torch.stack((1.0 - p, p), dim=-1)
    else:
        p = p.clamp(min=eps)
        p = p / p.sum(dim=-1, keepdim=True)
    return p


def _reduce(values, reduction):
    if reduction == "mean":
        return values.mean()
    if reduction == "none":
        return values
    raise ValueError(f"Unknown reduction: {reduction}")


def jensen_shannon_divergence(p, q, eps=_JS_EPS, reduction="mean"):
    """Jensen-Shannon divergence between two-class distributions, in FP32.

    Probabilities are clamped away from zero before the logarithm. The per-example
    value is clamped at zero so a tiny negative from rounding cannot enter the loss.
    """
    p = _as_distribution(p, eps)
    q = _as_distribution(q, eps)
    m = (0.5 * (p + q)).clamp(min=eps)
    m = m / m.sum(dim=-1, keepdim=True)
    kl_pm = torch.sum(p * (p.log() - m.log()), dim=-1)
    kl_qm = torch.sum(q * (q.log() - m.log()), dim=-1)
    return _reduce((0.5 * (kl_pm + kl_qm)).clamp(min=0.0), reduction)


def prediction_coherence_loss(p_clean, p_deg, pc_loss="mse", reduction="mean"):
    """Coherence between the clean and degraded predictions.

    ``mse`` is the mean squared difference of P(fake). ``js`` is the
    Jensen-Shannon divergence of the two-class distributions. ``reduction="none"``
    returns one value per clip.
    """
    if pc_loss == "mse":
        p_clean = p_clean.float()
        p_deg = p_deg.float()
        if p_clean.ndim == 2:
            p_clean = p_clean[:, 1]
            p_deg = p_deg[:, 1]
        return _reduce((p_clean - p_deg) ** 2, reduction)

    if pc_loss == "js":
        return jensen_shannon_divergence(p_clean, p_deg, reduction=reduction)

    raise ValueError(f"Unknown pc_loss: {pc_loss}")


def ftsc_loss(s_clean, s_deg, reduction="mean"):
    distance = 1.0 - (s_clean * s_deg).sum(dim=-1)
    if reduction == "none":
        return distance.flatten(1).mean(dim=1) if distance.ndim > 1 else distance
    return _reduce(distance, reduction)


def type_gating_weights(types, type_alpha, p_clean, gate="full", uniform_type_weights=False):
    """Per-example type and confidence factors. Severity is applied by the caller.

    ``full`` uses both factors. ``no_confidence`` keeps type weights only.
    ``no_type`` keeps confidence only. ``uniform_type_weights`` sets every type
    weight to 1.
    """
    if gate not in ("full", "no_confidence", "no_type"):
        raise ValueError(f"type_gating_weights does not apply to gate {gate!r}")

    if uniform_type_weights or gate == "no_type":
        alpha = torch.ones(len(types), device=p_clean.device, dtype=torch.float32)
    else:
        weights = [float(type_alpha.get(type_name, 1.0)) for type_name in types]
        alpha = torch.tensor(weights, device=p_clean.device, dtype=torch.float32)

    if gate == "no_confidence":
        confidence = torch.ones_like(alpha)
    else:
        confidence = (p_clean.detach().float() - 0.5).abs() * 2.0

    return alpha * confidence


def robustness_weight(
    types,
    type_alpha,
    p_clean,
    severity_eta,
    gate="full",
    uniform_type_weights=False,
):
    """Scalar weight on the robustness terms.

    ``full``: mean(type weight × clean-view confidence × severity).
    ``no_confidence``: mean(type weight × severity).
    ``no_type``: mean(confidence × severity).
    ``none``: severity only.
    """
    if gate == "none":
        return p_clean.new_tensor(float(severity_eta))

    if gate not in ("full", "no_confidence", "no_type"):
        raise ValueError(f"Unknown gate mode: {gate}")

    per_example = type_gating_weights(
        types,
        type_alpha,
        p_clean,
        gate=gate,
        uniform_type_weights=uniform_type_weights,
    )
    return (per_example * float(severity_eta)).mean()


def per_clip_robustness_weight(
    types,
    type_alpha,
    p_clean,
    severity_eta,
    gate="full",
    uniform_type_weights=False,
):
    """One weight per clip, with the same factors as ``robustness_weight``.

    ``severity_eta`` is a scalar or one value per clip.
    """
    eta = torch.as_tensor(severity_eta, device=p_clean.device, dtype=torch.float32)
    if gate == "none":
        return eta.expand(len(types))

    return eta * type_gating_weights(
        types,
        type_alpha,
        p_clean,
        gate=gate,
        uniform_type_weights=uniform_type_weights,
    )


def ft_rcl_loss(
    logits_clean,
    logits_deg,
    labels,
    s_clean,
    s_deg,
    types,
    severity_eta,
    type_alpha,
    beta=0.5,
    gamma_pc=1.0,
    gamma_ftsc=0.5,
    criterion=None,
    gate="full",
    pc_loss="mse",
    uniform_type_weights=False,
    gate_scope="batch",
    detach_clean=False,
):
    """Dual classification loss plus the gated coherence terms.

    ``gate_scope="batch"`` multiplies the batch-mean weight by the batch-mean
    coherence, so every clip in a batch gets the same weight. ``"per_clip"``
    weights each clip's own coherence before averaging.

    ``detach_clean`` stops coherence gradients through the clean view, so only the
    degraded view moves. The clean view still learns from its classification loss.
    """
    if gate_scope not in ("batch", "per_clip"):
        raise ValueError(f"Unknown gate_scope: {gate_scope}")

    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    # Loss terms are always computed in FP32, even if the model ran under autocast.
    logits_clean = logits_clean.float()
    logits_deg = logits_deg.float()
    s_clean = s_clean.float()
    s_deg = s_deg.float()

    p_clean_full = F.softmax(logits_clean, dim=1)
    p_deg_full = F.softmax(logits_deg, dim=1)
    p_clean = p_clean_full[:, 1]
    p_deg = p_deg_full[:, 1]

    loss_cls_clean = criterion(logits_clean, labels)
    loss_cls_deg = criterion(logits_deg, labels)

    pc_target = p_clean_full.detach() if detach_clean else p_clean_full
    sig_target = s_clean.detach() if detach_clean else s_clean
    pc_per_clip = prediction_coherence_loss(pc_target, p_deg_full, pc_loss=pc_loss, reduction="none")
    ftsc_per_clip = ftsc_loss(sig_target, s_deg, reduction="none")
    l_pc = pc_per_clip.mean()
    l_ftsc = ftsc_per_clip.mean()

    gate_args = {"gate": gate, "uniform_type_weights": uniform_type_weights}
    if gate_scope == "per_clip":
        weights = per_clip_robustness_weight(types, type_alpha, p_clean, severity_eta, **gate_args)
        w_rob = weights.mean()
        coherence = (weights * (gamma_pc * pc_per_clip + gamma_ftsc * ftsc_per_clip)).mean()
    else:
        w_rob = robustness_weight(types, type_alpha, p_clean, severity_eta, **gate_args)
        coherence = w_rob * (gamma_pc * l_pc + gamma_ftsc * l_ftsc)

    total = loss_cls_clean + beta * loss_cls_deg + coherence

    parts = {
        "loss_cls_clean": loss_cls_clean.detach(),
        "loss_cls_deg": loss_cls_deg.detach(),
        "l_pc": l_pc.detach(),
        "l_ftsc": l_ftsc.detach(),
        "w_rob": w_rob.detach(),
        "coherence": coherence.detach(),
    }

    return total, parts
