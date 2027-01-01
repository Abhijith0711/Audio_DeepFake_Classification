import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.datasets.atadd_manifest_dataset import collate_manifest_batch, collate_paired_batch
from src.training.losses.ft_rcl import ft_rcl_loss
from src.training.selection import metric_value, type_average_auroc
from test_trainer_smoke import CONFIG, _Dev, _Paired, _trainer

ROOT = Path(__file__).resolve().parents[1]
ALPHA = {"speech": 1.0, "music": 0.3}


def _inputs(n=4, seed=0):
    torch.manual_seed(seed)
    logits = [torch.randn(n, 2, requires_grad=True) for _ in range(2)]
    raw = [torch.randn(n, 8, 5, requires_grad=True) for _ in range(2)]
    return logits, raw, torch.tensor([0, 1] * (n // 2))


def _loss(logits, raw, labels, types, eta, **kwargs):
    sig = [F.normalize(r, dim=-1) for r in raw]
    return ft_rcl_loss(*logits, labels, *sig, types, eta, ALPHA, **kwargs)


def test_per_clip_gate_matches_a_hand_computation():
    logits, raw, labels = _inputs()
    types, eta = ["speech", "music", "speech", "music"], [0.25, 1.0, 0.5, 0.75]
    _, parts = _loss(logits, raw, labels, types, eta, gate_scope="per_clip")
    p_clean, p_deg = [F.softmax(z, dim=1)[:, 1] for z in logits]
    s_clean, s_deg = [F.normalize(r, dim=-1) for r in raw]
    expected = 0.0
    for i in range(4):
        weight = ALPHA[types[i]] * 2 * abs(p_clean[i] - 0.5) * eta[i]
        expected += weight * ((p_clean[i] - p_deg[i]) ** 2 + 0.5 * (1 - (s_clean[i] * s_deg[i]).sum(-1)).mean())
    assert parts["coherence"].item() == pytest.approx((expected / 4).item(), abs=1e-6)


def test_type_weight_reaches_only_its_own_clip_when_gated_per_clip():
    def degraded_grad(scope, second_type):
        logits, raw, labels = _inputs(2)
        _loss(logits, raw, labels, ["speech", second_type], 1.0, gate_scope=scope)[0].backward()
        return raw[1].grad[0]

    assert torch.allclose(degraded_grad("per_clip", "speech"), degraded_grad("per_clip", "music"))
    assert not torch.allclose(degraded_grad("batch", "speech"), degraded_grad("batch", "music"))


@pytest.mark.parametrize("scope", ["batch", "per_clip"])
@pytest.mark.parametrize("pc_loss", ["mse", "js"])
def test_detach_clean_moves_only_the_degraded_view(scope, pc_loss):
    logits, raw, labels = _inputs()
    kwargs = {"gate_scope": scope, "pc_loss": pc_loss, "detach_clean": True}
    _loss(logits, raw, labels, ["speech"] * 4, 1.0, **kwargs)[0].backward()
    clean_only = logits[0].detach().clone().requires_grad_()
    nn.CrossEntropyLoss()(clean_only, labels).backward()
    assert torch.allclose(logits[0].grad, clean_only.grad)
    assert raw[0].grad is None or torch.all(raw[0].grad == 0)
    assert raw[1].grad.abs().sum() > 0


def test_total_is_the_sum_of_the_logged_parts():
    logits, raw, labels = _inputs()
    total, p = _loss(logits, raw, labels, ["speech"] * 4, 1.0, beta=1.0, gate_scope="per_clip")
    assert total.item() == pytest.approx((p["loss_cls_clean"] + p["loss_cls_deg"] + p["coherence"]).item())


def test_unknown_gate_scope_is_rejected():
    logits, raw, labels = _inputs()
    with pytest.raises(ValueError, match="gate_scope"):
        _loss(logits, raw, labels, ["speech"] * 4, 1.0, gate_scope="clip")


def test_type_average_auroc_weights_types_equally_and_skips_single_class():
    labels = [0, 1, 0, 0, 1, 1, 1]
    scores = [0.1, 0.9, 0.8, 0.9, 0.1, 0.2, 0.5]
    types = ["a", "a", "b", "b", "b", "b", "c"]
    assert type_average_auroc(labels, scores, types) == pytest.approx(0.5)
    assert metric_value(labels, scores, types, "type_avg_auroc") == pytest.approx(0.5)
    assert np.isnan(type_average_auroc([1, 1], [0.1, 0.2], ["a", "a"]))


def _stage1_config():
    config = yaml.safe_load((ROOT / "configs/proposed/e7_ft_rcl_stage1.yaml").read_text())
    config["audio"] = CONFIG["audio"]
    config["training"] = {**config["training"], "batch_size": 8}
    config["selection"]["degraded_dev_samples"] = 16
    return config


@pytest.mark.parametrize("mode", ["M1", "M2", "M3"])
def test_stage1_config_trains_selects_and_logs(tmp_path, mode, monkeypatch):
    from src.robustness.conditions import all_training_conditions
    from src.training import selection

    without_mp3 = [c for c in all_training_conditions() if c.family != "mp3_codec"]
    monkeypatch.setattr(selection, "all_training_conditions", lambda: without_mp3)
    trainer = _trainer(tmp_path, mode, _stage1_config())
    dev = _Dev()
    dev.sample_rate = CONFIG["audio"]["sample_rate"]
    trainer.fit(
        DataLoader(_Paired(), batch_size=4, collate_fn=collate_paired_batch),
        DataLoader(dev, batch_size=8, collate_fn=collate_manifest_batch),
        nn.CrossEntropyLoss(), epochs=1, patience=5,
    )
    row = pd.read_csv(tmp_path / "training_history.csv").iloc[0]
    assert row["max_severity"] == 4
    assert (tmp_path / "best.pt").exists()
    assert 0.0 <= row["dev_degraded_score"] <= 1.0
    if mode == "M3":
        assert row["train_coherence"] > 0
        assert row["train_loss"] == pytest.approx(
            row["train_loss_cls_clean"] + row["train_loss_cls_deg"] + row["train_coherence"], rel=1e-5
        )


def test_screen_uses_dev_only_and_the_control_has_no_coherence():
    spec = importlib.util.spec_from_file_location("screen", ROOT / "scripts/run_stage1_screen.py")
    screen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(screen)
    for name in (*screen.RUNS, *screen.SWEEP):
        command = screen.build_command(name, 42)
        assert command[command.index("--eval-splits") + 1] == "dev"
    control = screen.build_command("control", 42)
    assert control[control.index("--mode") + 1] == "M2"
    assert "ft_rcl.gamma_pc=0.0" in control
