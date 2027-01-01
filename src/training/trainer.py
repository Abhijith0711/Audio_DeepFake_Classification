import logging

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.evaluation.metrics import calculate_metrics
from src.evaluation.plotting import save_training_curves
from src.evaluation.prediction_analysis import type_average_f1
from src.models.ft_rcl_detector import FTRCLDetector
from src.models.mobilenet_v3_audio import MobileNetV3SmallAudio
from src.training.losses.ft_rcl import ft_rcl_loss
from src.training.run_artifacts import (
    append_train_log,
    save_training_history,
    write_run_summary,
)
from src.training.schedulers.robustness_curriculum import (
    max_severity_for_epoch,
    severity_eta,
    should_early_stop,
)
from src.training.selection import (
    cache_degraded_dev,
    check_selection_metric,
    checkpoint_is_eligible,
    metric_value,
    selection_score,
    type_average_auroc,
)

logger = logging.getLogger(__name__)


class Trainer:
    def __init__(
        self,
        config,
        project_root,
        experiment_dir,
        figure_dir,
        frontend,
        device,
        mode="M0",
    ):
        self.config = config
        self.project_root = project_root
        self.experiment_dir = experiment_dir
        self.figure_dir = figure_dir
        self.frontend = frontend
        self.device = device
        self.mode = mode

        ft_cfg = config.get("ft_rcl", {})
        self.beta = ft_cfg.get("beta", 0.5)
        self.gamma_pc = ft_cfg.get("gamma_pc", 1.0)
        self.gamma_ftsc = ft_cfg.get("gamma_ftsc", 0.5)
        self.gate = ft_cfg.get("gate", "full")
        self.pc_loss = ft_cfg.get("pc_loss", "mse")
        self.uniform_type_weights = bool(ft_cfg.get("uniform_type_weights", False))
        self.gate_scope = ft_cfg.get("gate_scope", "batch")
        self.detach_clean = bool(ft_cfg.get("detach_clean", False))
        self.signature_stage = int(ft_cfg.get("signature_stage", 3))
        self.type_alpha = ft_cfg.get(
            "type_alpha",
            {"speech": 1.0, "singing": 1.0, "music": 0.3, "sound": 0.5},
        )
        curriculum = ft_cfg.get("curriculum", {})
        self.epoch_milestones = curriculum.get("epoch_milestones", [1, 6, 13])
        self.severity_milestones = curriculum.get("severity_milestones", [1, 3, 4])
        self.final_stage_epoch = int(self.epoch_milestones[-1]) if self.epoch_milestones else 1

        selection_cfg = config.get("selection", {})
        self.eligible_from_final_stage = bool(selection_cfg.get("eligible_from_final_stage", False))
        self.use_degraded_dev = bool(selection_cfg.get("use_degraded_dev", False))
        self.clean_metric = selection_cfg.get("clean_metric", "macro_f1")
        self.degraded_dev_samples = int(selection_cfg.get("degraded_dev_samples", 256))
        train_cfg = config["training"]
        self.degraded_dev_seed = int(selection_cfg.get("degraded_dev_seed", train_cfg.get("seed", 42)))

        if mode == "M0":
            self.model = MobileNetV3SmallAudio(num_classes=2).to(device)
            self.subband = None
        else:
            self.model = FTRCLDetector(
                num_classes=2,
                signature_stage=self.signature_stage,
            ).to(device)
            self.subband = self.model.subband_pool

        self.history = []
        self.loss_parts = {}
        self.best_score = -1e9
        self.best_epoch = 0
        self.best_max_severity = None

        self.min_epoch_for_early_stop = int(train_cfg.get("min_epoch_for_early_stop", 1))
        self.amp_enabled = device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=train_cfg["learning_rate"],
            weight_decay=train_cfg["weight_decay"],
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=0.5,
            patience=2,
        )

    def checkpoint_eligible(self, epoch):
        return checkpoint_is_eligible(
            epoch,
            self.mode,
            self.eligible_from_final_stage,
            self.final_stage_epoch,
        )

    def autocast(self):
        return torch.amp.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=self.amp_enabled,
        )

    def _forward_clean(self, waveforms):
        x = self.frontend(waveforms)

        if self.mode == "M0":
            with self.autocast():
                return self.model(x)

        if isinstance(self.model, FTRCLDetector):
            with self.autocast():
                logits, signature, u = self.model(
                    x,
                    waveforms=waveforms,
                    current_epoch=getattr(self, "current_epoch", 1),
                )
            return logits, signature, u

        raise RuntimeError("Unexpected model type")

    def train_one_epoch(self, loader, criterion, epoch):
        self.current_epoch = epoch
        self.model.train()

        running_loss = 0.0
        correct = 0
        total = 0
        part_sums = {}

        paired = self.mode != "M0"

        for batch in tqdm(loader, desc="Training", leave=False):
            if paired:
                clean_w, deg_w, labels, types, meta = batch
                labels = labels.to(self.device, non_blocking=True)
                clean_w = clean_w.to(self.device, non_blocking=True)
                deg_w = deg_w.to(self.device, non_blocking=True)

                max_sev = max_severity_for_epoch(epoch, self.epoch_milestones, self.severity_milestones)

                if isinstance(meta, list):
                    severities = [m["severity"] for m in meta]
                    etas = [severity_eta(s, max_sev) for s in severities]
                    eta = etas if self.gate_scope == "per_clip" else float(np.mean(etas))
                    types_list = types
                else:
                    eta = severity_eta(meta.get("severity", 1), max_sev)
                    types_list = types

                self.optimizer.zero_grad(set_to_none=True)

                # Log-mel stays in FP32. Float16 autocast underflows log(1e-10) to -inf.
                if self.mode == "M1":
                    x_deg = self.frontend(deg_w)
                else:
                    x_clean = self.frontend(clean_w)
                    x_deg = self.frontend(deg_w)

                with self.autocast():
                    if self.mode == "M1":
                        logits, _, _ = self.model(x_deg, waveforms=deg_w, current_epoch=epoch)
                    else:
                        logits_c, sig_c, _ = self.model(
                            x_clean,
                            waveforms=clean_w,
                            current_epoch=epoch,
                        )
                        logits_d, sig_d, _ = self.model(
                            x_deg,
                            waveforms=deg_w,
                            current_epoch=epoch,
                        )

                if self.mode == "M1":
                    loss = criterion(logits.float(), labels)
                else:
                    logits_c, logits_d = logits_c.float(), logits_d.float()
                    sig_c, sig_d = sig_c.float(), sig_d.float()

                    loss, parts = ft_rcl_loss(
                        logits_c,
                        logits_d,
                        labels,
                        sig_c,
                        sig_d,
                        types_list,
                        eta if self.mode == "M3" else 1.0,
                        self.type_alpha,
                        beta=self.beta,
                        gamma_pc=self.gamma_pc if self.mode in ("M2", "M3") else 0.0,
                        gamma_ftsc=self.gamma_ftsc if self.mode == "M3" else 0.0,
                        criterion=criterion,
                        gate=self.gate,
                        pc_loss=self.pc_loss,
                        uniform_type_weights=self.uniform_type_weights,
                        gate_scope=self.gate_scope,
                        detach_clean=self.detach_clean,
                    )
                    for name, value in parts.items():
                        part_sums[name] = part_sums.get(name, 0.0) + float(value) * labels.size(0)

                    logits = logits_c

            else:
                waveforms, labels, _meta = batch
                labels = labels.to(self.device, non_blocking=True)
                waveforms = waveforms.to(self.device, non_blocking=True)
                self.optimizer.zero_grad(set_to_none=True)

                with self.autocast():
                    logits = self._forward_clean(waveforms)

                loss = criterion(logits.float(), labels)

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite training loss ({loss.item()}) in mode {self.mode}, epoch {epoch}."
                )

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            running_loss += float(loss.item()) * labels.size(0)
            total += labels.size(0)

        self.loss_parts = {name: value / max(total, 1) for name, value in part_sums.items()}
        return running_loss / max(total, 1), correct / max(total, 1)

    @torch.no_grad()
    def evaluate_loader(self, loader, criterion=None, description="Evaluating"):
        self.model.eval()
        total_loss = 0.0
        total_items = 0
        all_labels = []
        all_scores = []
        all_meta = []

        for batch in tqdm(loader, desc=description, leave=False):
            if len(batch) == 3:
                waveforms, labels, meta = batch
            else:
                waveforms, labels, meta = batch[0], batch[1], batch[2]

            labels = labels.to(self.device, non_blocking=True)
            waveforms = waveforms.to(self.device, non_blocking=True)
            x = self.frontend(waveforms)

            with self.autocast():
                if self.mode == "M0":
                    logits = self.model(x)
                else:
                    logits, _, _ = self.model(x)

                if criterion is not None:
                    loss = criterion(logits, labels)
                    total_loss += float(loss.item()) * x.size(0)

            scores = torch.softmax(logits.float(), dim=1)[:, 1]
            all_labels.extend(labels.cpu().numpy().tolist())
            all_scores.extend(scores.cpu().numpy().tolist())

            if isinstance(meta, dict):
                all_meta.append(meta)
            elif isinstance(meta, list):
                all_meta.extend(meta)
            else:
                for item in meta:
                    all_meta.append(item if isinstance(item, dict) else {"file_id": str(item)})

            total_items += x.size(0)

        labels_np = np.asarray(all_labels)
        scores_np = np.asarray(all_scores)
        metrics, _ = calculate_metrics(labels_np, scores_np)
        metrics["loss"] = total_loss / max(total_items, 1)
        types = np.asarray([str(item.get("type", "unknown")) for item in all_meta])
        if len(types) == len(labels_np) and len(labels_np):
            metrics["type_avg_macro_f1"] = type_average_f1(labels_np, scores_np, types, 0.5)
            metrics["type_avg_auroc"] = type_average_auroc(labels_np, scores_np, types)
        return metrics, labels_np, scores_np, all_meta

    def _full_dev_clean_score(self, dev_metrics):
        check_selection_metric(self.clean_metric)
        value = dev_metrics.get(self.clean_metric)
        if value is None or np.isnan(value):
            raise ValueError(f"{self.clean_metric} is missing from the development metrics")
        return float(value)

    @torch.no_grad()
    def _score_waves(self, waves):
        self.model.eval()
        batch_size = int(self.config["training"]["batch_size"])
        scores = []
        for start in range(0, len(waves), batch_size):
            batch = torch.stack(waves[start:start + batch_size]).to(self.device)
            x = self.frontend(batch)
            with self.autocast():
                if self.mode == "M0":
                    logits = self.model(x)
                else:
                    logits, _, _ = self.model(x)
            scores.extend(torch.softmax(logits.float(), dim=1)[:, 1].detach().cpu().tolist())
        return scores

    def _epoch_selection_score(self, dev_metrics, degraded_cache):
        """Return the checkpoint score and the degraded score, if one was used."""
        if not self.use_degraded_dev:
            return self._full_dev_clean_score(dev_metrics), None

        labels = degraded_cache["labels"]
        types = degraded_cache["types"]
        clean = metric_value(labels, self._score_waves(degraded_cache["clean_waves"]), types, self.clean_metric)
        degraded = metric_value(
            labels,
            self._score_waves(degraded_cache["degraded_waves"]),
            types,
            self.clean_metric,
        )
        return selection_score(clean, degraded, use_degraded_dev=True), degraded

    def fit(self, train_loader, dev_loader, criterion, epochs, patience):
        epochs_without_improvement = 0
        best_path = self.experiment_dir / "best.pt"
        last_path = self.experiment_dir / "last.pt"
        degraded_cache = None
        if self.use_degraded_dev:
            degraded_cache = cache_degraded_dev(
                dev_loader.dataset,
                self.degraded_dev_samples,
                self.degraded_dev_seed,
            )
            logger.info(
                "Degraded development subset: %s clips, seed %s",
                len(degraded_cache["labels"]),
                self.degraded_dev_seed,
            )

        for epoch in range(1, epochs + 1):
            if self.mode == "M0":
                max_sev = None
            else:
                max_sev = int(max_severity_for_epoch(epoch, self.epoch_milestones, self.severity_milestones))
                if hasattr(train_loader.dataset, "set_max_severity"):
                    train_loader.dataset.set_max_severity(max_sev)

            train_loss, train_acc = self.train_one_epoch(train_loader, criterion, epoch)
            dev_metrics, _, _, _ = self.evaluate_loader(dev_loader, criterion, "Dev")
            epoch_score, degraded_score = self._epoch_selection_score(dev_metrics, degraded_cache)
            eligible = self.checkpoint_eligible(epoch)

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "dev_loss": dev_metrics["loss"],
                "dev_macro_f1": dev_metrics["macro_f1"],
                "dev_type_avg_macro_f1": dev_metrics.get("type_avg_macro_f1"),
                "dev_auroc": dev_metrics["auroc"],
                "dev_type_avg_auroc": dev_metrics.get("type_avg_auroc"),
                "dev_eer": dev_metrics["eer"],
                "dev_accuracy": dev_metrics["accuracy"],
                "selection_score": epoch_score,
                "dev_degraded_score": degraded_score,
                "max_severity": max_sev,
                "checkpoint_eligible": eligible,
                "lr": self.optimizer.param_groups[0]["lr"],
                "mode": self.mode,
                **{f"train_{name}": value for name, value in self.loss_parts.items()},
            }

            self.history.append(row)
            append_train_log(self.experiment_dir, row)
            save_training_history(self.experiment_dir, self.history)

            logger.info(
                "Epoch %s/%s train_loss=%.4f dev_macro_f1=%.4f dev_eer=%.4f max_severity=%s eligible=%s",
                epoch,
                epochs,
                train_loss,
                dev_metrics["macro_f1"],
                dev_metrics["eer"],
                max_sev,
                eligible,
            )

            self.scheduler.step(epoch_score)

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "config": self.config,
                "mode": self.mode,
                "mel_mean": self.frontend.mel_mean,
                "mel_std": self.frontend.mel_std,
                "best_score": epoch_score,
                "max_severity": max_sev,
                "checkpoint_eligible": eligible,
            }

            torch.save(checkpoint, last_path)

            if eligible and epoch_score > self.best_score:
                self.best_score = epoch_score
                self.best_epoch = epoch
                self.best_max_severity = max_sev
                epochs_without_improvement = 0
                torch.save(checkpoint, best_path)
                logger.info(
                    "  -> saved new best checkpoint (score=%.4f, max_severity=%s)",
                    epoch_score,
                    max_sev,
                )
            else:
                epochs_without_improvement += 1

            if should_early_stop(
                epoch,
                epochs_without_improvement,
                patience,
                self.min_epoch_for_early_stop,
            ):
                logger.info("Early stopping at epoch %s", epoch)
                break

        summary = {
            "mode": self.mode,
            "best_epoch": self.best_epoch or None,
            "best_selection_score": None if self.best_epoch == 0 else self.best_score,
            "selected_max_severity": self.best_max_severity,
            "eligible_from_final_stage": self.eligible_from_final_stage,
            "use_degraded_dev": self.use_degraded_dev,
            "clean_metric": self.clean_metric,
        }
        write_run_summary(self.experiment_dir, summary)
        logger.info(
            "Selected checkpoint epoch=%s max_severity=%s score=%s",
            summary["best_epoch"],
            summary["selected_max_severity"],
            summary["best_selection_score"],
        )

        history_df = pd.DataFrame(self.history)
        save_training_curves(history_df, self.figure_dir, self.experiment_dir.name)

        return best_path, last_path
