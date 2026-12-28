"""通用工具函数与数据结构。"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf


@dataclass
class PlaceHolder:
    """用于承载多种特征（X/E/y）的轻量容器，支持统一掩码与设备迁移。"""

    X: torch.Tensor
    E: torch.Tensor
    y: torch.Tensor

    def type_as(self, x: torch.Tensor) -> "PlaceHolder":
        return PlaceHolder(
            X=self.X.type_as(x), E=self.E.type_as(x), y=self.y.type_as(x)
        )

    def mask(self, node_mask: torch.Tensor, collapse: bool = False) -> "PlaceHolder":
        x_mask = node_mask.unsqueeze(-1)
        e_mask1 = x_mask.unsqueeze(2)
        e_mask2 = x_mask.unsqueeze(1)
        if collapse:
            return PlaceHolder(
                X=torch.argmax(self.X, dim=-1),
                E=torch.argmax(self.E, dim=-1),
                y=self.y,
            )
        return PlaceHolder(
            X=self.X * x_mask,
            E=self.E * e_mask1 * e_mask2,
            y=self.y,
        )


def load_config(
    config_dir: str = "configs",
    config_name: str = "config.yaml",
    overrides: Optional[list[str]] = None,
) -> DictConfig:
    """加载并合并基于 `defaults` 列表拆分的多级 YAML 配置。

    `config.yaml` 中的 `defaults` 形如：``[{dataset: fegdif}, general_default, ...]``，
    每个条目可指定分组 ``<group>: <name>`` 或裸名称（表示 ``<group>/<name>`` 或根级文件）。
    """
    cfg_path = os.path.join(config_dir, config_name)
    cfg = OmegaConf.load(cfg_path)
    merged = OmegaConf.create()

    def _resolve_default_path(*parts: str) -> str:
        search_dir = os.path.abspath(config_dir)
        while True:
            candidate = os.path.join(search_dir, *parts)
            if os.path.exists(candidate):
                return candidate
            if len(parts) == 2:
                group, filename = parts
                for fallback in (
                    os.path.join(search_dir, "defaults", filename),
                    os.path.join(search_dir, "defaults", f"{group}.yaml"),
                ):
                    if os.path.exists(fallback):
                        return fallback
            parent = os.path.dirname(search_dir)
            if parent == search_dir:
                return os.path.join(config_dir, *parts)
            search_dir = parent

    for entry in cfg.get("defaults", []):
        if isinstance(entry, DictConfig):
            group, name = next(iter(entry.items()))
            sub_path = _resolve_default_path(group, f"{name}.yaml")
            sub = OmegaConf.load(sub_path)
            merged = OmegaConf.merge(merged, {group: sub})
        elif isinstance(entry, str):
            if "/" in entry:
                group, name = entry.split("/", 1)
                sub_path = _resolve_default_path(group, f"{name}.yaml")
                sub = OmegaConf.load(sub_path)
                merged = OmegaConf.merge(merged, {group: sub})
            else:
                sub_path = _resolve_default_path(f"{entry}.yaml")
                if os.path.exists(sub_path):
                    sub = OmegaConf.load(sub_path)
                    merged = OmegaConf.merge(merged, sub)
                else:
                    raise FileNotFoundError(f"配置条目 {entry} 未找到对应文件 {sub_path}")
        else:
            raise TypeError(f"不支持的 defaults 条目类型: {type(entry)}")

    # 合并根配置中的非 defaults 键（深度合并，保留子配置默认值）
    for key, value in cfg.items():
        if key != "defaults":
            merged = OmegaConf.merge(merged, {key: value})

    if overrides:
        merged = OmegaConf.merge(merged, OmegaConf.from_dotlist(overrides))
    return merged


def get_sampling_defaults(cfg: DictConfig | None = None) -> tuple[int, int]:
    """Return the shared default candidate and final-step budgets."""
    if cfg is None:
        cfg = load_config()
    sampling = cfg.get("sampling", {})
    return (
        int(sampling.get("samples_per_input", 100)),
        int(sampling.get("final_step_attempts", 32)),
    )


def set_seed(seed: int) -> None:
    """设置 Python/numpy/torch 的随机种子以保证可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state(device: torch.device | str | None = None) -> dict[str, Any]:
    """Capture this rank's host and active-device RNG streams for a checkpoint."""
    resolved = torch.device(device) if device is not None else None
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": None,
    }
    if torch.cuda.is_available() and (resolved is None or resolved.type == "cuda"):
        state["torch_cuda"] = torch.cuda.get_rng_state(resolved)
    return state


def restore_rng_state(state: dict[str, Any], device: torch.device | str | None = None) -> None:
    """Restore a state emitted by :func:`capture_rng_state` on the current rank."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    cuda_state = state.get("torch_cuda")
    resolved = torch.device(device) if device is not None else None
    if cuda_state is not None and torch.cuda.is_available():
        if resolved is not None and resolved.type != "cuda":
            raise ValueError("检查点含 CUDA RNG 状态，但当前 rank 使用的不是 CUDA")
        torch.cuda.set_rng_state(cuda_state.cpu(), resolved)


def get_device(device: str) -> torch.device:
    """解析配置中的设备名，自动回退到可用的 CUDA/CPU。"""
    requested = torch.device(device)
    if requested.type == "cuda" and not torch.cuda.is_available():
        print("[警告] CUDA 不可用，回退到 CPU")
        return torch.device("cpu")
    if requested.type == "cuda" and requested.index is not None:
        if requested.index >= torch.cuda.device_count():
            raise ValueError(
                f"请求的设备 {requested} 超出可见 CUDA 设备数 {torch.cuda.device_count()}"
            )
    return requested


def save_checkpoint(
    model: torch.nn.Module,
    path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
) -> None:
    """保存模型（及可选优化器）检查点。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    state: dict[str, Any] = {"model": model.state_dict()}
    ablation_mode = getattr(model, "ablation", None)
    if ablation_mode is not None:
        state["ablation_mode"] = str(ablation_mode)
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if epoch is not None:
        state["epoch"] = epoch
    torch.save(state, path)


def load_checkpoint(
    model: torch.nn.Module,
    path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Optional[int]:
    """加载检查点到模型，返回记录的 epoch（若存在）。"""
    state = torch.load(path, map_location="cpu")
    saved_ablation = state.get("ablation_mode")
    model_ablation = getattr(model, "ablation", None)
    if saved_ablation is not None and model_ablation is not None:
        if str(saved_ablation) != str(model_ablation):
            raise ValueError(
                f"检查点消融模式为 {saved_ablation!r}，当前模型模式为 {model_ablation!r}"
            )
    model.load_state_dict(state["model"])
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    return state.get("epoch", None)


def experiment_signature(cfg):
    """Save the model-input and structured-correction settings for attribution."""
    signature = {"input_fields":["peaks.mz","peaks.intensity","formula"],
        "backbone":str(cfg.model.get("backbone","hybrid")),
        "weights":str(cfg.model.get("candidate_weights","composite")),
        "guidance":str(cfg.model.get("guidance","structured")),
        "correction_iterations":int(cfg.model.get("correction_iterations",3)),
        "mapping_topk":int(cfg.model.get("mapping_topk",4)),
        "fragment_local_nodes":int(cfg.model.get("fragment_local_nodes",32)),
        "relation_neighbors":int(cfg.model.get("relation_neighbors",8)),
        "retain_unannotated":bool(cfg.dataset.get("retain_unannotated",True)),
        "kekulize_aromatic_bonds":bool(cfg.dataset.get("kekulize_aromatic_bonds",False)),
        "hidden_dim":int(cfg.model.hidden_dim), "layers":int(cfg.model.num_layers),
        "data_sources":[
            str(cfg.dataset.get(data_key) or cfg.dataset.get(annotation_key))
            for data_key, annotation_key in (
                ("train_data", "train_annotations"),
                ("val_data", "val_annotations"),
                ("test_data", "test_annotations"),
            )
        ] }
    membership_loss_weight = float(cfg.model.get("fragment_membership_loss_weight", 1.0))
    if membership_loss_weight != 1.0:
        signature["fragment_membership_loss_weight"] = membership_loss_weight
    control = str(cfg.model.get("fragment_evidence_control", "normal"))
    if control != "normal":
        signature["fragment_evidence_control"] = control
    selective = str(cfg.model.get("selective_fragment_guidance", "none"))
    if selective != "none":
        signature["selective_fragment_guidance"] = selective
    if bool(cfg.model.get("signed_fragment_evidence_enabled", False)):
        signature["signed_fragment_evidence"] = "positive_and_no_bond_v1"
    if bool(cfg.model.get("fragment_mapping_unmatched_supervision_enabled", False)):
        signature["fragment_mapping_unmatched_supervision"] = "balanced_parent_dustbin_ce_v1"
    if bool(cfg.model.get("fragment_mapping_matched_assignment_supervision_enabled", False)):
        signature["fragment_mapping_matched_assignment_supervision"] = "matched_parent_only_ce_v1"
    if bool(cfg.model.get(
            "correction_trust_gate_peak_count_feature_enabled", False)):
        signature["correction_trust_gate_peak_count_feature"] = "normalized_log_count_v1"
    if bool(cfg.model.get(
            "explicit_positive_fragment_guidance_enabled", False)):
        signature["explicit_positive_fragment_guidance"] = {
            "weight": float(cfg.model.get(
                "explicit_positive_fragment_guidance_weight", 1.0
            )),
            "min_t": float(cfg.model.get(
                "explicit_positive_fragment_guidance_min_t", 0.1
            )),
            "max_t": float(cfg.model.get(
                "explicit_positive_fragment_guidance_max_t", 0.7
            )),
            "min_presence": float(cfg.model.get(
                "explicit_positive_fragment_guidance_min_presence", 0.5
            )),
            "min_peak_support": float(cfg.model.get(
                "explicit_positive_fragment_guidance_min_peak_support", 0.5
            )),
        }
    if bool(cfg.model.get("correction_time_gate_enabled", False)):
        signature["correction_time_gate"] = {
            "type": "gaussian",
            "center": float(cfg.model.get("correction_time_gate_center", 0.2)),
            "width": float(cfg.model.get("correction_time_gate_width", 0.05)),
        }
    projection_losses = {
        key: float(cfg.model.get(key, 0.0))
        for key in (
            "fragment_peak_presence_loss_weight",
            "projected_edge_presence_loss_weight",
            "projected_edge_type_loss_weight",
        )
        if float(cfg.model.get(key, 0.0)) != 0.0
    }
    if projection_losses:
        if float(cfg.model.get("projected_edge_presence_loss_weight", 0.0)) != 0.0:
            projection_losses["projected_edge_presence_loss_scope"] = str(
                cfg.model.get("projected_edge_presence_loss_scope", "all_pairs")
            )
        if float(cfg.model.get("fragment_peak_presence_loss_weight", 0.0)) != 0.0:
            projection_losses["fragment_peak_presence_positive_weight"] = float(
                cfg.model.get("fragment_peak_presence_positive_weight", 0.5)
            )
        signature["projected_edge_losses"] = projection_losses
    return signature


def training_run_name(cfg, timestamp):
    """统一实验目录：时间戳、模型设置、实际损失权重和种子；完整配置随权重保存。"""
    def number(value):
        return format(float(value),'.6g').replace('-','m').replace('.','p').replace('+','')
    weights = '_'.join(f"{label}{number(cfg.model.get(key,default))}" for label,key,default in (
        ('formula','fragment_formula_loss_weight',.25),
        ('localbond','fragment_local_bond_loss_weight',.5),
        ('boundary','fragment_boundary_loss_weight',.5),
        ('relation','fragment_relation_loss_weight',.2),
        ('confidence','confidence_loss_weight',.2),
        ('correction','lambda0',1.0),
        ('valence','fragment_valence_weight',.1)))
    model = f"fegdif_{cfg.model.get('ablation','global_only')}_{cfg.model.get('backbone','hybrid')}_localgraph"
    return f"{timestamp}_{model}_{weights}_seed{int(cfg.general.seed)}"
