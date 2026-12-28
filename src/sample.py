"""只用谱图峰列表和分子式，在反向扩散中修正边分布并生成母体图。

真实候选和原子映射不输入采样或排序；参考 SMILES 只用于生成后的评价。
不足的有效唯一候选按失败排名补齐。
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from tqdm.auto import tqdm

from src.analysis.rdkit_functions import (
    DEFAULT_ATOM_TYPES,
    formula_to_X,
    graph_to_mol_with_diagnostics,
    mol_to_graph,
    smiles_to_mol,
    matches_formula,
    molecule_formula,
)
from rdkit import Chem, rdBase
from src.diffusion.diffusion_utils import (
    reverse_posterior_given_clean,
    sample_edges_from_distribution,
    sample_from_marginal,
)
from src.diffusion.noise_schedule import build_edge_transition
from src.metrics.molecular_metrics import (
    compute_group_exact_match_metrics,
    compute_validity_and_uniqueness,
    smiles_inchikey,
)
from src.datasets.condition_vocab import collate_formula_features
from src.datasets.fegdif_dataset import (
    FEGDiffAnnotationDataset,
    _iter_json_object,
)
from src.datasets.spectra_dataset import select_peaks
from src.models.diffusion_model import ABLATION_MODES, CASCADE_MODES, FEGDiffModel
from src.audit.oracle_fragment import build_oracle_fragment
from src.utils import (
    training_run_name, experiment_signature, get_device, get_sampling_defaults,
    load_checkpoint, load_config, set_seed,
)


def _lock_output(output_path: Path):
    """Prevent two Linux sampling processes from appending to one progress file."""
    if os.name != "posix":
        return None
    import fcntl
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stream = Path(str(output_path) + ".lock").open("a+b")
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        raise RuntimeError(f"该推理输出已有运行中的进程: {output_path}") from None
    return stream


def load_inference_samples(
    path: str,
    max_peaks: int = 64,
    max_samples: int | None = None,
    atom_types: list[str] | None = None,
) -> list[dict]:
    """加载推理样本：每个样本含 raw m/z/intensity 的 "S" 与分子式。"""
    def flatten_records(records):
        if isinstance(records, dict):
            if "S" in records or "peaks" in records:
                molecules = [(None, records)]
            elif "spectra" in records:
                molecules = [(None, records)]
            else:
                molecules = list(records.items())
        else:
            molecules = [(None, record) for record in records]

        flattened = []
        for molecule_key, molecule in molecules:
            if not isinstance(molecule, dict):
                continue
            spectra = molecule.get("spectra")
            if isinstance(spectra, list):
                for spectrum in spectra:
                    if not isinstance(spectrum, dict):
                        continue
                    record = {
                        key: value for key, value in spectrum.items()
                        if key != "annotation"
                    }
                    record["formula"] = record.get("formula") or molecule.get("formula")
                    record["smiles"] = record.get("smiles") or molecule.get("smiles")
                    record["inchikey"] = (
                        record.get("inchikey") or molecule.get("inchikey") or molecule_key
                    )
                    flattened.append(record)
            else:
                flattened.append(molecule)
        return flattened

    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples 必须大于 0")

    def source_records():
        if path.endswith((".jsonl", ".jsonl.gz")):
            opener = gzip.open if path.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)
            return
        if not path.endswith((".json", ".json.gz")):
            raise ValueError("推理样本需为 .json、.json.gz、.jsonl 或 .jsonl.gz")
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as stream:
            first = stream.read(1024).lstrip()[:1]
        if first == "{":
            grouped = _iter_json_object(Path(path))
            try:
                first_key, first_value = next(grouped)
            except StopIteration:
                return
            if isinstance(first_value, dict):
                yield {first_key: first_value}
                for key, value in grouped:
                    yield {key: value}
                return
            grouped.close()
        with opener(path, "rt", encoding="utf-8") as stream:
            records = json.load(stream)
        if isinstance(records, list):
            yield from records
        else:
            yield records

    supported_atom_types = atom_types or DEFAULT_ATOM_TYPES
    prepared = []
    for record in source_records():
        for sample in flatten_records(record):
            if formula_to_X(sample.get("formula"), supported_atom_types) is None:
                continue
            peaks = []
            for peak in sample.get("S", sample.get("peaks", [])) or []:
                try:
                    mz, intensity = (float(peak["mz"]),float(peak["intensity"])) if isinstance(peak,dict) else (float(peak[0]),float(peak[1]))
                    if np.isfinite(mz) and np.isfinite(intensity) and mz > 0 and intensity > 0:
                        peaks.append((mz,intensity))
                except (KeyError,IndexError,TypeError,ValueError,OverflowError):
                    continue
            if not peaks:
                continue
            peak_values, peak_mask, _ = select_peaks(peaks, max_peaks)
            prepared.append({**sample,"S":peak_values[peak_mask].tolist()})
            if max_samples is not None and len(prepared) >= max_samples:
                return prepared
    return prepared


def load_reference_smiles(path: str) -> dict[str, str]:
    """Load the precomputed split answer table used only by post-generation metrics."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    structures = payload.get("structures", payload) if isinstance(payload, dict) else None
    if not isinstance(structures, dict):
        raise ValueError("参考答案文件必须是以 InChIKey 索引的 JSON 对象")
    references = {}
    for inchikey, structure in structures.items():
        if isinstance(structure, str):
            smiles = structure
        elif isinstance(structure, dict):
            smiles = structure.get("smiles")
        else:
            continue
        if isinstance(smiles, str) and smiles:
            references[str(inchikey).strip().upper()] = smiles
    return references


def load_oracle_annotation_samples(
    annotation_path: str,
    cfg,
    count: int,
) -> list[dict]:
    """Read aligned validation annotations for the explicit oracle diagnostic."""
    path = Path(annotation_path)
    reference_path = path.with_name("validation_references.json.gz")
    dataset = FEGDiffAnnotationDataset(
        str(path), list(cfg.dataset.atom_types),
        num_bond_types=int(cfg.dataset.num_bond_types),
        max_peaks=int(cfg.dataset.max_peaks),
        max_candidates_per_peak=int(cfg.dataset.get("max_candidates_per_peak", 16)),
        max_mappings_per_candidate=int(cfg.dataset.get("max_mappings_per_candidate", 16)),
        shuffle=False, retain_unannotated=True,
        kekulize_aromatic_bonds=bool(cfg.dataset.get("kekulize_aromatic_bonds", False)),
        reference_path=reference_path if reference_path.is_file() else None,
    )
    rows = list(islice(dataset.iter_all(), count))
    if len(rows) != count:
        raise ValueError(
            f"oracle annotations contain {len(rows)} usable spectra; expected {count}"
        )
    return rows


def validate_oracle_alignment(inference_sample: dict, annotation_sample: dict) -> None:
    """Require exact spectrum identity and aligned selected peak lists."""
    input_id = inference_sample.get("id")
    annotation_id = annotation_sample.get("source_spectrum_id")
    if input_id is None or annotation_id is None or str(input_id) != str(annotation_id):
        raise ValueError(
            f"raw/annotation spectrum ID mismatch: {input_id!r} != {annotation_id!r}"
        )
    if str(inference_sample.get("formula")) != str(annotation_sample.get("formula")):
        raise ValueError(f"formula mismatch for oracle spectrum {input_id}")
    if (str(inference_sample.get("inchikey", "")).upper()
            != str(annotation_sample.get("inchikey", "")).upper()):
        raise ValueError(f"InChIKey mismatch for oracle spectrum {input_id}")
    input_peaks = np.asarray(inference_sample["S"], dtype=np.float64)
    annotation_peaks = np.asarray(annotation_sample["S"], dtype=np.float64)
    if (input_peaks.shape != annotation_peaks.shape
            or not np.allclose(input_peaks, annotation_peaks, rtol=1e-5, atol=1e-5)):
        raise ValueError(f"selected raw peaks do not align with annotations for {input_id}")


def _file_signature(path: str | None) -> dict | None:
    if path is None:
        return None
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name != "nt":
            try:
                directory_fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                pass
    finally:
        temporary.unlink(missing_ok=True)


def _open_resumable_progress(
    output_path: Path, progress_path: Path, state_path: Path,
    signature: dict, resume: bool,
) -> list[dict]:
    if not resume:
        existing = [path for path in (output_path, progress_path, state_path) if path.exists()]
        if existing:
            raise FileExistsError(
                f"推理输出已存在: {existing[0]}；续跑请传入 --resume，或使用新的 --output"
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(state_path, {"signature": signature})
        with progress_path.open("xb") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        if os.name != "nt":
            try:
                directory_fd = os.open(progress_path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                pass
        return []

    if output_path.exists():
        raise FileExistsError(f"结果文件已完成: {output_path}")
    if not state_path.is_file():
        raise FileNotFoundError(
            f"找不到可续跑的推理状态: 需要 {state_path}"
        )
    with state_path.open("r", encoding="utf-8") as stream:
        saved_state = json.load(stream)
    if saved_state.get("signature") != signature:
        raise ValueError(
            "推理续跑参数、输入文件或检查点与上次运行不一致；请使用新的 --output"
        )

    if not progress_path.exists():
        with progress_path.open("xb") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        if os.name != "nt":
            try:
                directory_fd = os.open(progress_path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                pass

    records = []
    valid_end = 0
    file_size = progress_path.stat().st_size
    with progress_path.open("rb") as stream:
        while True:
            line_start = stream.tell()
            raw_line = stream.readline()
            if not raw_line:
                valid_end = stream.tell()
                break
            is_last = stream.tell() == file_size
            try:
                if not raw_line.endswith(b"\n"):
                    raise json.JSONDecodeError("incomplete progress row", "", 0)
                record = json.loads(raw_line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if is_last:
                    valid_end = line_start
                    break
                raise ValueError(
                    f"推理进度文件中间行损坏，无法安全续跑: {progress_path}:{len(records) + 1}"
                )
            if record.get("input_index") != len(records):
                raise ValueError(
                    f"推理进度索引不连续，无法安全续跑: {progress_path}:{len(records) + 1}"
                )
            records.append(record)
            valid_end = stream.tell()

    if valid_end != file_size:
        with progress_path.open("r+b") as stream:
            stream.truncate(valid_end)
            stream.flush()
            os.fsync(stream.fileno())
    return records


def collate_inference(
    samples: list[dict], atom_types: list[str], device: torch.device
) -> tuple[dict, list[str], list[str]]:
    """将推理样本填充为批次，返回批次、参考结构和分子式。"""
    X_list = []
    for s in samples:
        X = formula_to_X(s["formula"], atom_types)
        if X is None:
            raise ValueError(f"无法解析分子式: {s['formula']}")
        X_list.append(X)

    bs = len(samples)
    max_n = max(X.shape[0] for X in X_list)
    max_K = max(1, max(len(s["S"]) for s in samples))
    dx = len(atom_types)

    X = torch.zeros(bs, max_n, dx)
    S = torch.zeros(bs, max_K, 2)
    node_mask = torch.zeros(bs, max_n, dtype=torch.bool)
    peak_mask = torch.zeros(bs, max_K, dtype=torch.bool)
    n_per_sample = []

    for b, s in enumerate(samples):
        n = X_list[b].shape[0]
        K = len(s["S"])
        X[b, :n] = X_list[b]
        if K:
            S[b, :K] = torch.as_tensor(s["S"], dtype=torch.float32)
        node_mask[b, :n] = True
        peak_mask[b, :K] = True
        n_per_sample.append(n)

    batch = {
        "X": X.to(device),
        "S": S.to(device),
        "node_mask": node_mask.to(device),
        "peak_mask": peak_mask.to(device),
        "conditions": collate_formula_features([str(s["formula"]) for s in samples], device),
        "n_per_sample": n_per_sample,
    }
    ref_smiles = [s.get("smiles") for s in samples]
    formulas = [str(s["formula"]) for s in samples]
    return batch, ref_smiles, formulas


def repeat_inference_batch(
    batch: dict,
    ref_smiles: list[str | None],
    formulas: list[str],
    samples_per_input: int,
) -> tuple[dict, list[str | None], list[str], list[int]]:
    """Repeat each input contiguously so multiple independent graphs can be sampled."""
    if samples_per_input < 1:
        raise ValueError("samples_per_input 必须至少为 1")
    input_indices = torch.arange(len(formulas)).repeat_interleave(samples_per_input)
    expanded = dict(batch)
    for key in ("X", "S", "node_mask", "peak_mask"):
        expanded[key] = batch[key].index_select(0, input_indices.to(batch[key].device))
    expanded["conditions"] = {k: v.index_select(0, input_indices.to(v.device)) for k,v in batch["conditions"].items()}
    expanded["n_per_sample"] = [batch["n_per_sample"][i] for i in input_indices.tolist()]
    repeated_refs = [ref_smiles[i] for i in input_indices.tolist()]
    repeated_formulas = [formulas[i] for i in input_indices.tolist()]
    return expanded, repeated_refs, repeated_formulas, input_indices.tolist()


def repeat_encoded_condition(encoded: dict, repeats: int) -> dict:
    """Broadcast one deterministic condition encoding across candidate draws.

    In inference every candidate for a spectrum has the same spectrum and
    molecular formula. Encoding that condition once avoids scaling the
    fragment encoder's large local-bond activations with the candidate count.
    Expanded tensors are read-only views; downstream model operations create
    their own outputs as needed.
    """
    if repeats < 1:
        raise ValueError("repeats 必须至少为 1")

    def expand(value):
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            if value.ndim == 0 or value.shape[0] != 1:
                raise ValueError("condition 编码张量必须有单样本 batch 维")
            return value.expand(repeats, *value.shape[1:])
        if isinstance(value, dict):
            return {key: expand(item) for key, item in value.items()}
        raise TypeError(f"不支持的 condition 编码类型: {type(value).__name__}")

    return expand(encoded)


def sample_molecules(
    model: FEGDiffModel,
    schedule,
    transition,
    X: torch.Tensor,
    S: torch.Tensor,
    peak_mask: torch.Tensor,
    node_mask: torch.Tensor,
    cfg,
    conditions=None,
    encoded: dict[str, torch.Tensor] | None = None,
    show_progress: bool = False,
    progress_desc: str = "Reverse diffusion",
    trace_callback: Callable[[int, torch.Tensor, dict, torch.Tensor], None] | None = None,
    bond_presence_logit_bias: float = 0.0,
    common_random_generator: torch.Generator | None = None,
    fragment_override: dict[str, torch.Tensor] | None = None,
    mid_temp: float = 1.0,
    mid_temp_min_t: float = 0.3,
    mid_temp_max_t: float = 0.8,
    final_low_temp_steps: int = 0,
    final_low_temp_min: float = 1.0,
    cfg_scale: float = 1.0,
    cfg_min_t: float = 0.30,
    sampling_steps: int = 0,
    dense_low_t: int = 0,
) -> torch.Tensor:
    """反向采样；固定谱图/碎片表征在整条链中只编码一次。"""
    bs, n, _ = X.shape
    T = int(cfg.model.timesteps)
    if encoded is None:
        encoded = model.encode_condition(X, S, peak_mask, node_mask, conditions)
    if common_random_generator is None:
        E = sample_from_marginal(model.marginals, n, bs, node_mask, X.device)
    else:
        E = _sample_edges_with_uniforms(
            model.marginals.view(1, 1, 1, -1).expand(bs, n, n, -1),
            node_mask,
            torch.rand((bs, n, n), device=common_random_generator.device,
                       generator=common_random_generator).to(X.device),
        )

    if sampling_steps > 0 and sampling_steps < T:
        # Exact closed-form strided discrete diffusion schedule:
        # keep dense 1-step resolution in low-noise tail (t <= dense_low) for chemical
        # validity & Stage 3 refinement, and evenly stride the high-noise head.
        if dense_low_t > 0:
            dense_low = min(int(dense_low_t), sampling_steps - 1, T - 1)
        else:
            dense_low = min(50, max(10, sampling_steps // 2))
        n_high = max(1, sampling_steps - dense_low)
        high_grid = np.linspace(T, dense_low + 1, num=n_high, dtype=np.int64).tolist()
        step_seq = sorted(set(high_grid), reverse=True) + list(range(dense_low, 0, -1))
    else:
        step_seq = list(range(T, 0, -1))

    next_seq = step_seq[1:] + [0]
    t_steps = torch.tensor(step_seq, device=X.device, dtype=torch.long)
    s_steps = torch.tensor(next_seq, device=X.device, dtype=torch.long)
    all_t_norm = t_steps.float() / T
    all_alpha_bar_t = schedule.get_alpha_bar_int(t_steps)
    all_alpha_bar_s = schedule.get_alpha_bar_int(s_steps)
    # Exact multi-step transition Q_{s->t} = get_Qt_bar(alpha_bar_t / alpha_bar_s)
    # (reduces bit-identically to get_Qt(beta_t) when s = t - 1).
    alpha_ratio = (all_alpha_bar_t / all_alpha_bar_s.clamp_min(1e-8)).clamp(0.0, 1.0)
    precomp_Qt = transition.get_Qt_bar(alpha_ratio)  # (N_steps, de, de)
    precomp_Qsb = transition.get_Qt_bar(all_alpha_bar_s)
    precomp_Qtb = transition.get_Qt_bar(all_alpha_bar_t)

    timesteps = tqdm(
        step_seq, desc=progress_desc, unit="step", position=1,
        leave=False, dynamic_ncols=True, disable=not show_progress,
    )
    for step_pos, t_int in enumerate(timesteps):
        t = all_t_norm[step_pos].expand(bs)
        t_norm = t_int / T
        out = model.denoise(
            X, E, node_mask, t, encoded, fragment_override=fragment_override
        )
        p_clean = out["guided_probs"]
        if cfg_scale != 1.0 and t_norm >= cfg_min_t and fragment_override is None:
            out_uncond = model.denoise(
                X, E, node_mask, t, encoded, fragment_override=None, unconditional=True
            )
            cond_lp = p_clean.float().clamp_min(1e-12).log()
            uncond_lp = out_uncond["base_probs"].float().clamp_min(1e-12).log()
            cfg_logits = uncond_lp + float(cfg_scale) * (cond_lp - uncond_lp)
            p_clean = torch.softmax(cfg_logits, dim=-1).to(p_clean.dtype)

        Qt = precomp_Qt[step_pos].unsqueeze(0).expand(bs, -1, -1)
        Qsb = precomp_Qsb[step_pos].unsqueeze(0).expand(bs, -1, -1)
        Qtb = precomp_Qtb[step_pos].unsqueeze(0).expand(bs, -1, -1)

        p_prev = reverse_posterior_given_clean(p_clean, E, Qt, Qsb, Qtb)
        if mid_temp != 1.0 and mid_temp_min_t <= t_norm <= mid_temp_max_t:
            p_prev = _apply_sampling_temperature(p_prev, mid_temp)
        if final_low_temp_steps > 0 and final_low_temp_min < 1.0 and t_int <= final_low_temp_steps:
            frac = float(final_low_temp_steps + 1 - t_int) / float(final_low_temp_steps)
            low_temp = 1.0 - frac * (1.0 - float(final_low_temp_min))
            p_prev = _apply_sampling_temperature(p_prev, low_temp)
        if t_int == 1 and bond_presence_logit_bias != 0.0:
            p_prev = _apply_bond_presence_logit_bias(
                p_prev, bond_presence_logit_bias
            )
        if common_random_generator is None:
            next_E = sample_edges_from_distribution(p_prev, node_mask)
        else:
            next_E = _sample_edges_with_uniforms(
                p_prev,
                node_mask,
                torch.rand((bs, n, n), device=common_random_generator.device,
                           generator=common_random_generator).to(X.device),
            )
        if trace_callback is not None:
            trace_callback(t_int, E, out, next_E)
        E = next_E

    return E


def _sample_edges_with_uniforms(
    probabilities: torch.Tensor,
    node_mask: torch.Tensor,
    uniforms: torch.Tensor,
) -> torch.Tensor:
    """Inverse-CDF edge sampling with caller-provided common random numbers."""
    bs, n, _, de = probabilities.shape
    expected = (bs, n, n)
    if tuple(uniforms.shape) != expected:
        raise ValueError(f"uniform shape must be {expected}, got {tuple(uniforms.shape)}")
    if uniforms.device != probabilities.device:
        uniforms = uniforms.to(probabilities.device)
    probs = probabilities.float().clamp_min(0)
    probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-12)
    sampled = (uniforms.unsqueeze(-1) > probs.cumsum(-1)).sum(-1).clamp_max(de - 1)
    pair_mask = node_mask.unsqueeze(1) & node_mask.unsqueeze(2)
    diagonal = torch.eye(n, device=probabilities.device, dtype=torch.bool).unsqueeze(0)
    sampled = torch.where(pair_mask & ~diagonal, sampled, torch.zeros_like(sampled))
    sampled = torch.triu(sampled, diagonal=1)
    sampled = sampled + sampled.transpose(1, 2)
    return torch.nn.functional.one_hot(sampled, num_classes=de).to(probabilities.dtype)


def _apply_sampling_temperature(probabilities: torch.Tensor, temperature: float) -> torch.Tensor:
    """Apply mild temperature scaling to reverse transition probabilities (T > 1 widens exploration)."""
    if temperature == 1.0:
        return probabilities
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"mid_temp 必须是有限正数，收到 {temperature}")
    scaled = probabilities.float().clamp_min(1e-12).pow(1.0 / float(temperature))
    scaled = scaled / scaled.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return scaled.to(probabilities.dtype)


def _apply_bond_presence_logit_bias(probabilities: torch.Tensor, bias: float) -> torch.Tensor:
    """Shift final-step odds toward any bond class without changing bond-type odds."""
    if bias == 0.0:
        return probabilities
    log_probabilities = torch.log(probabilities.float().clamp_min(1e-12))
    log_probabilities[..., 1:] += float(bias)
    return torch.softmax(log_probabilities, dim=-1).to(probabilities.dtype)


def _target_hydrogen_count(formula: str) -> int:
    match = re.search(r"(?:^|[^A-Za-z])H(\d*)", formula)
    if match:
        return int(match.group(1) or 1)
    match = re.search(r"^H(\d*)", formula)
    return int(match.group(1) or 1) if match else 0


def _repair_single_bond_for_formula(
    X: torch.Tensor,
    edges: torch.Tensor,
    final_probabilities: torch.Tensor,
    atom_types: list[str],
    target_formula: str,
    require_connected: bool,
    max_pairs: int = 24,
) -> tuple[Chem.Mol | None, dict | None, torch.Tensor | None, int]:
    """Try one probable bond-class edit to correct an H-only formula mismatch.

    Search the most uncertain atom pairs, and only consider bond-order changes
    in the direction required by the hydrogen-count error. A repair is accepted
    only when RDKit sanitization, the complete formula, and requested
    connectivity all pass.
    """
    with rdBase.BlockLogs():
        original_mol, original_diagnostic = graph_to_mol_with_diagnostics(
            X, edges, atom_types, target_formula=target_formula
        )
    if original_mol is None or matches_formula(original_mol, target_formula):
        return original_mol, original_diagnostic, edges, 0
    if require_connected and len(Chem.GetMolFrags(original_mol)) != 1:
        return original_mol, original_diagnostic, edges, 0

    target_h = _target_hydrogen_count(target_formula)
    current_h = _target_hydrogen_count(molecule_formula(original_mol))
    hydrogen_delta = target_h - current_h
    if hydrogen_delta == 0:
        return original_mol, original_diagnostic, edges, 0

    edge_classes = edges.argmax(dim=-1) if edges.dim() == 3 else edges.long()
    probabilities = final_probabilities.float()
    n = int(X.shape[0])
    bond_orders = (0.0, 1.0, 2.0, 3.0, 1.5)
    edits = []
    for i in range(n):
        for j in range(i + 1, n):
            current_type = int(edge_classes[i, j])
            current_order = bond_orders[current_type]
            row = probabilities[i, j]
            top = torch.topk(row, k=min(2, row.numel())).values
            margin = float(top[0] - top[-1]) if top.numel() > 1 else 1.0
            for new_type in range(min(len(bond_orders), row.numel())):
                if new_type == current_type:
                    continue
                order_delta = bond_orders[new_type] - current_order
                if (hydrogen_delta < 0 and order_delta <= 0) or (
                    hydrogen_delta > 0 and order_delta >= 0
                ):
                    continue
                old_prob = float(row[current_type].clamp_min(1e-12))
                new_prob = float(row[new_type].clamp_min(1e-12))
                edits.append((-(new_prob / old_prob), margin, i, j, new_type))
    edits.sort()
    tested = 0
    best = None
    for _, _, i, j, new_type in edits[:max_pairs * 2]:
        repaired_edges = edges.clone()
        if repaired_edges.dim() == 2:
            repaired_edges[i, j] = new_type
            repaired_edges[j, i] = new_type
        else:
            repaired_edges[i, j] = 0
            repaired_edges[j, i] = 0
            repaired_edges[i, j, new_type] = 1
            repaired_edges[j, i, new_type] = 1
        tested += 1
        with rdBase.BlockLogs():
            molecule, diagnostic = graph_to_mol_with_diagnostics(
                X, repaired_edges, atom_types, target_formula=target_formula
            )
        if molecule is None or not matches_formula(molecule, target_formula):
            continue
        if require_connected and len(Chem.GetMolFrags(molecule)) != 1:
            continue
        score = edits[tested - 1][0]
        if best is None or score < best[0]:
            best = (score, molecule, diagnostic, repaired_edges)
    if best is None:
        return original_mol, original_diagnostic, edges, tested
    return best[1], best[2], best[3], tested


_STANDARD_MAX_VALENCE = {
    "H": 1.0, "B": 3.0, "C": 4.0, "N": 3.0, "O": 2.0,
    "F": 1.0, "Si": 4.0, "P": 5.0, "S": 6.0, "Cl": 1.0,
    "Br": 1.0, "I": 1.0,
}


def _set_edge_type(edges: torch.Tensor, i: int, j: int, bond_type: int) -> None:
    if edges.dim() == 2:
        edges[i, j] = bond_type
        edges[j, i] = bond_type
    else:
        edges[i, j] = 0
        edges[j, i] = 0
        edges[i, j, bond_type] = 1
        edges[j, i, bond_type] = 1


def _reproject_invalid_aromatic_bonds(
    X: torch.Tensor,
    edges: torch.Tensor,
    final_probabilities: torch.Tensor,
    atom_types: list[str],
) -> tuple[torch.Tensor, int]:
    """Re-project aromatic bonds outside complete 5/6-membered rings to their
    highest-probability non-aromatic bond class under final_probabilities."""
    edge_classes = edges.argmax(dim=-1) if edges.dim() == 3 else edges.long()
    n = int(X.shape[0])
    atom_idx = X.argmax(dim=-1).tolist() if X.dim() == 2 else X.long().tolist()
    bond_map = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
    }
    rw = Chem.RWMol()
    for idx in atom_idx[:n]:
        rw.AddAtom(Chem.Atom(atom_types[int(idx)]))
    arom_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            bt = int(edge_classes[i, j])
            if bt in bond_map:
                rw.AddBond(i, j, bond_map[bt])
                if bt == 4:
                    arom_pairs.append((i, j))
    if not arom_pairs:
        return edges, 0
    mol = rw.GetMol()
    try:
        Chem.FastFindRings(mol)
    except Exception:
        return edges, 0
    ri = mol.GetRingInfo()
    good_arom_bonds: set[int] = set()
    for ring_atoms in ri.AtomRings():
        if len(ring_atoms) in (5, 6):
            ring_bonds = []
            for k in range(len(ring_atoms)):
                b = mol.GetBondBetweenAtoms(ring_atoms[k], ring_atoms[(k + 1) % len(ring_atoms)])
                if b is None:
                    ring_bonds = []
                    break
                ring_bonds.append(b)
            if ring_bonds and all(b.GetBondType() == Chem.BondType.AROMATIC for b in ring_bonds):
                for b in ring_bonds:
                    good_arom_bonds.add(b.GetIdx())

    probs = final_probabilities.float()
    repaired = edges.clone()
    changed = 0
    for i, j in arom_pairs:
        b = mol.GetBondBetweenAtoms(i, j)
        if b is None or b.GetIdx() in good_arom_bonds:
            continue
        non_arom_probs = probs[i, j, :4]
        new_type = int(non_arom_probs.argmax().item())
        _set_edge_type(repaired, i, j, new_type)
        changed += 1
    return repaired, changed


def _repair_invalid_graph_for_formula(
    X: torch.Tensor,
    edges: torch.Tensor,
    final_probabilities: torch.Tensor,
    atom_types: list[str],
    target_formula: str,
    require_connected: bool,
    decode_diagnostic: dict | None = None,
    max_edits: int = 48,
) -> tuple[Chem.Mol | None, dict | None, torch.Tensor, int]:
    """Posterior-guided repair for KekulizeException / AtomValenceException graphs.

    Uses only the model's final_probabilities, RDKit sanitization, target formula,
    and connectivity requirement. Never reads any reference structure.
    """
    def _is_acceptable(molecule: Chem.Mol | None) -> bool:
        if molecule is None or not matches_formula(molecule, target_formula):
            return False
        return not require_connected or len(Chem.GetMolFrags(molecule)) == 1

    error_type = (decode_diagnostic or {}).get("error_type") or ""
    error_msg = (decode_diagnostic or {}).get("error") or ""
    tested = 0
    best_valid = None  # (score, mol, diag, edges)

    # Step 1: For Kekulize/AtomKekulize errors, first re-project stray/invalid
    # aromatic bonds outside complete 5/6-membered rings to their highest-prob
    # non-aromatic class under final_probabilities.
    if error_type in ("KekulizeException", "AtomKekulizeException"):
        reproj_edges, n_changed = _reproject_invalid_aromatic_bonds(
            X, edges, final_probabilities, atom_types
        )
        if n_changed > 0:
            tested += 1
            with rdBase.BlockLogs():
                reproj_mol, reproj_diag = graph_to_mol_with_diagnostics(
                    X, reproj_edges, atom_types, target_formula=target_formula
                )
            if _is_acceptable(reproj_mol):
                return reproj_mol, reproj_diag, reproj_edges, tested
            if reproj_mol is not None:
                best_valid = (0.0, reproj_mol, reproj_diag, reproj_edges)
                rep2, diag2, edges2, t2 = _repair_single_bond_for_formula(
                    X, reproj_edges, final_probabilities, atom_types,
                    target_formula, require_connected,
                )
                tested += t2
                if _is_acceptable(rep2):
                    return rep2, diag2, edges2, tested

    # Step 2: Focused posterior-ranked 1-bond edits on problematic atoms.
    edge_classes = edges.argmax(dim=-1) if edges.dim() == 3 else edges.long()
    probs = final_probabilities.float()
    n = int(X.shape[0])
    num_classes = int(probs.shape[-1])
    bond_orders = (0.0, 1.0, 2.0, 3.0, 1.5)

    focus_atoms: set[int] = set()
    reduce_only = False
    if error_type in ("KekulizeException", "AtomKekulizeException"):
        m = re.search(r"Unkekulized atoms:\s*([0-9\s]+)", error_msg)
        if m:
            for tok in m.group(1).split():
                idx = int(tok)
                if 0 <= idx < n:
                    focus_atoms.add(idx)
        if not focus_atoms:
            for i in range(n):
                for j in range(i + 1, n):
                    if int(edge_classes[i, j]) == 4:
                        focus_atoms.add(i)
                        focus_atoms.add(j)
    elif error_type == "AtomValenceException":
        reduce_only = True
        for row in (decode_diagnostic or {}).get("atom_valences") or []:
            idx = int(row.get("index", -1))
            el = str(row.get("element", ""))
            bo = float(row.get("bond_order_sum", 0.0))
            if 0 <= idx < n and bo > _STANDARD_MAX_VALENCE.get(el, 4.0) + 1e-6:
                focus_atoms.add(idx)

    if not focus_atoms:
        if best_valid is not None:
            return best_valid[1], best_valid[2], best_valid[3], tested
        return None, decode_diagnostic, edges, tested

    edits = []
    for i in range(n):
        for j in range(i + 1, n):
            if i not in focus_atoms and j not in focus_atoms:
                continue
            old_type = int(edge_classes[i, j])
            old_order = bond_orders[old_type] if old_type < len(bond_orders) else 0.0
            row = probs[i, j]
            old_prob = float(row[old_type].clamp_min(1e-12))
            for new_type in range(min(len(bond_orders), num_classes)):
                if new_type == old_type:
                    continue
                if reduce_only and bond_orders[new_type] >= old_order:
                    continue
                new_prob = float(row[new_type].clamp_min(1e-12))
                edits.append((-(new_prob / old_prob), i, j, new_type))
    edits.sort()

    best_acceptable = None
    for score, i, j, new_type in edits[:max_edits]:
        cand_edges = edges.clone()
        _set_edge_type(cand_edges, i, j, new_type)
        tested += 1
        with rdBase.BlockLogs():
            cand_mol, cand_diag = graph_to_mol_with_diagnostics(
                X, cand_edges, atom_types, target_formula=target_formula
            )
        if cand_mol is None:
            continue
        if _is_acceptable(cand_mol):
            best_acceptable = (score, cand_mol, cand_diag, cand_edges)
            break
        if best_valid is None or score < best_valid[0]:
            best_valid = (score, cand_mol, cand_diag, cand_edges)

    if best_acceptable is not None:
        return best_acceptable[1], best_acceptable[2], best_acceptable[3], tested

    if best_valid is not None:
        _, valid_mol, valid_diag, valid_edges = best_valid
        rep2, diag2, edges2, t2 = _repair_single_bond_for_formula(
            X, valid_edges, final_probabilities, atom_types,
            target_formula, require_connected,
        )
        tested += t2
        if _is_acceptable(rep2):
            return rep2, diag2, edges2, tested
        return valid_mol, valid_diag, valid_edges, tested

    return None, decode_diagnostic, edges, tested


def _chain_graph_stats(edge_classes: np.ndarray, atom_types: np.ndarray,
                       sizes: list[int], bond_orders: np.ndarray,
                       max_valence: np.ndarray) -> dict[str, float]:
    """Summarize sampled bonds, excess valence and connectivity per molecule."""
    totals = defaultdict(list)
    for index, n in enumerate(sizes):
        parents = list(range(n))

        def root(atom: int) -> int:
            while parents[atom] != atom:
                parents[atom] = parents[parents[atom]]
                atom = parents[atom]
            return atom

        valence = np.zeros(n, dtype=np.float64)
        bonds = 0
        for left in range(n):
            for right in range(left + 1, n):
                bond = int(edge_classes[index, left, right])
                if bond == 0:
                    continue
                bonds += 1
                valence[left] += bond_orders[bond]
                valence[right] += bond_orders[bond]
                parents[root(left)] = root(right)
        totals["sampled_bonds"].append(bonds)
        totals["overvalent_atoms"].append(int(np.count_nonzero(
            valence > max_valence[atom_types[index, :n]] + 1e-6
        )))
        totals["components"].append(len({root(atom) for atom in range(n)}))
    return {key: float(np.mean(values)) for key, values in totals.items()}


def _chain_step_stats(before: torch.Tensor, output: dict, after: torch.Tensor,
                      X: torch.Tensor, node_mask: torch.Tensor,
                      model: FEGDiffModel) -> dict[str, float]:
    """One reverse-step snapshot; no truth graph or reference structure is used."""
    sizes = [int(size) for size in node_mask.sum(-1).tolist()]
    atom_types = X.argmax(-1).detach().cpu().numpy()
    orders = model.bond_order.detach().cpu().numpy()
    maxima = model.max_valence.detach().cpu().numpy()
    before_stats = _chain_graph_stats(
        before.argmax(-1).detach().cpu().numpy(), atom_types, sizes, orders, maxima,
    )
    after_stats = _chain_graph_stats(
        after.argmax(-1).detach().cpu().numpy(), atom_types, sizes, orders, maxima,
    )
    n = before.shape[1]
    pairs = (node_mask[:, :, None] & node_mask[:, None, :]
             & torch.triu(torch.ones(n, n, device=before.device, dtype=torch.bool), diagonal=1))
    base_presence = 1 - output["base_logits"].float().softmax(-1)[..., 0]
    guided_presence = 1 - output["guided_probs"].float()[..., 0]
    base_probs = output.get("base_probs", output["base_logits"].float().softmax(-1)).float()
    guided_probs = output["guided_probs"].float()
    probability_delta = guided_probs - base_probs
    correction = output.get("edge_correction")
    explicit_correction = output.get("explicit_positive_fragment_correction")
    fragment_graph = output.get("fragment_graph", {})
    support = fragment_graph.get("edge_support")
    return {
        **{f"before_{key}": value for key, value in before_stats.items()},
        **{f"after_{key}": value for key, value in after_stats.items()},
        "base_expected_bonds": float((base_presence * pairs).sum((1, 2)).mean().item()),
        "guided_expected_bonds": float((guided_presence * pairs).sum((1, 2)).mean().item()),
        "mean_abs_bond_probability_change": float(
            ((guided_presence - base_presence).abs() * pairs).sum()
            .div(pairs.sum().clamp_min(1)).item()
        ),
        "mean_abs_class_probability_change": float(
            (probability_delta.abs().sum(-1) * pairs).sum()
            .div(pairs.sum().clamp_min(1)).item()
        ),
        "bond_argmax_changed_fraction": float(
            (((base_probs.argmax(-1) > 0) != (guided_probs.argmax(-1) > 0)) * pairs)
            .sum().div(pairs.sum().clamp_min(1)).item()
        ),
        "bond_type_argmax_changed_fraction": float(
            ((base_probs.argmax(-1) != guided_probs.argmax(-1)) * pairs)
            .sum().div(pairs.sum().clamp_min(1)).item()
        ),
        "mean_abs_edge_correction": float(
            ((correction.float().abs().sum(-1) * pairs).sum()
             .div(pairs.sum().clamp_min(1))).item()
        ) if correction is not None and correction.ndim == 4 else 0.0,
        "mean_abs_explicit_positive_fragment_correction": float(
            ((explicit_correction.float().abs().sum(-1) * pairs).sum()
             .div(pairs.sum().clamp_min(1))).item()
        ) if explicit_correction is not None and explicit_correction.ndim == 4 else 0.0,
        "fragment_support_coverage": float(
            (((support.squeeze(-1) > 0) * pairs).sum()
             .div(pairs.sum().clamp_min(1))).item()
        ) if support is not None else 0.0,
    }


def _reference_edge_labels(smiles: str | None, atom_types: list[str],
                           target_atoms: np.ndarray, num_bond_types: int,
                           kekulize: bool) -> list[np.ndarray]:
    """Enumerate element-preserving reference-to-parent atom mappings."""
    mol = smiles_to_mol(smiles) if smiles else None
    if mol is None:
        return []
    try:
        ref_x, ref_a = mol_to_graph(mol, atom_types, num_bond_types, kekulize)
    except ValueError:
        return []
    ref_types = ref_x.argmax(-1).numpy()
    n = len(target_atoms)
    if len(ref_types) != n or sorted(ref_types.tolist()) != sorted(target_atoms.tolist()):
        return []
    # Exact enumeration is cheap for common small formulae. Cap highly symmetric
    # cases and retain the best score encountered rather than exploding runtime.
    from itertools import permutations
    groups = [np.flatnonzero(ref_types == atom_type).tolist() for atom_type in sorted(set(ref_types))]
    mapping_count = 1
    for group in groups:
        mapping_count *= math.factorial(len(group))
    if mapping_count > 100000:
        return []
    import itertools
    all_labels = ref_a.argmax(-1).numpy()
    outputs = []
    for choices in itertools.product(*(list(permutations(group)) for group in groups)):
        ref_to_parent = np.empty(n, dtype=np.int64)
        for group, parent_indices in zip(groups, choices):
            ref_to_parent[group] = parent_indices
        parent_to_ref = np.argsort(ref_to_parent)
        outputs.append(all_labels[np.ix_(parent_to_ref, parent_to_ref)])
    return outputs


def _chain_reference_metrics(edge_classes: np.ndarray,
                             reference_labels: list[np.ndarray]) -> dict[str, float]:
    """Best element-preserving whole-graph bond metrics over atom symmetries."""
    if not reference_labels:
        return {}
    n = edge_classes.shape[0]
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    pred = edge_classes[upper]
    best = None
    for ref in reference_labels:
        truth = ref[upper]
        exact = float(np.array_equal(pred, truth))
        true_bond, pred_bond = truth != 0, pred != 0
        tp = int(np.count_nonzero(true_bond & pred_bond))
        fp = int(np.count_nonzero(~true_bond & pred_bond))
        fn = int(np.count_nonzero(true_bond & ~pred_bond))
        type_correct = int(np.count_nonzero((truth == pred) & true_bond))
        score = (exact, tp - fp - fn, type_correct)
        if best is None or score > best[0]:
            best = (score, tp, fp, fn, type_correct, int(true_bond.sum()))
    _, tp, fp, fn, type_correct, true_bonds = best
    return {
        "exact_graph_under_element_symmetry": float(best[0][0]),
        "bond_precision": tp / max(1, tp + fp),
        "bond_recall": tp / max(1, true_bonds),
        "bond_f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "bond_type_accuracy_on_true_bonds": type_correct / max(1, true_bonds),
        "false_positive_bonds": float(fp),
        "false_negative_bonds": float(fn),
    }


def main():
    if "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--samples", type=str, required=True, help="推理样本 .json[.gz] 或 .jsonl[.gz]")
    parser.add_argument(
        "--fragment-oracle-annotations", type=str, default=None,
        help="仅用于 validation oracle 上限诊断：绕过碎片网络并注入标注局部图/mapping",
    )
    parser.add_argument(
        "--reference-file", type=str, default=None,
        help="预先从 SDF 生成的 split 真实结构表；仅用于生成后的指标计算，不输入模型",
    )
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--shard-index", type=int, default=0,
                        help="当前推理分片编号，从 0 开始")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="并行推理分片总数")
    parser.add_argument("--report-sample-count", action="store_true",
                        help="在状态文件中记录本分片谱图总数，供上层显示汇总进度")
    parser.add_argument(
        "--ablation", choices=ABLATION_MODES, default=None,
        help="使用与训练一致的消融模式；默认读取配置",
    )
    parser.add_argument(
        "--samples-per-input", type=int, default=None,
        help="每条谱图独立生成的分子图数量，用于 Top-k 评估",
    )
    parser.add_argument(
        "--legacy-condition-batch-encoding", action="store_true",
        help="按 2026-11-21 前的路径在扩展候选 batch 后逐候选重复编码谱图条件",
    )
    parser.add_argument(
        "--inference-mode", action="store_true",
        help="使用 PyTorch inference_mode 替代 no_grad；候选预算和采样逻辑不变",
    )
    parser.add_argument(
        "--bf16", action=argparse.BooleanOptionalAction, default=True,
        help="在 CUDA 上启用 bfloat16 autocast 加速推理（与训练精度一致，后验概率仍保持 FP32）；默认开启（可用 --no-bf16 关闭）",
    )
    parser.add_argument(
        "--final-step-attempts", type=int, default=None,
        help="每个候选最多从最终边分布抽取的图数；仅用分子式和化学合法性选图",
    )
    parser.add_argument(
        "--bond-presence-logit-bias", type=float, default=None,
        help="覆盖通用配置中的末步成键对数几率偏置",
    )
    parser.add_argument(
        "--require-connected", action=argparse.BooleanOptionalAction, default=None,
        help="末步重采样要求候选为单连通分子；默认读取通用采样配置",
    )
    parser.add_argument(
        "--formula-guided-edge-repair", action=argparse.BooleanOptionalAction, default=True,
        help="末步重采样后，对合法但氢数不匹配的图尝试少量高不确定度键级修正；默认开启（可用 --no-formula-guided-edge-repair 关闭）",
    )
    parser.add_argument(
        "--kekulize-guided-repair", action=argparse.BooleanOptionalAction, default=True,
        help="末步重采样后，对 KekulizeException/AtomValenceException 失败图使用末步后验概率做受控单键/芳香重投影修复；默认开启（可用 --no-kekulize-guided-repair 关闭）",
    )
    parser.add_argument(
        "--rank-by-frequency", action=argparse.BooleanOptionalAction, default=True,
        help="按 100 条独立采样链中同一分子(InChIKey-14)的出现频次优先排序（同频次按拟合分数排序）；默认开启（可用 --no-rank-by-frequency 关闭）",
    )
    parser.add_argument(
        "--mid-temp", type=float, default=1.0,
        help="中早期反向扩散步的温度系数（>1.0 适度放宽探索、缓解多链坍缩，默认 1.0 不改变原采样）",
    )
    parser.add_argument(
        "--mid-temp-min-t", type=float, default=0.3,
        help="应用 --mid-temp 的最小归一化时间步（默认 0.3，后期恢复 T=1.0 保证化学合法性）",
    )
    parser.add_argument(
        "--mid-temp-max-t", type=float, default=0.8,
        help="应用 --mid-temp 的最大归一化时间步（默认 0.8）",
    )
    parser.add_argument(
        "--final-low-temp-steps", type=int, default=0,
        help="最后 N 步反向扩散线性低温退火步数（例如 10 表示 t<=10 从 1.0 线性降温至 --final-low-temp-min；默认 0 关闭）",
    )
    parser.add_argument(
        "--final-low-temp-min", type=float, default=1.0,
        help="最后 N 步低温退火在 t=1 处的目标温度（例如 0.35；默认 1.0 关闭）",
    )
    parser.add_argument(
        "--neural-self-refine-steps", type=int, default=0,
        help="采样完成后对不合法/分子式不匹配候选复用同一神经去噪器+修正器做异常边局部掩码重去噪步数（0 关闭，推荐 2–3；零启发式修边）",
    )
    parser.add_argument(
        "--neural-self-refine-t", type=float, default=0.08,
        help="异常边局部掩码重去噪的起始归一化时间步 t_ref（默认 0.08，打破 t=0 自锁）",
    )
    parser.add_argument(
        "--cfg-scale", type=float, default=1.0,
        help="Classifier-Free Guidance 引导强度 w（默认 1.0 关闭；配合 CFG 训练权重可设为 1.5–2.5）",
    )
    parser.add_argument(
        "--cfg-min-t", type=float, default=0.30,
        help="CFG 生效的最低归一化时间步（默认 0.30，即仅在骨架定型期 t>=150 启用）",
    )
    parser.add_argument(
        "--adapter-scale-schedule", type=str, default=None,
        help="多尺度残差碎片条件引导强度表（逗号分隔，例如 '0.0,0.5,1.0'），在总采样预算 K 内分层分配，默认 None (全部 1.0)",
    )
    parser.add_argument(
        "--corrector-scale-schedule", type=str, default=None,
        help="Stage 3 多尺度显式投影修正强度表（逗号分隔，例如 '0.0,0.75,1.5'），默认 None (全部 1.0)",
    )
    parser.add_argument(
        "--frag-cfg-scale", type=float, default=1.0,
        help="Stage 2/3 碎片增量引导强度 w_frag（默认 1.0 关闭；>1.0 时放大 logits_S2 - logits_S1）",
    )
    parser.add_argument(
        "--frag-cfg-max-t", type=float, default=0.65,
        help="Fragment-Delta Guidance 生效的最高归一化时间步（默认 0.65）",
    )
    parser.add_argument(
        "--frag-cfg-adaptive", action="store_true",
        help="按碎片分支平均槽位集中度动态调节 Frag-CFG 强度（高纯度碎片强引导，高歧义大分子回落 1.0）",
    )
    parser.add_argument(
        "--poe-scale", type=float, default=0.0,
        help="v15 解耦碎片 PoE 融合强度 lambda（0.0=关闭，与 Stage 1 严格一致；>0 时融合 log p_S1 + lambda*(log p_frag - log pi_marg)）",
    )
    parser.add_argument(
        "--poe-min-t", type=float, default=0.0,
        help="v15 PoE 融合生效的最低归一化时间步（默认 0.0）",
    )
    parser.add_argument(
        "--poe-max-t", type=float, default=1.0,
        help="v15 PoE 融合生效的最高归一化时间步（默认 1.0）",
    )
    parser.add_argument(
        "--poe-adaptive", action="store_true",
        help="按碎片分支平均槽位集中度动态调节 PoE lambda 强度",
    )
    parser.add_argument(
        "--poe-mode", choices=("bayes_lr", "interp", "poe_marg"), default="bayes_lr",
        help="v15 PoE 融合模式：bayes_lr(精确贝叶斯似然比)、interp(无偏凸几何平均)、poe_marg(减静态边缘先验)",
    )
    parser.add_argument(
        "--poe-size-gamma", type=float, default=0.0,
        help="v15 PoE 分子尺寸自适应斜率 gamma（0.0=关闭；>0 时大分子自动增强碎片似然比，clamp 到 [0.85, 1.80]）",
    )
    parser.add_argument(
        "--poe-smooth-window", action="store_true",
        help="v15 PoE 使用平滑正弦钟形时间窗 sin(pi*(t-t_min)/(t_max-t_min)) 替代硬截断",
    )
    parser.add_argument(
        "--poe-stride", type=int, default=1,
        help="v15 PoE 注入步长（1=每步注入；2/4=每 2/4 步注入一次，校准 500 步累积强度并提速 ~1.5-2x）",
    )
    parser.add_argument(
        "--poe-scale-schedule", type=str, default=None,
        help="v15 多尺度 PoE 抽样预算分层表（逗号分隔，如 '0.0,0.15,0.30'，在 K 次抽样中分层分配 lambda）",
    )
    parser.add_argument(
        "--res-scale", type=float, default=0.0,
        help="v16 纯碎片残差去噪强度 lambda（0.0=关闭，与 Stage 1 严格一致；>0 时加 lambda*(delta(F)-delta(empty))）",
    )
    parser.add_argument(
        "--res-scale-schedule", type=str, default=None,
        help="v16 多尺度纯碎片残差抽样分层表（逗号分隔，如 '0.0,0.5,1.0'）",
    )
    parser.add_argument(
        "--res-min-t", type=float, default=0.0,
        help="v16 纯碎片残差生效的最低归一化时间步（默认 0.0）",
    )
    parser.add_argument(
        "--res-max-t", type=float, default=1.0,
        help="v16 纯碎片残差生效的最高归一化时间步（默认 1.0）",
    )
    parser.add_argument(
        "--res-size-gamma", type=float, default=0.0,
        help="v16 纯碎片残差分子尺寸自适应斜率",
    )
    parser.add_argument(
        "--fg-alpha", type=float, default=0.0,
        help="v18 碎片引导并行去噪器融合权重 alpha（0.0=纯 Stage 1；1.0=纯 Stage 2B；0<alpha<1=(1-alpha)*S1+alpha*S2）",
    )
    parser.add_argument(
        "--fg-alpha-schedule", type=str, default=None,
        help="v18 多尺度融合权重表（逗号分隔，如 '0.4,0.7,1.0'）",
    )
    parser.add_argument(
        "--fg-drop-fragment", action="store_true",
        help="v18 零碎片对照消融开关（强制置空 Stage 2A 碎片证据）",
    )
    parser.add_argument(
        "--frag-conflict-refine", action="store_true",
        help="在 neural_self_refine 中额外对碎片冲突边执行强制重掩码（默认关闭，保持 v8_row3 原版价态修复 refine）",
    )
    parser.add_argument(
        "--sampling-steps", type=int, default=0,
        help="反向扩散采样总步数（0 表示完整 T=500 步；设为 125/255 可用精确闭式跨步后验提速）",
    )
    parser.add_argument(
        "--dense-low-t", type=int, default=0,
        help="跨步加速时保持全密 1-step 采样的低噪截止时间步（例如 175 完整覆盖 Stage 3 cutoff_t=0.35；默认 0 使用 min(50, steps//2)）",
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="最多读取多少条输入谱图，便于在固定测试 split 上做小规模评估",
    )
    parser.add_argument(
        "--spectrum-condition-control",
        choices=("normal", "zero", "same_formula_other"), default="normal",
        help="条件干预：原谱图、空谱图，或同分子式另一张谱图；分子式保持不变",
    )
    parser.add_argument(
        "--spectrum-donor-file", type=str, default=None,
        help="same_formula_other 模式使用的 donor JSON，键为输入索引，值含 formula 和 S",
    )
    parser.add_argument(
        "--diagnostic-graph-limit", type=int, default=100,
        help="最多在进度文件中保存多少张失败图的完整边列表",
    )
    parser.add_argument(
        "--save-graphs", action="store_true",
        help="在逐谱图进度文件中保存每个最终候选的原子与键类别，供实验图册使用",
    )
    parser.add_argument("--no-progress", action="store_true", help="关闭推理进度条")
    parser.add_argument(
        "--skip-mces", action="store_true",
        help="跳过可能耗时很长的精确 MCES 搜索；其余准确率与相似度指标照常计算",
    )
    parser.add_argument(
        "--metric-workers", type=int, default=1,
        help="分子指标计算使用的 CPU 进程数；不改变采样结果",
    )
    parser.add_argument(
        "--trace-steps", type=int, nargs="+", default=[],
        help="在指定反向扩散步保存采样键数、超价原子数和连通分量；例如 500 250 50 10 1",
    )
    parser.add_argument(
        "--trace-reference-graphs", action="store_true",
        help="诊断用：逐时间步保存真实键图对照指标与候选边类别；不参与模型输入或排序",
    )
    parser.add_argument(
        "--trace-reference-candidates", type=int, default=8,
        help="逐步真实图对照最多追踪每条谱图的前 N 个候选；0 表示全部",
    )
    parser.add_argument(
        "--common-random-numbers", action="store_true",
        help="诊断模式：为每条谱图建立局部随机流，供相同 seed 的对照臂复用；默认采样不变",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="从逐谱图进度文件续跑；要求输入、检查点和采样参数与原运行一致",
    )
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=None, help="覆盖配置随机种子")
    args = parser.parse_args()

    config_dir = os.path.dirname(args.config) or "configs"
    config_name = os.path.basename(args.config)
    cfg = load_config(config_dir, config_name, overrides=args.set)
    default_samples, default_attempts = get_sampling_defaults(cfg)
    if args.samples_per_input is None:
        args.samples_per_input = default_samples
    if args.final_step_attempts is None:
        args.final_step_attempts = default_attempts
    if args.require_connected is None:
        args.require_connected = bool(
            cfg.get("sampling", {}).get("require_connected", True)
        )
    if args.bond_presence_logit_bias is None:
        args.bond_presence_logit_bias = float(
            cfg.get("sampling", {}).get("bond_presence_logit_bias", 0.0)
        )
    trace_steps = set(args.trace_steps)
    if any(step < 1 or step > int(cfg.model.timesteps) for step in trace_steps):
        parser.error(f"--trace-steps 必须在 1..{int(cfg.model.timesteps)} 之间")
    if args.ablation is not None:
        cfg.model.ablation = args.ablation
    if args.seed is not None:
        cfg.general.seed = args.seed
    set_seed(int(cfg.general.seed))
    device = get_device(args.device or str(cfg.general.device))

    atom_types = list(cfg.dataset.atom_types)
    samples = load_inference_samples(
        args.samples, int(cfg.dataset.max_peaks), args.max_samples, atom_types
    )
    oracle_samples = None
    if args.fragment_oracle_annotations:
        if str(cfg.model.ablation) not in CASCADE_MODES:
            parser.error("真实碎片 oracle 需要 cascade 模型 checkpoint")
        if args.legacy_condition_batch_encoding:
            parser.error("oracle 诊断要求 cached single-condition encoding")
        oracle_samples = load_oracle_annotation_samples(
            args.fragment_oracle_annotations, cfg, len(samples)
        )
        for raw_sample, annotation_sample in zip(samples, oracle_samples):
            validate_oracle_alignment(raw_sample, annotation_sample)
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("要求 0 <= shard-index < num-shards")
    if args.num_shards > 1:
        samples = samples[args.shard_index::args.num_shards]
    if not samples:
        raise ValueError("测试文件中没有分子式属于当前元素词表的有效谱图")
    if args.spectrum_condition_control == "zero":
        # Preserve the formula and atom inventory; remove only measured peaks.
        for sample in samples:
            sample["S"] = []
    elif args.spectrum_condition_control == "same_formula_other":
        if not args.spectrum_donor_file:
            parser.error("same_formula_other 模式必须提供 --spectrum-donor-file")
        donor_payload = json.loads(Path(args.spectrum_donor_file).read_text(encoding="utf-8"))
        donors = donor_payload.get("donors", donor_payload)
        if not isinstance(donors, dict):
            parser.error("spectrum donor 文件必须包含 donors 对象")
        for index, sample in enumerate(samples):
            donor = donors.get(str(index))
            if not isinstance(donor, dict) or not isinstance(donor.get("S"), list):
                raise ValueError(f"缺少谱图 {index} 的有效 donor")
            if str(donor.get("formula")) != str(sample.get("formula")):
                raise ValueError(f"谱图 {index} 的 donor 分子式不匹配")
            sample["S"] = donor["S"]
    if args.reference_file:
        references_by_key = load_reference_smiles(args.reference_file)
        matched_references = 0
        for sample in samples:
            inchikey = str(sample.get("inchikey") or "").strip().upper()
            sample["smiles"] = references_by_key.get(inchikey)
            matched_references += sample["smiles"] is not None
        print(
            f"评估参考结构匹配：{matched_references:,}/{len(samples):,} 条谱图；"
            "参考 SMILES 仅在生成后用于计算指标。",
            flush=True,
        )
    if args.output is None:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = os.path.join("outputs", "inference", training_run_name(cfg, stamp), "samples.json")
    budget = int(args.samples_per_input)
    if budget < 1:
        parser.error("--samples-per-input 必须至少为 1")
    if args.final_step_attempts < 1:
        parser.error("--final-step-attempts 必须至少为 1")
    if not np.isfinite(args.bond_presence_logit_bias):
        parser.error("--bond-presence-logit-bias 必须是有限数")
    output_path = Path(args.output)
    progress_path = Path(args.output + ".progress.jsonl")
    state_path = Path(args.output + ".state.json")
    output_lock = _lock_output(output_path)
    run_signature = {
        "samples": _file_signature(args.samples),
        "references": _file_signature(args.reference_file),
        "fragment_oracle_annotations": _file_signature(args.fragment_oracle_annotations),
        "fragment_evidence_protocol": (
            (
                "gold_mapping_induced_signed_local_bonds_v1"
                if bool(cfg.model.get("signed_fragment_evidence_enabled", False))
                else "gold_mapping_induced_positive_local_bonds_v1"
            ) if args.fragment_oracle_annotations else "predicted_fragment_branch"
        ),
        "checkpoint": _file_signature(args.checkpoint),
        "seed": int(cfg.general.seed),
        "samples_per_input": budget,
        "final_step_attempts": args.final_step_attempts,
        "bond_presence_logit_bias": args.bond_presence_logit_bias,
        "require_connected": bool(args.require_connected),
        "formula_guided_edge_repair": bool(args.formula_guided_edge_repair),
        "kekulize_guided_repair": bool(args.kekulize_guided_repair),
        "rank_by_frequency": bool(args.rank_by_frequency),
        "mid_temp": float(args.mid_temp),
        "mid_temp_min_t": float(args.mid_temp_min_t),
        "mid_temp_max_t": float(args.mid_temp_max_t),
        "final_low_temp_steps": int(args.final_low_temp_steps),
        "final_low_temp_min": float(args.final_low_temp_min),
        "neural_self_refine_steps": int(args.neural_self_refine_steps),
        "max_samples": args.max_samples,
        "spectrum_condition_control": args.spectrum_condition_control,
        "condition_encoding_mode": (
            "legacy_repeated_candidate_batch"
            if args.legacy_condition_batch_encoding
            else "cached_single_condition_expanded"
        ),
        "inference_mode": bool(args.inference_mode),
        "diagnostic_graph_limit": max(0, int(args.diagnostic_graph_limit)),
        "device": str(device),
        "common_random_numbers": bool(args.common_random_numbers),
        "trace_reference_graphs": bool(args.trace_reference_graphs),
        "trace_reference_candidates": int(args.trace_reference_candidates),
        "experiment": experiment_signature(cfg),
    }
    if args.spectrum_donor_file:
        run_signature["spectrum_donor_file"] = _file_signature(args.spectrum_donor_file)
    if args.num_shards > 1:
        run_signature.update(shard_index=args.shard_index, num_shards=args.num_shards)
    if args.save_graphs:
        run_signature["save_graphs"] = True
    if trace_steps:
        run_signature["trace_steps"] = sorted(trace_steps)
    if args.trace_reference_graphs and not trace_steps:
        parser.error("--trace-reference-graphs 必须与 --trace-steps 一起使用")
    if args.trace_reference_candidates < 0:
        parser.error("--trace-reference-candidates 不能小于 0")
    progress_records = _open_resumable_progress(
        output_path, progress_path, state_path, run_signature, args.resume
    )
    if args.report_sample_count:
        _atomic_write_json(state_path, {"signature": run_signature, "sample_count": len(samples)})
    if len(progress_records) > len(samples):
        raise ValueError("推理进度记录多于当前输入谱图数量；请检查输入文件或使用新输出路径")

    if len(progress_records) < len(samples):
        # 完整进度只需重新计算指标，不加载模型或执行反向扩散。
        de = int(cfg.dataset.num_bond_types)
        dummy_m = torch.ones(de) / de
        model = FEGDiffModel(cfg, dummy_m, device).to(device)
        load_checkpoint(model, args.checkpoint)
        e_marginals = model.marginals.detach()
        schedule, transition = build_edge_transition(
            str(cfg.model.noise_schedule), int(cfg.model.timesteps), e_marginals
        )
        model.eval()
    results, sampled_smiles, formula_matches = [], [], []
    ranked_groups, raw_candidate_groups, references, target_formulas = [], [], [], []
    decode_failure_counts = Counter()
    initial_decode_failure_counts = Counter()
    initial_valid_count = initial_formula_match_count = 0
    detailed_failure_graphs = 0
    diagnostic_graph_limit = max(0, int(args.diagnostic_graph_limit))
    inference_seconds_total = 0.0
    chain_traces = [record["chain_trace"] for record in progress_records] if trace_steps else []
    for record in progress_records:
        input_index = int(record["input_index"])
        formula = str(record["formula"])
        reference = record.get("reference")
        ranked_rows = record["ranked_candidates"]
        sampled_candidates = record["sampled_candidates"]
        references.append(reference)
        target_formulas.append(formula)
        ranked_groups.append([row.get("smiles") for row in ranked_rows])
        raw_candidate_groups.append(sorted(
            sampled_candidates, key=lambda row: float(row.get("ranking_score") or 0.0),
            reverse=True,
        ))
        inference_seconds_total += float(record.get("sample_inference_seconds", 0.0))
        detailed_failure_graphs = max(
            detailed_failure_graphs,
            int(record.get("detailed_failure_graphs_total", 0)),
        )
        for candidate in sampled_candidates:
            sampled_smiles.append(candidate.get("raw_smiles"))
            formula_matches.append(bool(candidate.get("formula_match")))
            initial_valid_count += int(bool(candidate.get("initial_raw_valid")))
            initial_formula_match_count += int(bool(candidate.get("initial_formula_match")))
            if candidate.get("initial_failure"):
                initial_decode_failure_counts[candidate["initial_failure"]] += 1
            if candidate.get("raw_smiles") is None:
                diagnostic = candidate.get("decode_diagnostic") or {}
                failure_key = (
                    f"{diagnostic.get('stage', 'unknown')}:"
                    f"{diagnostic.get('error_type') or 'unknown'}"
                )
                decode_failure_counts[failure_key] += 1
        for candidate_index, row in enumerate(ranked_rows):
            results.append({
                "id": input_index * budget + candidate_index,
                "input_index": input_index,
                "candidate_index": candidate_index,
                "formula": formula,
                "generated_formula": row.get("generated_formula"),
                "formula_match": bool(row.get("formula_match", False)),
                "smiles": row.get("smiles"),
                "raw_smiles": row.get("raw_smiles"),
                "reference": reference,
                "ranking_score": row.get("ranking_score"),
            })
    inference_context = torch.inference_mode if args.inference_mode else torch.no_grad
    amp_context = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (args.bf16 and device.type == "cuda") else nullcontext()
    )
    with inference_context(), amp_context:
        # 单谱图构造图张量，避免将整个测试集填充到最大的分子尺寸。
        for input_index, sample in enumerate(tqdm(
            samples,
            desc="Inference spectra",
            unit="spectrum",
            dynamic_ncols=True,
            disable=args.no_progress,
        )):
            if input_index < len(progress_records):
                continue
            # Each spectrum gets a stable RNG stream, so a resumed run reproduces
            # the same candidates regardless of how many earlier spectra were saved.
            global_index = input_index * args.num_shards + args.shard_index
            spectrum_seed = (int(cfg.general.seed) + (global_index + 1) * 1_000_003) % (2**32)
            set_seed(spectrum_seed)
            if device.type == "cuda":
                torch.cuda.synchronize()
            sample_started = time.perf_counter()
            batch, ref_smiles, formulas = collate_inference([sample], atom_types, device)
            oracle_fragment_single = None
            oracle_coverage = None
            if oracle_samples is not None:
                annotation_sample = oracle_samples[input_index]
                oracle_fragment_single, oracle_coverage = build_oracle_fragment(
                    annotation_sample,
                    batch["X"],
                    hidden_dim=int(cfg.model.hidden_dim),
                    bond_dim=int(cfg.dataset.num_bond_types),
                    max_local_nodes=int(cfg.model.get("fragment_local_nodes", 32)),
                    exclude_precursor=bool(
                        cfg.model.get("fragment_supervision_exclude_precursor", False)
                    ),
                    device=device,
                    include_negative_evidence=bool(
                        cfg.model.get("signed_fragment_evidence_enabled", False)
                    ),
                )
            if args.legacy_condition_batch_encoding:
                # Reproduce the historical inference order: first construct a
                # candidate-sized batch, then encode the repeated conditions.
                batch, ref_smiles, formulas, _ = repeat_inference_batch(
                    batch, ref_smiles, formulas, budget
                )
                x, spec = batch["X"], batch["S"]
                pm, nm = batch["peak_mask"], batch["node_mask"]
                cond = batch["conditions"]
                encoded = model.encode_condition(x, spec, pm, nm, cond)
            else:
                # All candidate draws share one spectrum/formula. Cache its
                # condition representation and expand it across candidates.
                single_encoded = model.encode_condition(
                    batch["X"], batch["S"], batch["peak_mask"],
                    batch["node_mask"], batch["conditions"],
                    skip_fragment_encoder=oracle_samples is not None,
                )
                batch, ref_smiles, formulas, _ = repeat_inference_batch(
                    batch, ref_smiles, formulas, budget
                )
                x, spec = batch["X"], batch["S"]
                pm, nm = batch["peak_mask"], batch["node_mask"]
                cond = batch["conditions"]
                encoded = repeat_encoded_condition(single_encoded, budget)
            if args.adapter_scale_schedule:
                scale_vals = [float(tok.strip()) for tok in args.adapter_scale_schedule.split(",") if tok.strip()]
                if scale_vals:
                    scale_list = [scale_vals[(i * len(scale_vals)) // budget] for i in range(budget)]
                    encoded["_adapter_scale"] = torch.tensor(scale_list, dtype=torch.float32, device=device)
            if args.corrector_scale_schedule:
                c_vals = [float(tok.strip()) for tok in args.corrector_scale_schedule.split(",") if tok.strip()]
                if c_vals:
                    c_list = [c_vals[i % len(c_vals)] for i in range(budget)]
                    encoded["_corrector_scale"] = torch.tensor(c_list, dtype=torch.float32, device=device)
            if abs(float(args.frag_cfg_scale) - 1.0) > 1e-4:
                encoded["_frag_cfg_scale"] = float(args.frag_cfg_scale)
                encoded["_frag_cfg_max_t"] = float(args.frag_cfg_max_t)
                encoded["_frag_cfg_adaptive"] = bool(args.frag_cfg_adaptive)
            encoded["_poe_eval_fusion"] = True
            poe_sched_vals = (
                [float(tok.strip()) for tok in args.poe_scale_schedule.split(",") if tok.strip()]
                if args.poe_scale_schedule else []
            )
            eff_poe_max = max(poe_sched_vals) if poe_sched_vals else float(args.poe_scale)
            if eff_poe_max > 1e-6:
                encoded["_poe_scale"] = eff_poe_max
                if poe_sched_vals:
                    p_list = [poe_sched_vals[(i * len(poe_sched_vals)) // budget] for i in range(budget)]
                    encoded["_poe_scale_vec"] = torch.tensor(p_list, dtype=torch.float32, device=device)
                encoded["_poe_min_t"] = float(args.poe_min_t)
                encoded["_poe_max_t"] = float(args.poe_max_t)
                encoded["_poe_adaptive"] = bool(args.poe_adaptive)
                encoded["_poe_mode"] = str(args.poe_mode)
                encoded["_poe_size_gamma"] = float(args.poe_size_gamma)
                encoded["_poe_smooth_window"] = bool(args.poe_smooth_window)
                encoded["_poe_stride"] = max(1, int(args.poe_stride))
            encoded["_res_eval_mode"] = True
            res_sched_vals = (
                [float(tok.strip()) for tok in args.res_scale_schedule.split(",") if tok.strip()]
                if args.res_scale_schedule else []
            )
            eff_res_max = max(res_sched_vals) if res_sched_vals else float(args.res_scale)
            encoded["_res_scale"] = eff_res_max
            if eff_res_max > 1e-6:
                if res_sched_vals:
                    r_list = [res_sched_vals[(i * len(res_sched_vals)) // budget] for i in range(budget)]
                    encoded["_res_scale_vec"] = torch.tensor(r_list, dtype=torch.float32, device=device)
                encoded["_res_min_t"] = float(args.res_min_t)
                encoded["_res_max_t"] = float(args.res_max_t)
                encoded["_res_size_gamma"] = float(args.res_size_gamma)
            encoded["_fg_eval_mode"] = True
            fg_sched_vals = (
                [float(tok.strip()) for tok in args.fg_alpha_schedule.split(",") if tok.strip()]
                if args.fg_alpha_schedule else []
            )
            eff_fg_max = max(fg_sched_vals) if fg_sched_vals else float(args.fg_alpha)
            encoded["_fg_alpha"] = eff_fg_max
            if eff_fg_max > 1e-6 and fg_sched_vals:
                fg_list = [fg_sched_vals[(i * len(fg_sched_vals)) // budget] for i in range(budget)]
                encoded["_fg_alpha_vec"] = torch.tensor(fg_list, dtype=torch.float32, device=device)
            if bool(args.fg_drop_fragment):
                encoded["_fg_drop_fragment"] = True
            oracle_fragment = (
                repeat_encoded_condition(oracle_fragment_single, budget)
                if oracle_fragment_single is not None else None
            )
            chain_trace = []
            common_rng = None
            if args.common_random_numbers:
                # CPU generator makes identical uniform streams portable across GPU arms.
                common_rng = torch.Generator(device="cpu")
                common_rng.manual_seed(spectrum_seed)

            reference_labels = []
            trace_candidate_indices = (
                set(range(budget if args.trace_reference_candidates == 0
                          else min(budget, args.trace_reference_candidates)))
                if args.trace_reference_graphs else set()
            )
            if args.trace_reference_graphs and ref_smiles[0]:
                reference_labels = _reference_edge_labels(
                    ref_smiles[0], atom_types,
                    x[0, :int(nm[0].sum())].argmax(-1).detach().cpu().numpy(),
                    int(cfg.dataset.num_bond_types),
                    bool(cfg.dataset.get("kekulize_aromatic_bonds", False)),
                )

            def record_chain_step(step: int, before: torch.Tensor, output: dict,
                                  after: torch.Tensor) -> None:
                if step in trace_steps:
                    trace_row = {
                        "step": step,
                        **_chain_step_stats(before, output, after, x, nm, model),
                    }
                    if reference_labels and trace_candidate_indices:
                        per_candidate = []
                        for candidate_index in sorted(trace_candidate_indices):
                            n_atoms = int(nm[candidate_index].sum())
                            before_classes = before[candidate_index, :n_atoms, :n_atoms].argmax(-1).detach().cpu().numpy()
                            after_classes = after[candidate_index, :n_atoms, :n_atoms].argmax(-1).detach().cpu().numpy()
                            per_candidate.append({
                                "candidate_index": candidate_index,
                                "reference_before": _chain_reference_metrics(
                                    before_classes, reference_labels
                                ),
                                "reference_after": _chain_reference_metrics(
                                    after_classes, reference_labels
                                ),
                                "after_edges": [
                                    [int(i), int(j), int(after_classes[i, j])]
                                    for i in range(n_atoms) for j in range(i + 1, n_atoms)
                                    if after_classes[i, j] != 0
                                ],
                            })
                        trace_row["reference_candidates"] = per_candidate
                    chain_trace.append(trace_row)

            edges = sample_molecules(
                model, schedule, transition, x, spec, pm, nm, cfg,
                conditions=cond, encoded=encoded,
                show_progress=not args.no_progress,
                progress_desc=f"Diffusion {input_index + 1}/{len(samples)}",
                trace_callback=record_chain_step if trace_steps else None,
                bond_presence_logit_bias=args.bond_presence_logit_bias,
                common_random_generator=common_rng,
                fragment_override=oracle_fragment,
                mid_temp=args.mid_temp,
                mid_temp_min_t=args.mid_temp_min_t,
                mid_temp_max_t=args.mid_temp_max_t,
                final_low_temp_steps=args.final_low_temp_steps,
                final_low_temp_min=args.final_low_temp_min,
                cfg_scale=args.cfg_scale,
                cfg_min_t=args.cfg_min_t,
                sampling_steps=args.sampling_steps,
                dense_low_t=args.dense_low_t,
            )
            final_attempt_uniforms_cpu = None
            if common_rng is not None:
                final_attempt_uniforms_cpu = torch.rand(
                    (budget, args.final_step_attempts, x.shape[1], x.shape[1]),
                    device=common_rng.device,
                    generator=common_rng,
                )
            final = model.denoise(
                x, edges, nm, torch.zeros(x.shape[0], device=device), encoded,
                fragment_override=oracle_fragment,
            )
            final_probs = _apply_bond_presence_logit_bias(
                final["guided_probs"].float(), args.bond_presence_logit_bias
            )
            neural_refined_edges_cpu = []
            if args.neural_self_refine_steps > 0:
                cur_e = edges
                cur_probs = final_probs
                n_mat = x.shape[1]
                de_mat = final_probs.shape[-1]
                pm_refine = (nm[:, :, None] & nm[:, None, :]) & ~torch.eye(
                    n_mat, device=device, dtype=torch.bool
                ).unsqueeze(0)
                orders_ref = model.bond_order.to(device=device, dtype=torch.float32).view(1, 1, 1, de_mat)
                atom_limits_ref = (
                    x.float() * model.max_valence.to(device=device, dtype=torch.float32).view(1, 1, -1)
                ).sum(dim=-1)
                base_t_ref = max(0.01, min(0.25, float(args.neural_self_refine_t)))
                for _ref_step in range(int(args.neural_self_refine_steps)):
                    cur_cls = cur_e.argmax(dim=-1)
                    cur_val = (cur_e.float() * orders_ref).sum(dim=-1).sum(dim=-1)
                    val_bad = (cur_val > atom_limits_ref + 1e-2) & nm
                    if de_mat > 4:
                        arom_deg = cur_e[..., 4].float().sum(dim=-1)
                        arom_bad = ((arom_deg > 0.5) & (arom_deg < 1.5)) | (arom_deg > 3.5)
                        arom_bad = arom_bad & nm
                    else:
                        arom_bad = torch.zeros_like(val_bad)
                    bad_atom = val_bad | arom_bad
                    has_bond = cur_e[..., 1:].sum(dim=-1) > 0.5
                    # Mask missing ring-closing pairs between two bad atoms + existing bonds incident to bad atoms
                    bad_pair_direct = bad_atom[:, :, None] & bad_atom[:, None, :]
                    bad_existing = (bad_atom[:, :, None] | bad_atom[:, None, :]) & has_bond
                    mask_edge = (bad_pair_direct | bad_existing) & pm_refine
                    # Conflict-driven fragment masking (opt-in via --frag-conflict-refine)
                    frag_g = (ref_out if _ref_step > 0 else final).get("fragment_graph")
                    if args.frag_conflict_refine and frag_g is not None and "edge_support" in frag_g and "edge_evidence" in frag_g:
                        f_sup = frag_g["edge_support"].float().squeeze(-1)
                        f_ev = frag_g["edge_evidence"].float()
                        f_bond_p = f_ev[..., 1:].sum(dim=-1)
                        # Contradiction: fragment strongly supports a bond where cur_e has none,
                        # or strongly disagrees on bond order.
                        cur_no_bond = (cur_cls == 0)
                        frag_says_bond = (f_sup > 0.35) & (f_bond_p > 0.65) & cur_no_bond & pm_refine
                        frag_cls = f_ev.argmax(dim=-1)
                        frag_cls_conf = f_ev.max(dim=-1).values
                        frag_wrong_type = (f_sup > 0.50) & (frag_cls != cur_cls) & (frag_cls > 0) & (frag_cls_conf > 0.70) & pm_refine
                        frag_conflict_score = (f_sup * (frag_says_bond | frag_wrong_type).float())
                        triu_m = torch.triu(torch.ones(n_mat, n_mat, device=device, dtype=torch.bool), diagonal=1).unsqueeze(0)
                        flat_sc = frag_conflict_score.masked_fill(~triu_m, 0.0).reshape(x.shape[0], -1)
                        k_conf = min(4, flat_sc.shape[1])
                        top_vals, top_idx = flat_sc.topk(k_conf, dim=-1)
                        frag_mask_flat = torch.zeros_like(flat_sc, dtype=torch.bool)
                        frag_mask_flat.scatter_(1, top_idx, top_vals > 0.0)
                        frag_mask_2d = frag_mask_flat.reshape(x.shape[0], n_mat, n_mat)
                        mask_edge = mask_edge | frag_mask_2d | frag_mask_2d.transpose(1, 2)
                    # Fallback for graphs without local valence/dangling-arom/fragment-conflict flags:
                    # mask uncertain existing bonds (confidence < 0.85) so the denoiser+corrector can re-predict them.
                    no_local_bad = ~mask_edge.any(dim=(1, 2))
                    if no_local_bad.any():
                        sym_cur_p = 0.5 * (cur_probs + cur_probs.transpose(1, 2))
                        cur_conf = sym_cur_p.max(dim=-1).values
                        uncertain_bonds = has_bond & (cur_conf < 0.85) & pm_refine
                        mask_edge = torch.where(no_local_bad[:, None, None], uncertain_bonds, mask_edge)
                    mask_edge = mask_edge | mask_edge.transpose(1, 2)
                    # Corrupt ONLY masked edges to no-bond (class 0) and re-denoise at t_ref > 0 to break t=0 self-locking
                    corrupted_cls = torch.where(mask_edge, torch.zeros_like(cur_cls), cur_cls)
                    corrupted_e = torch.nn.functional.one_hot(corrupted_cls, num_classes=de_mat).to(dtype=edges.dtype)
                    t_ref_val = min(0.25, base_t_ref * (1.0 + 0.5 * _ref_step))
                    t_ref_tensor = torch.full((x.shape[0],), t_ref_val, device=device, dtype=torch.float32)
                    ref_out = model.denoise(
                        x, corrupted_e, nm, t_ref_tensor, encoded, fragment_override=oracle_fragment
                    )
                    ref_probs = _apply_bond_presence_logit_bias(
                        ref_out["guided_probs"].float(), args.bond_presence_logit_bias
                    )
                    sym_p = 0.5 * (ref_probs + ref_probs.transpose(1, 2))
                    pred_cls = sym_p.argmax(dim=-1)
                    pred_cls = torch.where(pm_refine, pred_cls, torch.zeros_like(pred_cls))
                    new_cls = torch.where(mask_edge, pred_cls, cur_cls)
                    new_up = torch.triu(new_cls, diagonal=1)
                    new_sym = new_up + new_up.transpose(1, 2)
                    cur_e = torch.nn.functional.one_hot(new_sym, num_classes=de_mat).to(dtype=edges.dtype)
                    cur_probs = ref_probs
                    neural_refined_edges_cpu.append(cur_e.detach().cpu())
            # Move final tensors to CPU once before per-candidate RDKit decode &
            # posterior-guided repair to eliminate ~25,000 tiny CUDA syncs/spectrum.
            x_cpu = x.detach().cpu()
            edges_cpu = edges.detach().cpu()
            final_probs_cpu = final_probs.detach().cpu()
            nm_cpu = nm.detach().cpu()
            candidates = []
            selected_edges = []
            for index, n in enumerate(batch["n_per_sample"]):
                def acceptable(molecule):
                    if molecule is None or not matches_formula(molecule, formulas[index]):
                        return False
                    return (not args.require_connected
                            or len(Chem.GetMolFrags(molecule)) == 1)

                with rdBase.BlockLogs():
                    initial_mol, initial_diagnostic = graph_to_mol_with_diagnostics(
                        x_cpu[index, :n], edges_cpu[index, :n, :n], atom_types,
                        target_formula=formulas[index],
                    )
                mol, decode_diagnostic = initial_mol, initial_diagnostic
                chosen_edge = edges_cpu[index]
                attempts_used = 1
                repair_edits_tested = 0
                if not acceptable(mol) and neural_refined_edges_cpu:
                    for ref_edges_batch in neural_refined_edges_cpu:
                        ref_candidate = ref_edges_batch[index]
                        with rdBase.BlockLogs():
                            ref_mol, ref_diag = graph_to_mol_with_diagnostics(
                                x_cpu[index, :n], ref_candidate[:n, :n], atom_types,
                                target_formula=formulas[index],
                            )
                        if acceptable(ref_mol):
                            mol, decode_diagnostic, chosen_edge = ref_mol, ref_diag, ref_candidate
                            break
                        if mol is None and ref_mol is not None:
                            mol, decode_diagnostic, chosen_edge = ref_mol, ref_diag, ref_candidate
                if not acceptable(mol):
                    for attempt in range(1, args.final_step_attempts):
                        if final_attempt_uniforms_cpu is None:
                            alternative = sample_edges_from_distribution(
                                final_probs_cpu[index:index + 1], nm_cpu[index:index + 1]
                            )[0]
                        else:
                            alternative = _sample_edges_with_uniforms(
                                final_probs_cpu[index:index + 1],
                                nm_cpu[index:index + 1],
                                final_attempt_uniforms_cpu[index:index + 1, attempt],
                            )[0]
                        with rdBase.BlockLogs():
                            other_mol, other_diagnostic = graph_to_mol_with_diagnostics(
                                x_cpu[index, :n], alternative[:n, :n], atom_types,
                                target_formula=formulas[index],
                            )
                        attempts_used = attempt + 1
                        if acceptable(other_mol):
                            mol, decode_diagnostic, chosen_edge = other_mol, other_diagnostic, alternative
                            break
                        if mol is None and other_mol is not None:
                            mol, decode_diagnostic, chosen_edge = other_mol, other_diagnostic, alternative
                if args.kekulize_guided_repair and mol is None:
                    repaired, repaired_diagnostic, repaired_edges, kek_edits_tested = (
                        _repair_invalid_graph_for_formula(
                            x_cpu[index, :n], chosen_edge[:n, :n],
                            final_probs_cpu[index, :n, :n], atom_types, formulas[index],
                            args.require_connected,
                            decode_diagnostic=decode_diagnostic,
                        )
                    )
                    repair_edits_tested += kek_edits_tested
                    if acceptable(repaired) or (mol is None and repaired is not None):
                        mol = repaired
                        decode_diagnostic = repaired_diagnostic
                        chosen_edge = chosen_edge.clone()
                        chosen_edge[:n, :n] = repaired_edges
                if args.formula_guided_edge_repair and mol is not None and not acceptable(mol):
                    repaired, repaired_diagnostic, repaired_edges, formula_edits_tested = (
                        _repair_single_bond_for_formula(
                            x_cpu[index, :n], chosen_edge[:n, :n],
                            final_probs_cpu[index, :n, :n], atom_types, formulas[index],
                            args.require_connected,
                        )
                    )
                    repair_edits_tested += formula_edits_tested
                    if acceptable(repaired):
                        mol = repaired
                        decode_diagnostic = repaired_diagnostic
                        chosen_edge = chosen_edge.clone()
                        chosen_edge[:n, :n] = repaired_edges
                selected_edges.append(chosen_edge)
                generated_formula = molecule_formula(mol) if mol is not None else None
                formula_match = matches_formula(mol, formulas[index])
                raw_smiles = Chem.MolToSmiles(mol, canonical=True) if mol is not None else None
                connected = bool(mol is not None and len(Chem.GetMolFrags(mol)) == 1)
                accepted = raw_smiles if formula_match and (
                    not args.require_connected or connected) else None
                diagnostic_record = {
                    "stage": decode_diagnostic.get("stage"),
                    "error_type": decode_diagnostic.get("error_type"),
                    "error": decode_diagnostic.get("error"),
                    "n_atoms": decode_diagnostic.get("n_atoms"),
                    "bond_type_counts": decode_diagnostic.get("bond_type_counts"),
                    "asymmetric_pair_count": decode_diagnostic.get("asymmetric_pair_count"),
                    "self_loop_count": decode_diagnostic.get("self_loop_count"),
                    "inferred_aromatic_nh_indices": decode_diagnostic.get("inferred_aromatic_nh_indices", []),
                }
                if mol is None:
                    failure_key = (
                        f"{decode_diagnostic.get('stage', 'unknown')}:"
                        f"{decode_diagnostic.get('error_type') or 'unknown'}"
                    )
                    decode_failure_counts[failure_key] += 1
                    if detailed_failure_graphs < diagnostic_graph_limit:
                        diagnostic_record["atom_valences"] = decode_diagnostic.get("atom_valences")
                        diagnostic_record["sampled_edges"] = decode_diagnostic.get("sampled_edges")
                        detailed_failure_graphs += 1
                candidates.append({
                    "raw_smiles": raw_smiles,
                    "smiles": accepted,
                    "generated_formula": generated_formula,
                    "formula_match": bool(formula_match),
                    "connected": connected,
                    "decode_diagnostic": diagnostic_record,
                    "initial_raw_valid": initial_mol is not None,
                    "initial_formula_match": matches_formula(initial_mol, formulas[index]),
                    "initial_failure": (f"{initial_diagnostic.get('stage')}:"
                                        f"{initial_diagnostic.get('error_type') or 'unknown'}")
                    if initial_mol is None else None,
                    "final_step_attempts_used": attempts_used,
                    "formula_guided_edge_edits_tested": repair_edits_tested,
                    "graph": {
                        "atoms": [atom_types[int(value)] for value in x_cpu[index, :n].argmax(-1).tolist()],
                        "bonds": [
                            [i, j, int(bond)]
                            for i, row in enumerate(chosen_edge[:n, :n].argmax(-1).tolist())
                            for j, bond in enumerate(row) if j > i and bond != 0
                        ],
                    } if args.save_graphs else None,
                })

            off = ~torch.eye(x.shape[1], device=device, dtype=torch.bool)
            pairs = nm[:, :, None] & nm[:, None, :] & off
            chosen = torch.stack(selected_edges).to(device)
            fit = (chosen.float() * (final_probs + 1e-8).log()).sum(-1)
            fit = (fit * pairs).sum((1, 2)) / pairs.sum((1, 2)).clamp_min(1)
            raw_fit_values = fit.float().cpu()
            fit_values = (raw_fit_values - raw_fit_values.mean()) / raw_fit_values.std(unbiased=False).clamp_min(1e-6)

            # Save model-internal fragment evidence for each sampled graph. This
            # lets a later validation-only diagnostic test evidence-aware ranking
            # without reading references or regenerating the diffusion chains.
            fragment_graph = final.get("fragment_graph", {})
            edge_support = fragment_graph.get("edge_support")
            edge_evidence = fragment_graph.get("edge_evidence")
            bond_classes = chosen.argmax(-1)
            upper = torch.triu(
                torch.ones(nm.shape[1], nm.shape[1], dtype=torch.bool, device=device),
                diagonal=1,
            )
            valid_pairs = nm[:, :, None] & nm[:, None, :] & upper
            selected_bonds = (bond_classes > 0) & valid_pairs
            bond_counts = selected_bonds.sum((1, 2)).clamp_min(1)
            if edge_support is None:
                support_mean_values = torch.zeros(chosen.shape[0], device=device)
                support_coverage_values = torch.zeros_like(support_mean_values)
            else:
                support_values = edge_support.float().squeeze(-1).clamp_min(0)
                supported_bonds = selected_bonds & (support_values > 0)
                support_mean_values = (
                    (torch.log1p(support_values) * selected_bonds).sum((1, 2))
                    / bond_counts
                )
                support_coverage_values = (
                    supported_bonds.sum((1, 2)).float() / bond_counts
                )
            if edge_evidence is None:
                bond_type_logp_values = torch.zeros(chosen.shape[0], device=device)
            else:
                evidence_values = edge_evidence.float().clamp_min(0)
                selected_evidence = evidence_values.gather(
                    -1, bond_classes.unsqueeze(-1)
                ).squeeze(-1)
                total_bond_evidence = evidence_values[..., 1:].sum(-1)
                type_probability = selected_evidence / total_bond_evidence.clamp_min(1e-8)
                typed_bonds = selected_bonds
                if edge_support is not None:
                    typed_bonds = typed_bonds & (edge_support.squeeze(-1) > 0)
                typed_counts = typed_bonds.sum((1, 2)).clamp_min(1)
                bond_type_logp_values = (
                    torch.log(type_probability.clamp_min(1e-8)) * typed_bonds
                ).sum((1, 2)) / typed_counts
            support_mean_values = support_mean_values.float().cpu()
            support_coverage_values = support_coverage_values.float().cpu()
            bond_type_logp_values = bond_type_logp_values.float().cpu()

            # 排名只使用图生成拟合分数（及可选的采样共识频次）；参考结构随后仅进入评测。
            order = sorted(
                range(budget),
                key=lambda index: (
                    bool(candidates[index]["smiles"]),
                    bool(candidates[index]["raw_smiles"]),
                    float(fit_values[index]),
                ),
                reverse=True,
            )
            if args.rank_by_frequency:
                ik_counts: Counter = Counter()
                ik_best_index: dict[str, int] = {}
                for index in order:
                    smi = candidates[index]["smiles"]
                    inchikey = smiles_inchikey(smi)
                    if inchikey is not None:
                        ik_counts[inchikey] += 1
                        if inchikey not in ik_best_index:
                            ik_best_index[inchikey] = index
                ranked_iks = sorted(
                    ik_best_index.keys(),
                    key=lambda ik: (ik_counts[ik], float(fit_values[ik_best_index[ik]])),
                    reverse=True,
                )
                rows = []
                for ik in ranked_iks:
                    index = ik_best_index[ik]
                    candidate = candidates[index]
                    rows.append({
                        **candidate,
                        "ranking_score": float(fit_values[index]),
                        "raw_fit_score": float(raw_fit_values[index]),
                        "candidate_frequency": int(ik_counts[ik]),
                        "fragment_support_mean": float(support_mean_values[index]),
                        "fragment_support_coverage": float(support_coverage_values[index]),
                        "fragment_bond_type_logp": float(bond_type_logp_values[index]),
                    })
            else:
                seen_inchikeys, rows = set(), []
                for index in order:
                    candidate = candidates[index]
                    smi = candidate["smiles"]
                    inchikey = smiles_inchikey(smi)
                    if inchikey is not None and inchikey not in seen_inchikeys:
                        seen_inchikeys.add(inchikey)
                        rows.append({
                            **candidate,
                            "ranking_score": float(fit_values[index]),
                            "raw_fit_score": float(raw_fit_values[index]),
                            "fragment_support_mean": float(support_mean_values[index]),
                            "fragment_support_coverage": float(support_coverage_values[index]),
                            "fragment_bond_type_logp": float(bond_type_logp_values[index]),
                        })
            rows += [{
                "smiles": None,
                "raw_smiles": None,
                "generated_formula": None,
                "formula_match": False,
                "decode_diagnostic": None,
                "ranking_score": None,
            }] * (budget - len(rows))

            sampled_candidates = [
                {
                    "candidate_index": candidate_index,
                    "raw_smiles": candidate["raw_smiles"],
                    "accepted_smiles": candidate["smiles"],
                    "generated_formula": candidate["generated_formula"],
                    "target_formula": formulas[0],
                    "formula_match": candidate["formula_match"],
                    "ranking_score": float(fit_values[candidate_index]),
                    "raw_fit_score": float(raw_fit_values[candidate_index]),
                    "fragment_support_mean": float(support_mean_values[candidate_index]),
                    "fragment_support_coverage": float(support_coverage_values[candidate_index]),
                    "fragment_bond_type_logp": float(bond_type_logp_values[candidate_index]),
                    "decode_diagnostic": candidate["decode_diagnostic"],
                    "initial_raw_valid": candidate["initial_raw_valid"],
                    "initial_formula_match": candidate["initial_formula_match"],
                    "initial_failure": candidate["initial_failure"],
                    "final_step_attempts_used": candidate["final_step_attempts_used"],
                    "graph": candidate["graph"],
                }
                for candidate_index, candidate in enumerate(candidates)
            ]
            if device.type == "cuda":
                torch.cuda.synchronize()
            sample_elapsed = time.perf_counter() - sample_started
            progress_record = {
                "input_index": input_index,
                "formula": formulas[0],
                "reference": ref_smiles[0],
                "fragment_oracle_coverage": oracle_coverage,
                "ranked_candidates": rows,
                "sampled_candidates": sampled_candidates,
                "sample_inference_seconds": sample_elapsed,
                "detailed_failure_graphs_total": detailed_failure_graphs,
            }
            if trace_steps:
                progress_record["chain_trace"] = chain_trace
                chain_traces.append(chain_trace)
            with progress_path.open("ab") as progress_stream:
                progress_stream.write(
                    (json.dumps(progress_record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                )
                progress_stream.flush()
                os.fsync(progress_stream.fileno())
            progress_records.append(progress_record)
            inference_seconds_total += sample_elapsed

            reference, formula = ref_smiles[0], formulas[0]
            references.append(reference)
            target_formulas.append(formula)
            ranked_groups.append([row["smiles"] for row in rows])
            raw_candidate_groups.append(sorted(
                sampled_candidates, key=lambda row: float(row.get("ranking_score") or 0.0),
                reverse=True,
            ))
            for candidate in candidates:
                sampled_smiles.append(candidate["raw_smiles"])
                formula_matches.append(candidate["formula_match"])
                initial_valid_count += int(candidate["initial_raw_valid"])
                initial_formula_match_count += int(candidate["initial_formula_match"])
                if candidate["initial_failure"]:
                    initial_decode_failure_counts[candidate["initial_failure"]] += 1
            for candidate_index, row in enumerate(rows):
                smi = row["smiles"]
                results.append({
                    "id": input_index * budget + candidate_index,
                    "input_index": input_index,
                    "candidate_index": candidate_index,
                    "formula": formula,
                    "generated_formula": row["generated_formula"],
                    "formula_match": row["formula_match"],
                    "smiles": smi,
                    "raw_smiles": row["raw_smiles"],
                    "reference": reference,
                    "ranking_score": row["ranking_score"],
                })
    inference_seconds = inference_seconds_total / len(samples)
    top1_exact_match, topk_exact_match, candidate_exact_match = compute_group_exact_match_metrics(
        ranked_groups, references, workers=args.metric_workers,
        candidate_budget=budget,
    )

    validity, uniqueness = compute_validity_and_uniqueness(
        sampled_smiles, workers=args.metric_workers,
    )
    metrics = {
        "validity": validity,
        "uniqueness": uniqueness,
        "formula_match": sum(formula_matches) / max(len(formula_matches), 1),
        "sampled_candidate_count": len(sampled_smiles),
        "final_step_attempts_per_candidate": args.final_step_attempts,
        "initial_validity": initial_valid_count / max(len(sampled_smiles), 1),
        "initial_formula_match": initial_formula_match_count / max(len(sampled_smiles), 1),
        "initial_decode_failure_counts": dict(sorted(initial_decode_failure_counts.items())),
        "decode_failure_counts": dict(sorted(decode_failure_counts.items())),
        "detailed_failure_graphs_saved": detailed_failure_graphs,
        "exact_match": top1_exact_match,
        "top1_exact_match": top1_exact_match,
        "topk_exact_match": topk_exact_match,
        "candidate_exact_match": candidate_exact_match,
        "samples_per_input": budget,
    }

    from src.metrics.molecular_metrics import ranked_metrics, raw_generation_metrics
    metrics.update(ranked_metrics(
        ranked_groups, references, target_formulas, inference_seconds,
        show_progress=not args.no_progress,
        compute_mces=not args.skip_mces,
        workers=args.metric_workers,
    ))
    reference_count = sum(bool(reference) for reference in references)
    metrics["candidate_pool_oracle_accuracy"] = topk_exact_match
    metrics["candidate_pool_oracle_hits"] = (
        int(round(float(topk_exact_match) * reference_count))
        if topk_exact_match is not None else None
    )
    metrics["candidate_pool_oracle_budget"] = budget
    metrics.update(raw_generation_metrics(
        raw_candidate_groups, references, target_formulas,
        workers=args.metric_workers,
    ))
    if trace_steps:
        by_step = defaultdict(lambda: defaultdict(list))
        for trace in chain_traces:
            for row in trace:
                for key, value in row.items():
                    if key not in ("step", "reference_before", "reference_after", "after_edges", "reference_candidates"):
                        by_step[row["step"]][key].append(value)
        chain_summary = {
            "seed": int(cfg.general.seed),
            "spectra": len(chain_traces),
            "samples_per_input": budget,
            "steps": {
                str(step): {key: float(np.mean(values)) for key, values in by_step[step].items()}
                for step in sorted(trace_steps, reverse=True)
            },
        }
        chain_path = Path(str(output_path) + ".chain_summary.json")
        _atomic_write_json(chain_path, chain_summary)
        print(f"反向链统计已保存至 {chain_path}")
        if args.trace_reference_graphs:
            reference_summary = defaultdict(lambda: defaultdict(list))
            traced_spectra = 0
            for trace in chain_traces:
                for row in trace:
                    candidates = row.get("reference_candidates", [])
                    if candidates:
                        traced_spectra += 1
                    for candidate in candidates:
                        for stage in ("reference_before", "reference_after"):
                            for key, value in candidate.get(stage, {}).items():
                                reference_summary[(row["step"], stage)][key].append(value)
            reference_payload = {
                "seed": int(cfg.general.seed),
                "spectra_with_reference_mapping": traced_spectra // max(1, len(trace_steps)),
                "samples_per_input": budget,
                "traced_candidates_per_spectrum": args.trace_reference_candidates,
                "mapping": "best exact element-preserving atom permutation, capped at 100000",
                "steps": {
                    f"{step}_{stage}": {
                        key: float(np.mean(values))
                        for key, values in metrics.items()
                    }
                    for (step, stage), metrics in sorted(reference_summary.items(), reverse=True)
                },
            }
            reference_path = Path(str(output_path) + ".reference_graph_summary.json")
            _atomic_write_json(reference_path, reference_payload)
            print(f"逐步真实分子图对照已保存至 {reference_path}")
    condition_encoding_mode = (
        "legacy_repeated_candidate_batch"
        if args.legacy_condition_batch_encoding
        else "cached_single_condition_expanded"
    )
    _atomic_write_json(output_path, {
        "experiment": experiment_signature(cfg),
        "condition_encoding_mode": condition_encoding_mode,
        "sampling_protocol": {
            "seed": int(cfg.general.seed),
            "samples_per_input": int(budget),
            "final_step_attempts": int(args.final_step_attempts),
            "require_connected": bool(args.require_connected),
            "formula_guided_edge_repair": bool(args.formula_guided_edge_repair),
        "kekulize_guided_repair": bool(args.kekulize_guided_repair),
        "rank_by_frequency": bool(args.rank_by_frequency),
        "mid_temp": float(args.mid_temp),
        "mid_temp_min_t": float(args.mid_temp_min_t),
        "mid_temp_max_t": float(args.mid_temp_max_t),
        "final_low_temp_steps": int(args.final_low_temp_steps),
        "final_low_temp_min": float(args.final_low_temp_min),
        "neural_self_refine_steps": int(args.neural_self_refine_steps),
            "bond_presence_logit_bias": float(args.bond_presence_logit_bias),
            "common_random_numbers": bool(args.common_random_numbers),
            "condition_encoding_mode": condition_encoding_mode,
        },
        "task": "spectrum_conditioned_graph_diffusion_sampling",
        "ablation_mode": str(cfg.model.ablation),
        "fragment_oracle": ({
            "enabled": True,
            "protocol": "gold mappings and induced local graph; fragment prediction network bypassed; only positive local bond evidence is projected; labels are restricted to annotated coverage",
            "spectra": len(oracle_samples),
            "coverage": {
                key: int(sum(
                    int(record.get("fragment_oracle_coverage", {}).get(key, 0))
                    for record in progress_records
                ))
                for key in (
                    "annotated_peaks", "mapped_parent_atoms", "covered_parent_pairs",
                    "covered_positive_pairs", "covered_no_bond_pairs",
                    "projected_positive_pairs",
                )
            },
        } if oracle_samples is not None else {"enabled": False}),
        "seed": int(cfg.general.seed),
        "results": results,
        "metrics": metrics,
    })

    print("采样指标:", json.dumps(metrics, ensure_ascii=False))
    print(f"生成 {len(results)} 条结果，已保存至 {args.output}")
    print(f"逐谱图中间结果已保存至 {progress_path}")
    if output_lock is not None:
        output_lock.close()


if __name__ == "__main__":
    main()
