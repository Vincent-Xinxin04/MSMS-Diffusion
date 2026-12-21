"""Apply an explicitly weighted, ranking-only engineering score to saved molecular candidates.

This module does not generate, repair, add, or remove candidates. Feature weights
must be selected on validation data and recorded with the resulting output.

Supported engineering feature pillars:
1. Diffusion entropy & consensus: ``frequency``, ``log_freq`` (non-saturated log1p),
   ``base`` (raw_fit / ranking_score), ``fit_stability``, ``mbr_morgan`` (Minimum
   Bayes Risk pool centrality), ``neg_attempts``, ``neg_edits``.
2. In-silico spectrum matching: ``phys_frag`` (1-2 acyclic single-bond cleavage
   intensity-weighted peak explanation), ``nl_match`` (precursor neutral-loss SMARTS).
3. Chemical plausibility: ``neg_sa`` (-SA_Score), ``qed``, ``clean_pen`` (3/4-ring
   strain, spiro/bridgehead, and unstable heteroatom/allene motif penalties).
4. Fragment evidence: ``fragment_mean``, ``fragment_coverage``, ``fragment_bond_logp``.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_WEIGHTS = {
    "base": 1.0,
    "fragment_mean": 0.0,
    "fragment_coverage": 0.0,
    "fragment_bond_logp": 0.0,
    "frequency": 0.0,
    "log_freq": 0.0,
    "fit_stability": 0.0,
    "neg_attempts": 0.0,
    "neg_edits": 0.0,
    "mbr_morgan": 0.0,
    "neg_sa": 0.0,
    "qed": 0.0,
    "clean_pen": 0.0,
    "phys_frag": 0.0,
    "nl_match": 0.0,
}

_H_MASS = 1.007825
_RDKIT_CACHE: dict[str, Any] = {}


def _get_rdkit_tools() -> dict[str, Any]:
    if _RDKIT_CACHE:
        return _RDKIT_CACHE
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem, Descriptors, QED, RDConfig, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    sa_fn = None
    try:
        sa_dir = str(Path(RDConfig.RDContribDir) / "SA_Score")
        if sa_dir not in sys.path:
            sys.path.append(sa_dir)
        import sascorer  # type: ignore

        sa_fn = sascorer.calculateScore
    except Exception:
        sa_fn = None

    unstable_smarts = [
        p for p in (
            Chem.MolFromSmarts("[#8]-[#8]"),          # peroxide O-O
            Chem.MolFromSmarts("[#7]-[#7]-[#7]"),    # triazene N-N-N
            Chem.MolFromSmarts("[#6]=[#6]=[#6]"),    # allene C=C=C
            Chem.MolFromSmarts("[#8]-[#7]-[#8]"),    # O-N-O
            Chem.MolFromSmarts("[#7]-[#8]-[#7]"),    # N-O-N
            Chem.MolFromSmarts("[#16]-[#16]-[#16]"), # S-S-S
            Chem.MolFromSmarts("[#6]#[#6]-[#6]#[#6]"),
        )
        if p is not None
    ]
    nl_rules = [
        (mass, Chem.MolFromSmarts(smarts))
        for mass, smarts in (
            (18.0106, "[OX2H]"),                    # -H2O -> -OH
            (17.0265, "[NX3;H2,H1;!$(NC=O)]"),      # -NH3 -> amine
            (27.9949, "[CX3]=O"),                   # -CO  -> carbonyl
            (43.9898, "[CX3](=O)[OX2]"),            # -CO2 -> acid/ester
            (42.0106, "[CX3](=O)[CH3]"),            # -C2H2O -> acetyl
            (15.0235, "[CH3]"),                     # -CH3 -> methyl
            (35.9767, "[Cl]"),                      # -HCl -> Cl
            (27.0109, "[#6]#[#7]"),                 # -HCN -> nitrile
        )
    ]
    _RDKIT_CACHE.update({
        "Chem": Chem,
        "DataStructs": DataStructs,
        "AllChem": AllChem,
        "Descriptors": Descriptors,
        "QED": QED,
        "rdMolDescriptors": rdMolDescriptors,
        "sa_fn": sa_fn,
        "unstable_smarts": unstable_smarts,
        "nl_rules": [(m, p) for m, p in nl_rules if p is not None],
    })
    return _RDKIT_CACHE


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _percentiles(values: list[float | None]) -> np.ndarray:
    """Within-spectrum midrank percentile scores, giving tied values identical ranks."""
    valid = [(i, v) for i, v in enumerate(values) if v is not None]
    result = np.full(len(values), 0.5, dtype=np.float64)
    if not valid:
        return result
    array = np.asarray([v for _, v in valid], dtype=np.float64)
    n = len(array)
    if n == 1:
        result[valid[0][0]] = 0.5
        return result
    order = np.argsort(array, kind="mergesort")
    sorted_vals = array[order]
    ranks = np.empty(n, dtype=np.float64)
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_vals[end] == sorted_vals[start]:
            end += 1
        avg_rank = 0.5 * (start + end - 1) / (n - 1)
        ranks[order[start:end]] = avg_rank
        start = end
    for (index, _), rank in zip(valid, ranks):
        result[index] = rank
    return result


def _normalized_log_freq(freq_values: list[float | None]) -> np.ndarray:
    """Continuous log1p(freq) normalized to [0, 1] without rank-compressing strong consensus."""
    arr = np.asarray([math.log1p(max(v, 0.0)) if v is not None else 0.0 for v in freq_values], dtype=np.float64)
    hi = float(arr.max()) if arr.size else 0.0
    if hi <= 1e-12:
        return np.full(len(freq_values), 0.5, dtype=np.float64)
    return arr / hi


def _fast_frag_masses(mol: Any, tools: dict[str, Any]) -> np.ndarray:
    Chem = tools["Chem"]
    Descriptors = tools["Descriptors"]
    masses = {float(Descriptors.ExactMolWt(mol))}
    acyclic = [
        b.GetIdx() for b in mol.GetBonds()
        if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE
    ]
    for bidx in acyclic[:24]:
        try:
            fmol = Chem.FragmentOnBonds(mol, [bidx], addDummies=False)
            for frag in Chem.GetMolFrags(fmol, asMols=True, sanitizeFrags=False):
                masses.add(float(Descriptors.ExactMolWt(frag)))
        except Exception:
            pass
    if len(acyclic) >= 2:
        ab = acyclic[:12]
        for i in range(len(ab)):
            for j in range(i + 1, len(ab)):
                try:
                    fmol = Chem.FragmentOnBonds(mol, [ab[i], ab[j]], addDummies=False)
                    for frag in Chem.GetMolFrags(fmol, asMols=True, sanitizeFrags=False):
                        masses.add(float(Descriptors.ExactMolWt(frag)))
                except Exception:
                    pass
    return np.asarray(sorted(masses), dtype=np.float64)


def _phys_spec_features(
    mol: Any,
    peaks: list[tuple[float, float]],
    tools: dict[str, Any],
    need_frag: bool,
    need_nl: bool,
    tol: float = 0.025,
) -> tuple[float | None, float | None]:
    if not peaks:
        return None, None
    pf: float | None = None
    nl: float | None = None
    if need_frag:
        m_arr = _fast_frag_masses(mol, tools)
        tot_w = 0.0
        exp_w = 0.0
        for mz, inten in peaks:
            if inten <= 0.0 or mz <= 0.0:
                continue
            w = (inten ** 0.5) * (mz ** 0.5)
            tot_w += w
            matched = False
            for dh in (-1, 0, 1, 2):
                target = mz - dh * _H_MASS
                pos = int(np.searchsorted(m_arr, target))
                if (pos < len(m_arr) and abs(m_arr[pos] - target) <= tol) or (
                    pos > 0 and abs(m_arr[pos - 1] - target) <= tol
                ):
                    matched = True
                    break
            if matched:
                exp_w += w
        pf = exp_w / max(tot_w, 1e-8)
    if need_nl:
        mw_plus_h = float(tools["Descriptors"].ExactMolWt(mol)) + _H_MASS
        nl_score = 0.0
        nl_cnt = 0
        for nl_mass, pat in tools["nl_rules"]:
            target_mz = mw_plus_h - nl_mass
            if target_mz < 20.0:
                continue
            if any(abs(mz - target_mz) <= 0.03 and inten >= 0.05 for mz, inten in peaks):
                nl_cnt += 1
                nl_score += 1.0 if mol.HasSubstructMatch(pat) else -0.5
        nl = nl_score / max(nl_cnt, 1)
    return pf, nl


def score_group(
    candidates: list[dict[str, Any]],
    weights: dict[str, float],
    sampled_candidates: list[dict[str, Any]] | None = None,
    peaks: list[tuple[float, float]] | None = None,
) -> list[float]:
    """Score one spectrum's candidate rows using only inference-time fields."""
    smiles = [str(c.get("smiles") or "") for c in candidates]
    sampled = sampled_candidates or []

    sampled_counts = Counter(
        str(c.get("accepted_smiles") or c.get("smiles") or "")
        for c in sampled
        if (c.get("accepted_smiles") or c.get("smiles"))
    )
    fallback_counts = Counter(s for s in smiles if s)
    freq_values: list[float | None] = []
    for c, s in zip(candidates, smiles):
        if not s:
            freq_values.append(None)
            continue
        explicit_freq = _finite(c.get("candidate_frequency"))
        if explicit_freq is not None:
            freq_values.append(explicit_freq)
        elif sampled_counts:
            freq_values.append(float(sampled_counts.get(s, 0)))
        else:
            freq_values.append(float(fallback_counts.get(s, 0)))

    fit_groups: dict[str, list[float]] = {}
    source_draws = sampled if sampled else candidates
    for c in source_draws:
        s = str(c.get("accepted_smiles") or c.get("smiles") or "")
        v = _finite(c.get("raw_fit_score"))
        if s and v is not None:
            fit_groups.setdefault(s, []).append(v)
    stability: list[float | None] = []
    for c, s in zip(candidates, smiles):
        vals = fit_groups.get(s)
        if s and vals:
            stability.append(float(np.mean(vals) - np.std(vals)))
        else:
            stability.append(_finite(c.get("raw_fit_score")))

    base = [
        _finite(c.get("raw_fit_score")) if _finite(c.get("raw_fit_score")) is not None
        else _finite(c.get("ranking_score"))
        for c in candidates
    ]
    neg_attempts = [
        (-v if (v := _finite(c.get("final_step_attempts_used"))) is not None else None)
        for c in candidates
    ]
    neg_edits = [
        (-v if (v := _finite(c.get("formula_guided_edge_edits_tested"))) is not None else None)
        for c in candidates
    ]
    features: dict[str, np.ndarray] = {
        "base": _percentiles(base),
        "fragment_mean": _percentiles([_finite(c.get("fragment_support_mean")) for c in candidates]),
        "fragment_coverage": _percentiles([_finite(c.get("fragment_support_coverage")) for c in candidates]),
        "fragment_bond_logp": _percentiles([_finite(c.get("fragment_bond_type_logp")) for c in candidates]),
        "frequency": _percentiles(freq_values),
        "log_freq": _normalized_log_freq(freq_values),
        "fit_stability": _percentiles(stability),
        "neg_attempts": _percentiles(neg_attempts),
        "neg_edits": _percentiles(neg_edits),
    }

    need_mbr = weights.get("mbr_morgan", 0.0) != 0.0
    need_sa = weights.get("neg_sa", 0.0) != 0.0
    need_qed = weights.get("qed", 0.0) != 0.0
    need_clean = weights.get("clean_pen", 0.0) != 0.0
    need_frag = weights.get("phys_frag", 0.0) != 0.0
    need_nl = weights.get("nl_match", 0.0) != 0.0

    if any((need_mbr, need_sa, need_qed, need_clean, need_frag, need_nl)):
        tools = _get_rdkit_tools()
        Chem = tools["Chem"]
        mols = [Chem.MolFromSmiles(s) if s else None for s in smiles]
        k = len(candidates)

        if need_mbr:
            AllChem = tools["AllChem"]
            DataStructs = tools["DataStructs"]
            mfps = [
                AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None
                for m in mols
            ]
            f_arr = np.asarray([float(v or 1.0) for v in freq_values], dtype=np.float64)
            w_f = f_arr / max(float(f_arr.sum()), 1.0)
            mbr_vals: list[float | None] = []
            for i in range(k):
                if mfps[i] is None:
                    mbr_vals.append(None)
                else:
                    sims = [
                        DataStructs.TanimotoSimilarity(mfps[i], mfps[j]) if mfps[j] is not None else 0.0
                        for j in range(k)
                    ]
                    mbr_vals.append(float(np.dot(w_f, sims)))
            features["mbr_morgan"] = _percentiles(mbr_vals)

        if need_sa:
            sa_fn = tools["sa_fn"]
            sa_vals: list[float | None] = []
            for m in mols:
                if m is None or sa_fn is None:
                    sa_vals.append(None)
                else:
                    try:
                        val = sa_fn(m)
                        sa_vals.append(-float(val) if val is not None else None)
                    except Exception:
                        sa_vals.append(None)
            features["neg_sa"] = _percentiles(sa_vals)

        if need_qed:
            QED = tools["QED"]
            qed_vals: list[float | None] = []
            for m in mols:
                if m is None:
                    qed_vals.append(None)
                else:
                    try:
                        qed_vals.append(float(QED.qed(m)))
                    except Exception:
                        qed_vals.append(None)
            features["qed"] = _percentiles(qed_vals)

        if need_clean:
            rdMolDescriptors = tools["rdMolDescriptors"]
            unstable_smarts = tools["unstable_smarts"]
            clean_vals: list[float | None] = []
            for m in mols:
                if m is None:
                    clean_vals.append(None)
                else:
                    ri = m.GetRingInfo().AtomRings()
                    n3 = sum(1 for r in ri if len(r) == 3)
                    n4 = sum(1 for r in ri if len(r) == 4)
                    spiro = rdMolDescriptors.CalcNumSpiroAtoms(m)
                    bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(m)
                    unst = sum(len(m.GetSubstructMatches(p)) for p in unstable_smarts)
                    clean_vals.append(-(1.5 * n3 + 0.8 * n4 + 1.0 * spiro + 0.8 * bridge + 2.0 * unst))
            features["clean_pen"] = _percentiles(clean_vals)

        if need_frag or need_nl:
            norm_peaks: list[tuple[float, float]] = []
            if peaks:
                max_i = max((i for _, i in peaks), default=1.0) or 1.0
                norm_peaks = sorted(
                    [(m, i / max_i) for m, i in peaks if i > 0 and m > 0],
                    key=lambda x: -x[1],
                )[:48]
            pf_vals: list[float | None] = []
            nl_vals: list[float | None] = []
            for m in mols:
                if m is None or not norm_peaks:
                    pf_vals.append(None)
                    nl_vals.append(None)
                else:
                    pf, nl = _phys_spec_features(m, norm_peaks, tools, need_frag, need_nl)
                    pf_vals.append(pf)
                    nl_vals.append(nl)
            if need_frag:
                features["phys_frag"] = _percentiles(pf_vals)
            if need_nl:
                features["nl_match"] = _percentiles(nl_vals)

    return [
        float(sum(weights.get(name, 0.0) * values[i] for name, values in features.items()))
        for i in range(len(candidates))
    ]


def _load_peaks_list(inputs_path: Path | None) -> list[list[tuple[float, float]]]:
    if inputs_path is None:
        return []
    opener = gzip.open if str(inputs_path).endswith(".gz") else open
    out: list[list[tuple[float, float]]] = []
    with opener(inputs_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            peaks: list[tuple[float, float]] = []
            for p in rec.get("peaks") or []:
                if isinstance(p, dict):
                    peaks.append((float(p.get("mz", 0.0)), float(p.get("intensity", 0.0))))
                elif isinstance(p, (list, tuple)) and len(p) >= 2:
                    peaks.append((float(p[0]), float(p[1])))
            out.append(peaks)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True,
                        help="JSON object with normalized feature weights")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=None,
                        help="Optional inputs jsonl(.gz) with observed MS/MS peaks for phys_frag/nl_match")
    args = parser.parse_args()
    source = json.loads(args.source_output.read_text(encoding="utf-8"))
    weights = json.loads(args.weights.read_text(encoding="utf-8"))
    unknown = set(weights) - set(DEFAULT_WEIGHTS)
    if unknown:
        raise ValueError(f"unknown score features: {sorted(unknown)}")
    weights = {**DEFAULT_WEIGHTS, **{k: float(v) for k, v in weights.items()}}
    if not any(v != 0.0 for v in weights.values()):
        raise ValueError("at least one feature weight must be nonzero")
    budget = int(source.get("metrics", {}).get("samples_per_input", 0))
    results = source.get("results", [])
    progress_path = Path(str(args.source_output) + ".progress.jsonl")
    progress = [json.loads(line) for line in progress_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if budget < 1 or len(results) != budget * len(progress):
        raise ValueError("source output and progress candidate counts do not match")
    if [int(r.get("input_index", -1)) for r in progress] != list(range(len(progress))):
        raise ValueError("progress rows must be contiguous and ordered by input_index")

    peaks_by_idx = _load_peaks_list(args.inputs)
    reordered_results: list[dict[str, Any]] = []
    reordered_progress: list[dict[str, Any]] = []
    started = time.perf_counter()
    for input_index, record in enumerate(progress):
        group = results[input_index * budget:(input_index + 1) * budget]
        ranked = record.get("ranked_candidates", [])
        if len(group) != budget or len(ranked) != budget:
            raise ValueError(f"candidate budget mismatch at input {input_index}")
        if [row.get("smiles") for row in group] != [row.get("smiles") for row in ranked]:
            raise ValueError(f"candidate order mismatch at input {input_index}")
        merged_candidates = [{**g_row, **r_row} for g_row, r_row in zip(group, ranked)]
        scores = score_group(
            merged_candidates,
            weights,
            sampled_candidates=record.get("sampled_candidates"),
            peaks=peaks_by_idx[input_index] if input_index < len(peaks_by_idx) else None,
        )
        order = sorted(range(budget), key=lambda j: (not bool(group[j].get("smiles")), -scores[j], j))
        new_group = []
        new_ranked = []
        for new_rank, old_rank in enumerate(order):
            new_group.append({**group[old_rank], "original_candidate_rank": old_rank,
                              "candidate_index": new_rank,
                              "reranker_score": scores[old_rank]})
            new_ranked.append({**ranked[old_rank], "original_candidate_rank": old_rank,
                               "reranker_score": scores[old_rank]})
        reordered_results.extend(new_group)
        reordered_progress.append({**record, "ranked_candidates": new_ranked})
    elapsed = time.perf_counter() - started

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {**source, "ranking": {"type": "static_validation_weighted",
                                      "weights": weights,
                                      "seconds": elapsed},
               "results": reordered_results}
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(str(args.output) + ".progress.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in reordered_progress),
        encoding="utf-8")
    print(json.dumps({"output": str(args.output), "spectra": len(progress),
                      "candidate_budget": budget, "weights": weights,
                      "ranking_seconds": elapsed}, ensure_ascii=False))


if __name__ == "__main__":
    main()
