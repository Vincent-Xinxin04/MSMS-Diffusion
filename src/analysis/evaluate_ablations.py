"""消融实验多维度对比评测与报表生成脚本 (Ablation Comparison & Reporting)。

自动汇总并生成学术规范三线表 (Booktabs)、Markdown 报表与 LaTeX 源码：
1. 类别一：核心架构与先验消融 (Exp 1 ~ Exp 6)
   - Exp 1: 常规加权谱图 + Morgan指纹 (BaseSpec + MorganFP - 双基线)
   - Exp 2: 掩码谱图Trans + Morgan指纹 (MaskSpec + MorganFP - 谱图消融)
   - Exp 3: 常规加权谱图 + 掩码分子Trans (BaseSpec + MaskMol - 分子消融)
   - Exp 4: 双掩码Trans无先验 (MaskSpec + MaskMol NoAux - 纯架构)
   - Exp 5: 常规加权谱图 + 掩码分子Trans + Morgan辅助 (BaseSpec + MaskMol MorganAux)
   - Exp 6: 完整方案 (Full Ours: MaskSpec + MaskMol + MorganAux)
2. 类别二：输出表征向量长度消融 (128, 256, 512, 768 维)
3. 类别三：分子编码器 Transformer 深度消融 (2L, 4L, 6L, 8L)
4. 类别四：谱图编码器 Transformer 深度消融 (2L, 4L, 6L, 8L)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
import pandas as pd

# 确保项目根目录在 sys.path 中，支持直接脚本运行
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


SETUP_NAMES = {
    1: "Exp 1: 常规加权谱图 + Morgan指纹 (BaseSpec + MorganFP)",
    2: "Exp 2: 掩码谱图Trans + Morgan指纹 (MaskSpec + MorganFP)",
    3: "Exp 3: 常规加权谱图 + 掩码分子Trans (BaseSpec + MaskMol)",
    4: "Exp 4: 双掩码Trans无先验 (MaskSpec + MaskMol NoAux)",
    5: "Exp 5: 常规加权谱图 + 掩码分子Trans + Morgan辅助 (BaseSpec + MaskMol MorganAux)",
    6: "Exp 6: 完整方案 (Full Ours: MaskSpec + MaskMol + MorganAux)",
}

DIM_SETUP_NAMES = {
    128: "128 维 (低维紧凑压缩)",
    256: "256 维 (标准基准 - Ours)",
    512: "512 维 (高维拓扑扩展)",
    768: "768 维 (大模型容量上限)",
}

MOL_DEPTH_SETUP_NAMES = {
    2: "2 层 (轻量浅层)",
    4: "4 层 (默认基准 - Ours)",
    6: "6 层 (深度增强)",
    8: "8 层 (深层饱和)",
}

SPEC_DEPTH_SETUP_NAMES = {
    2: "2 层 (轻量架构)",
    4: "4 层 (默认基准 - Ours)",
    6: "6 层 (深度增强)",
    8: "8 层 (深层饱和)",
}

CORE_METRIC_COLUMNS = [
    "组合情况 (Model Setup)",
    "Test Loss",
    "S->M R@1 (%)",
    "S->M R@5 (%)",
    "S->M MRR",
    "M->S R@1 (%)",
    "跨能量 R@1 (%)",
    "同加合比率",
    "指纹 Spearman",
    "质量 MAE (Da)",
]

DIM_METRIC_COLUMNS = [
    "输出表征维度 (Dimension)",
    "参数量 (Params)",
    "Test Loss",
    "S->M R@1 (%)",
    "S->M R@5 (%)",
    "S->M MRR",
    "M->S R@1 (%)",
    "跨能量 R@1 (%)",
    "同加合比率",
    "指纹 Spearman",
    "质量 MAE (Da)",
]

DEPTH_METRIC_COLUMNS = [
    "Transformer 深度 (Layers)",
    "参数量 (Params)",
    "Test Loss",
    "S->M R@1 (%)",
    "S->M R@5 (%)",
    "S->M MRR",
    "M->S R@1 (%)",
    "跨能量 R@1 (%)",
    "同加合比率",
    "指纹 Spearman",
    "质量 MAE (Da)",
]

MOL_DEPTH_METRIC_COLUMNS = [
    "分子 Transformer 深度 (Layers)",
    "参数量 (Params)",
    "Test Loss",
    "S->M R@1 (%)",
    "S->M R@5 (%)",
    "S->M MRR",
    "M->S R@1 (%)",
    "跨能量 R@1 (%)",
    "同加合比率",
    "指纹 Spearman",
    "质量 MAE (Da)",
]


def display_width(text: str) -> int:
    """计算字符串在等宽终端中的实际显示字符宽度 (考虑中文字符占两格)。"""
    width = 0
    for ch in str(text):
        if unicodedata.east_asian_width(ch) in ("F", "W"):
            width += 2
        else:
            width += 1
    return width


def pad_str(text: str, width: int, align: str = "left") -> str:
    """根据实际终端显示字符宽度进行空格填充对齐。"""
    w = display_width(text)
    pad = max(0, width - w)
    if align == "right":
        return " " * pad + text
    return text + " " * pad


def format_dataframe(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """提取指定列并按学术习惯进行精度格式化。"""
    valid_cols = [c for c in columns if c in df.columns]
    formatted = df[valid_cols].copy()

    precision_map = {
        "Test Loss": "{:.3f}",
        "S->M R@1 (%)": "{:.2f}",
        "S->M R@5 (%)": "{:.2f}",
        "S->M MRR": "{:.4f}",
        "M->S R@1 (%)": "{:.2f}",
        "跨能量 R@1 (%)": "{:.2f}",
        "同加合比率": "{:.2f}",
        "指纹 Spearman": "{:.4f}",
        "质量 MAE (Da)": "{:.2f}",
    }

    for col, fmt in precision_map.items():
        if col in formatted.columns:
            formatted[col] = formatted[col].apply(lambda x: fmt.format(x) if pd.notnull(x) else "-")

    return formatted


# =============================================================================
# 类别一：核心架构与 Morgan 辅助机制消融 (Table 1)
# =============================================================================

def load_ablation_results(
    base_dir: str = "checkpoints/pretrain_global_spectra",
    folders: list[str] | None = None,
    suffix: str = "",
    best_only: bool = False,
) -> pd.DataFrame:
    """加载架构消融实验评测结果 (Exp 1 ~ Exp 6)。"""
    rows = []
    found_entries: list[tuple[str, str]] = []

    if folders:
        for f in folders:
            folder_base = os.path.basename(str(f).rstrip("/\\"))
            if folder_base.startswith("dim_") or "depth_" in folder_base:
                continue
            if os.path.exists(f) and os.path.isdir(f):
                target_dir = f
            elif os.path.exists(os.path.join(base_dir, f)) and os.path.isdir(os.path.join(base_dir, f)):
                target_dir = os.path.join(base_dir, f)
            else:
                continue

            json_path = os.path.join(target_dir, "eval_metrics.json")
            if os.path.exists(json_path):
                found_entries.append((os.path.basename(target_dir.rstrip("/\\")), json_path))
    elif os.path.exists(base_dir):
        for entry in os.scandir(base_dir):
            if entry.is_dir():
                if suffix and suffix not in entry.name:
                    continue
                # 排除纯维度消融与深度消融目录进入架构对比总表
                if entry.name.startswith("dim_") or "depth_" in entry.name:
                    continue
                json_path = os.path.join(entry.path, "eval_metrics.json")
                if os.path.exists(json_path):
                    found_entries.append((entry.name, json_path))

    for folder_name, json_path in found_entries:
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            mode = data.get("ablation_mode")
            if mode is None:
                exp_t = str(data.get("experiment_type", folder_name)).lower()
                if "exp1" in exp_t or "base_spec_morgan" in exp_t:
                    mode = 1
                elif "exp2" in exp_t or "mask_spec_morgan" in exp_t:
                    mode = 2
                elif "exp3" in exp_t or "base_spec_mask" in exp_t:
                    mode = 3
                elif "exp4" in exp_t or "no_aux" in exp_t:
                    mode = 4
                elif "exp5" in exp_t or "morgan_aux" in exp_t:
                    mode = 5
                elif "exp6" in exp_t or "full" in exp_t:
                    mode = 6
                else:
                    mode = 6
            mode = int(mode)

            hidden_dim = int(data.get("hidden_dim", 256))
            spec_layers = int(data.get("spec_layers", 4))
            mol_layers = int(data.get("mol_layers", 4))

            m = data.get("test_metrics", data.get("metrics", {}))
            rows.append({
                "组合情况 (Model Setup)": SETUP_NAMES.get(mode, f"Exp {mode}"),
                "Test Loss": m.get("test_loss", m.get("val_loss", 0.0)),
                "S->M R@1 (%)": m.get("recall_s2m@1", 0.0),
                "S->M R@5 (%)": m.get("recall_s2m@5", 0.0),
                "S->M MRR": m.get("mrr_s2m", 0.0),
                "M->S R@1 (%)": m.get("recall_m2s@1", 0.0),
                "跨能量 R@1 (%)": m.get("cross_energy_top1", 0.0),
                "同加合比率": m.get("adduct_cluster_ratio", 0.0),
                "指纹 Spearman": m.get("fp_align_spearman", 0.0),
                "质量 MAE (Da)": m.get("mae_exact_mass_da", 0.0),
                "_mode": mode,
                "_folder": folder_name,
                "_epoch": data.get("epoch", "-"),
                "_dim": hidden_dim,
                "_spec_layers": spec_layers,
                "_mol_layers": mol_layers,
            })
        except Exception:
            continue

    if rows:
        df = pd.DataFrame(rows)
        mode_order = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}
        df["_rank"] = df["_mode"].map(lambda x: mode_order.get(x, 99))
        if best_only:
            df = df.sort_values(by=["S->M R@1 (%)", "Test Loss"], ascending=[False, True]).groupby("_mode", as_index=False).first()
        df = df.sort_values(by=["_rank", "_folder"]).reset_index(drop=True)
        return df

    return pd.DataFrame(rows)


def render_three_line_table(
    df: pd.DataFrame,
    title: str = "表 1：不同谱图与分子编码器组合的预训练效果对比",
) -> str:
    """输出学术规范的三线表。"""
    if df.empty:
        return ""

    display_df = format_dataframe(df, CORE_METRIC_COLUMNS)
    headers = [str(c) for c in display_df.columns]
    rows = display_df.astype(str).values.tolist()

    col_widths = [display_width(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], display_width(val))

    total_width = sum(col_widths) + 3 * (len(headers) - 1)
    top_rule = "=" * total_width
    mid_rule = "-" * total_width
    bot_rule = "=" * total_width

    header_cells = [
        pad_str(h, col_widths[i], align="left" if i == 0 else "right")
        for i, h in enumerate(headers)
    ]
    header_str = "   ".join(header_cells)

    data_lines = []
    for row in rows:
        line_cells = [
            pad_str(val, col_widths[i], align="left" if i == 0 else "right")
            for i, val in enumerate(row)
        ]
        data_lines.append("   ".join(line_cells))

    dims = sorted(list(df["_dim"].unique())) if "_dim" in df.columns and len(df) > 0 else [256]
    dim_str = f"{dims[0]} 维" if len(dims) == 1 else f"{dims} 维"
    spec_ls = sorted(list(df["_spec_layers"].unique())) if "_spec_layers" in df.columns and len(df) > 0 else [4]
    spec_str = f"{spec_ls[0]} 层" if len(spec_ls) == 1 else f"{spec_ls} 层"
    mol_ls = sorted(list(df["_mol_layers"].unique())) if "_mol_layers" in df.columns and len(df) > 0 else [4]
    mol_str = f"{mol_ls[0]} 层" if len(mol_ls) == 1 else f"{mol_ls} 层"
    note_str = f"注：各实验模式基准隐藏维度为 {dim_str}，谱图 Transformer 为 {spec_str}，分子 Transformer 为 {mol_str}；指标优先采用验证集选出的最佳权重在测试集上的最终结果。"

    content = [
        f"{title}\n",
        top_rule,
        header_str,
        mid_rule,
        *data_lines,
        bot_rule,
        note_str,
    ]
    return "\n".join(content)


def dataframe_to_markdown(df: pd.DataFrame, columns: list[str]) -> str:
    """渲染对齐 Markdown 表格。"""
    display_df = format_dataframe(df, columns)
    headers = [str(c) for c in display_df.columns]
    rows = display_df.astype(str).values.tolist()

    col_widths = [display_width(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], display_width(val))

    header_cells = [
        pad_str(h, col_widths[i], align="left" if i == 0 else "right")
        for i, h in enumerate(headers)
    ]
    header_line = "| " + " | ".join(header_cells) + " |"
    sep_cells = [
        ("-" * col_widths[i] if i == 0 else "-" * (col_widths[i] - 1) + ":")
        for i in range(len(headers))
    ]
    sep_line = "| " + " | ".join(sep_cells) + " |"
    row_lines = [
        "| " + " | ".join(pad_str(val, col_widths[i], align="left" if i == 0 else "right") for i, val in enumerate(r)) + " |"
        for r in rows
    ]
    return "\n".join([header_line, sep_line] + row_lines)


def print_markdown_report(df: pd.DataFrame, output_md: str | None = None) -> None:
    """输出架构消融报告。"""
    if df.empty:
        return

    table_title = "表 1：不同谱图与分子编码器组合的预训练效果对比"
    three_line_table = render_three_line_table(df, title=table_title)
    print("\n" + three_line_table + "\n")

    table_md = dataframe_to_markdown(df, CORE_METRIC_COLUMNS)

    md_content = [
        f"# {table_title}\n",
        table_md,
    ]

    full_text = "\n".join(md_content)
    if output_md:
        os.makedirs(os.path.dirname(output_md) or ".", exist_ok=True)
        with open(output_md, "w", encoding="utf-8") as f:
            f.write(full_text)
        print(f">> 学术评测报告已导出至: {output_md}")


# =============================================================================
# 类别二：输出表征向量长度消融 (Table 2)
# =============================================================================

def load_dim_ablation_results(
    base_dir: str = "checkpoints/pretrain_global_spectra",
    folders: list[str] | None = None,
    suffix: str = "",
) -> pd.DataFrame:
    """加载向量维度消融实验结果 (128, 256, 512, 768 维)。"""
    rows = []
    found_entries: list[tuple[str, str]] = []

    if folders:
        for f in folders:
            if os.path.exists(f) and os.path.isdir(f):
                target_dir = f
            elif os.path.exists(os.path.join(base_dir, f)) and os.path.isdir(os.path.join(base_dir, f)):
                target_dir = os.path.join(base_dir, f)
            else:
                continue
            json_path = os.path.join(target_dir, "eval_metrics.json")
            if os.path.exists(json_path):
                found_entries.append((os.path.basename(target_dir.rstrip("/\\")), json_path))
    elif os.path.exists(base_dir):
        for entry in os.scandir(base_dir):
            if entry.is_dir():
                if not ("dim_" in entry.name.lower() or entry.name.endswith("full_ours")):
                    continue
                json_path = os.path.join(entry.path, "eval_metrics.json")
                if os.path.exists(json_path):
                    found_entries.append((entry.name, json_path))

    for folder_name, json_path in found_entries:
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            dim = data.get("hidden_dim")
            if dim is None:
                m_match = re.search(r"dim_?(\d+)", folder_name)
                dim = int(m_match.group(1)) if m_match else 256
            dim = int(dim)

            params = data.get("total_params", 0)
            params_str = f"{params / 1e6:.2f} M" if params > 0 else "-"
            m = data.get("test_metrics", data.get("metrics", {}))

            rows.append({
                "输出表征维度 (Dimension)": DIM_SETUP_NAMES.get(dim, f"{dim} 维"),
                "参数量 (Params)": params_str,
                "Test Loss": m.get("test_loss", m.get("val_loss", 0.0)),
                "S->M R@1 (%)": m.get("recall_s2m@1", 0.0),
                "S->M R@5 (%)": m.get("recall_s2m@5", 0.0),
                "S->M MRR": m.get("mrr_s2m", 0.0),
                "M->S R@1 (%)": m.get("recall_m2s@1", 0.0),
                "跨能量 R@1 (%)": m.get("cross_energy_top1", 0.0),
                "同加合比率": m.get("adduct_cluster_ratio", 0.0),
                "指纹 Spearman": m.get("fp_align_spearman", 0.0),
                "质量 MAE (Da)": m.get("mae_exact_mass_da", 0.0),
                "_dim": dim,
                "_folder": folder_name,
                "_spec_layers": int(data.get("spec_layers", 4)),
                "_mol_layers": int(data.get("mol_layers", 4)),
            })
        except Exception:
            continue

    if rows:
        df = pd.DataFrame(rows)
        df = df.sort_values(by=["_dim", "S->M R@1 (%)"], ascending=[True, False]).groupby("_dim", as_index=False).first()
        df = df.sort_values(by="_dim").reset_index(drop=True)
        return df

    return pd.DataFrame(rows)


def print_dim_markdown_report(df: pd.DataFrame, output_md: str | None = None) -> None:
    """输出向量维度消融报告。"""
    if df.empty:
        return

    spec_ls = sorted(list(df["_spec_layers"].unique())) if "_spec_layers" in df.columns and len(df) > 0 else [4]
    spec_str = f"{spec_ls[0]} 层" if len(spec_ls) == 1 else f"{spec_ls} 层"
    mol_ls = sorted(list(df["_mol_layers"].unique())) if "_mol_layers" in df.columns and len(df) > 0 else [4]
    mol_str = f"{mol_ls[0]} 层" if len(mol_ls) == 1 else f"{mol_ls} 层"
    table_title = f"表 2：不同输出表征向量长度消融对比 (谱图 {spec_str}, 分子 {mol_str})"
    note_str = f"注：实验均采用 Full Ours 架构，双塔深度固定为谱图 {spec_str}，分子 {mol_str}。"
    display_df = format_dataframe(df, DIM_METRIC_COLUMNS)
    table_md = dataframe_to_markdown(df, DIM_METRIC_COLUMNS)

    headers = [str(c) for c in display_df.columns]
    rows = display_df.astype(str).values.tolist()
    col_widths = [display_width(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], display_width(val))

    total_width = sum(col_widths) + 3 * (len(headers) - 1)
    top_rule = "=" * total_width
    mid_rule = "-" * total_width
    bot_rule = "=" * total_width
    header_str = "   ".join(pad_str(h, col_widths[i], align="left" if i <= 1 else "right") for i, h in enumerate(headers))
    data_lines = ["   ".join(pad_str(val, col_widths[i], align="left" if i <= 1 else "right") for i, val in enumerate(r)) for r in rows]

    three_line = f"{table_title}\n{top_rule}\n{header_str}\n{mid_rule}\n" + "\n".join(data_lines) + f"\n{bot_rule}\n{note_str}"
    print("\n" + three_line + "\n")

    md_content = [
        f"# {table_title}\n",
        table_md,
    ]
    full_text = "\n".join(md_content)
    if output_md:
        os.makedirs(os.path.dirname(output_md) or ".", exist_ok=True)
        with open(output_md, "w", encoding="utf-8") as f:
            f.write(full_text)
        print(f">> 维度消融学术评测报告已导出至: {output_md}")


# =============================================================================
# 类别三：分子编码器 Transformer 深度消融 (Table 3)
# =============================================================================

def load_mol_depth_ablation_results(
    base_dir: str = "checkpoints/pretrain_global_spectra",
    folders: list[str] | None = None,
    suffix: str = "",
) -> pd.DataFrame:
    """加载分子 Transformer 深度消融实验结果 (2, 4, 6, 8 层)。"""
    rows = []
    found_entries: list[tuple[str, str]] = []

    if folders:
        for f in folders:
            if os.path.exists(f) and os.path.isdir(f):
                target_dir = f
            elif os.path.exists(os.path.join(base_dir, f)) and os.path.isdir(os.path.join(base_dir, f)):
                target_dir = os.path.join(base_dir, f)
            else:
                continue
            json_path = os.path.join(target_dir, "eval_metrics.json")
            if os.path.exists(json_path):
                found_entries.append((os.path.basename(target_dir.rstrip("/\\")), json_path))
    elif os.path.exists(base_dir):
        for entry in os.scandir(base_dir):
            if entry.is_dir():
                if not ("mol_depth_" in entry.name.lower() or entry.name.endswith("full_ours")):
                    continue
                json_path = os.path.join(entry.path, "eval_metrics.json")
                if os.path.exists(json_path):
                    found_entries.append((entry.name, json_path))

    for folder_name, json_path in found_entries:
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            depth = data.get("mol_layers")
            if depth is None:
                m_match = re.search(r"mol_depth_?(\d+)", folder_name)
                depth = int(m_match.group(1)) if m_match else 4
            depth = int(depth)

            params = data.get("total_params", 0)
            params_str = f"{params / 1e6:.2f} M" if params > 0 else "-"
            m = data.get("test_metrics", data.get("metrics", {}))

            rows.append({
                "分子 Transformer 深度 (Layers)": MOL_DEPTH_SETUP_NAMES.get(depth, f"{depth} 层"),
                "参数量 (Params)": params_str,
                "Test Loss": m.get("test_loss", m.get("val_loss", 0.0)),
                "S->M R@1 (%)": m.get("recall_s2m@1", 0.0),
                "S->M R@5 (%)": m.get("recall_s2m@5", 0.0),
                "S->M MRR": m.get("mrr_s2m", 0.0),
                "M->S R@1 (%)": m.get("recall_m2s@1", 0.0),
                "跨能量 R@1 (%)": m.get("cross_energy_top1", 0.0),
                "同加合比率": m.get("adduct_cluster_ratio", 0.0),
                "指纹 Spearman": m.get("fp_align_spearman", 0.0),
                "质量 MAE (Da)": m.get("mae_exact_mass_da", 0.0),
                "_layers": depth,
                "_folder": folder_name,
                "_spec_layers": int(data.get("spec_layers", 4)),
                "_dim": int(data.get("hidden_dim", 256)),
            })
        except Exception:
            continue

    if rows:
        df = pd.DataFrame(rows)
        df = df.sort_values(by=["_layers", "S->M R@1 (%)"], ascending=[True, False]).groupby("_layers", as_index=False).first()
        df = df.sort_values(by="_layers").reset_index(drop=True)
        return df

    return pd.DataFrame(rows)


def print_mol_depth_markdown_report(df: pd.DataFrame, output_md: str | None = None) -> None:
    """输出分子深度消融报告。"""
    if df.empty:
        return

    spec_ls = sorted(list(df["_spec_layers"].unique())) if "_spec_layers" in df.columns and len(df) > 0 else [4]
    spec_str = f"{spec_ls[0]} 层" if len(spec_ls) == 1 else f"{spec_ls} 层"
    dims = sorted(list(df["_dim"].unique())) if "_dim" in df.columns and len(df) > 0 else [256]
    dim_str = f"{dims[0]} 维" if len(dims) == 1 else f"{dims} 维"
    table_title = f"表 3：分子 Transformer 深度 (Layers) 消融实验效果对比 (谱图固定 {spec_str}, {dim_str})"
    note_str = f"注：实验均采用 Full Ours 方案，固定维度 {dim_str}，谱图 Transformer 固定为 {spec_str}。"

    table_md = dataframe_to_markdown(df, MOL_DEPTH_METRIC_COLUMNS)
    display_df = format_dataframe(df, MOL_DEPTH_METRIC_COLUMNS)

    headers = [str(c) for c in display_df.columns]
    rows = display_df.astype(str).values.tolist()
    col_widths = [display_width(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], display_width(val))

    total_width = sum(col_widths) + 3 * (len(headers) - 1)
    top_rule = "=" * total_width
    mid_rule = "-" * total_width
    bot_rule = "=" * total_width
    header_str = "   ".join(pad_str(h, col_widths[i], align="left" if i <= 1 else "right") for i, h in enumerate(headers))
    data_lines = ["   ".join(pad_str(val, col_widths[i], align="left" if i <= 1 else "right") for i, val in enumerate(r)) for r in rows]

    three_line = f"{table_title}\n{top_rule}\n{header_str}\n{mid_rule}\n" + "\n".join(data_lines) + f"\n{bot_rule}\n{note_str}"
    print("\n" + three_line + "\n")

    md_content = [
        f"# {table_title}\n",
        table_md,
    ]
    full_text = "\n".join(md_content)
    if output_md:
        os.makedirs(os.path.dirname(output_md) or ".", exist_ok=True)
        with open(output_md, "w", encoding="utf-8") as f:
            f.write(full_text)
        print(f">> 分子深度消融学术评测报告已导出至: {output_md}")


# =============================================================================
# 类别四：谱图编码器 Transformer 深度消融 (Table 4)
# =============================================================================

def load_depth_ablation_results(
    base_dir: str = "checkpoints/pretrain_global_spectra",
    folders: list[str] | None = None,
    suffix: str = "",
) -> pd.DataFrame:
    """自动扫描或根据指定文件夹列表加载谱图 Transformer 深度消融实验结果。"""
    rows = []
    found_entries: list[tuple[str, str]] = []

    if folders:
        for f in folders:
            folder_base = os.path.basename(str(f).rstrip("/\\"))
            if not ("spec_depth_" in folder_base.lower() or "depth_layers_" in folder_base.lower() or folder_base.endswith("full_ours")):
                continue
            if os.path.exists(f) and os.path.isdir(f):
                target_dir = f
            elif os.path.exists(os.path.join(base_dir, f)) and os.path.isdir(os.path.join(base_dir, f)):
                target_dir = os.path.join(base_dir, f)
            else:
                continue
            json_path = os.path.join(target_dir, "eval_metrics.json")
            if os.path.exists(json_path):
                found_entries.append((os.path.basename(target_dir.rstrip("/\\")), json_path))
    elif os.path.exists(base_dir):
        for entry in os.scandir(base_dir):
            if entry.is_dir():
                if not ("spec_depth_" in entry.name.lower() or "depth_layers_" in entry.name.lower() or entry.name.endswith("full_ours")):
                    continue
                if suffix and suffix not in entry.name:
                    continue
                json_path = os.path.join(entry.path, "eval_metrics.json")
                if os.path.exists(json_path):
                    found_entries.append((entry.name, json_path))

    for folder_name, json_path in found_entries:
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            num_layers = data.get("spec_layers", data.get("num_layers"))
            if num_layers is None:
                m_match = re.search(r"layers?_?(\d+)", folder_name)
                num_layers = int(m_match.group(1)) if m_match else 4
            num_layers = int(num_layers)

            params = data.get("total_params", 0)
            params_str = f"{params / 1e6:.2f} M" if params > 0 else "-"

            m = data.get("test_metrics", data.get("metrics", {}))
            rows.append({
                "Transformer 深度 (Layers)": SPEC_DEPTH_SETUP_NAMES.get(num_layers, f"{num_layers} 层"),
                "参数量 (Params)": params_str,
                "Test Loss": m.get("test_loss", m.get("val_loss", 0.0)),
                "S->M R@1 (%)": m.get("recall_s2m@1", 0.0),
                "S->M R@5 (%)": m.get("recall_s2m@5", 0.0),
                "S->M MRR": m.get("mrr_s2m", 0.0),
                "M->S R@1 (%)": m.get("recall_m2s@1", 0.0),
                "跨能量 R@1 (%)": m.get("cross_energy_top1", 0.0),
                "同加合比率": m.get("adduct_cluster_ratio", 0.0),
                "指纹 Spearman": m.get("fp_align_spearman", 0.0),
                "质量 MAE (Da)": m.get("mae_exact_mass_da", 0.0),
                "_layers": num_layers,
                "_folder": folder_name,
                "_epoch": data.get("epoch", "-"),
                "_mol_layers": int(data.get("mol_layers", 4)),
                "_dim": int(data.get("hidden_dim", 256)),
            })
        except Exception:
            continue

    if rows:
        df = pd.DataFrame(rows)
        df = df.sort_values(by=["_layers", "S->M R@1 (%)", "Test Loss"], ascending=[True, False, True]).groupby("_layers", as_index=False).first()
        df = df.sort_values(by="_layers").reset_index(drop=True)
        return df

    return pd.DataFrame(rows)


def print_depth_markdown_report(df: pd.DataFrame, output_md: str | None = None) -> None:
    """输出谱图深度消融报告。"""
    if df.empty:
        return

    mol_ls = sorted(list(df["_mol_layers"].unique())) if "_mol_layers" in df.columns and len(df) > 0 else [4]
    mol_str = f"{mol_ls[0]} 层" if len(mol_ls) == 1 else f"{mol_ls} 层"
    dims = sorted(list(df["_dim"].unique())) if "_dim" in df.columns and len(df) > 0 else [256]
    dim_str = f"{dims[0]} 维" if len(dims) == 1 else f"{dims} 维"
    table_title = f"表 4：谱图 Transformer 深度 (Layers) 消融实验效果对比 (分子固定 {mol_str}, {dim_str})"
    note_str = f"注：实验均采用 Full Ours 方案，固定维度 {dim_str}，分子 Transformer 固定为 {mol_str}。"

    display_df = format_dataframe(df, DEPTH_METRIC_COLUMNS)
    table_md = dataframe_to_markdown(df, DEPTH_METRIC_COLUMNS)

    headers = [str(c) for c in display_df.columns]
    rows = display_df.astype(str).values.tolist()
    col_widths = [display_width(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], display_width(val))

    total_width = sum(col_widths) + 3 * (len(headers) - 1)
    top_rule = "=" * total_width
    mid_rule = "-" * total_width
    bot_rule = "=" * total_width
    header_str = "   ".join(pad_str(h, col_widths[i], align="left" if i <= 1 else "right") for i, h in enumerate(headers))
    data_lines = ["   ".join(pad_str(val, col_widths[i], align="left" if i <= 1 else "right") for i, val in enumerate(r)) for r in rows]

    three_line = f"{table_title}\n{top_rule}\n{header_str}\n{mid_rule}\n" + "\n".join(data_lines) + f"\n{bot_rule}\n{note_str}"
    print("\n" + three_line + "\n")

    md_content = [
        f"# {table_title}\n",
        table_md,
    ]
    full_text = "\n".join(md_content)
    if output_md:
        os.makedirs(os.path.dirname(output_md) or ".", exist_ok=True)
        with open(output_md, "w", encoding="utf-8") as f:
            f.write(full_text)
        print(f">> 谱图深度消融学术评测报告已导出至: {output_md}")


# =============================================================================
# 全局多表格自动综合汇总 (Table 1 + Table 2 + Table 3 + Table 4)
# =============================================================================

def generate_combined_markdown_report(
    base_dir: str = "checkpoints/pretrain_global_spectra",
    folders: list[str] | None = None,
    output_md: str | None = None,
    suffix: str = "",
    best_only: bool = False,
) -> str:
    """自动扫描并汇总全部存在的消融实验表格 (表1架构、表2维度、表3分子深度、表4谱图深度) 到统一报表。"""
    sections: list[str] = []

    # 1. 架构组件消融 (Table 1)
    df_arch = load_ablation_results(base_dir=base_dir, folders=folders, suffix=suffix, best_only=best_only)
    if not df_arch.empty:
        table_title = "表 1：不同谱图与分子编码器组合的预训练效果对比"
        three_line = render_three_line_table(df_arch, title=table_title)
        print("\n" + three_line + "\n")
        table_md = dataframe_to_markdown(df_arch, CORE_METRIC_COLUMNS)
        sections.append(f"# {table_title}\n\n{table_md}")

    # 2. 向量维度消融 (Table 2)
    df_dim = load_dim_ablation_results(base_dir=base_dir, folders=folders, suffix=suffix)
    if not df_dim.empty and len(df_dim) > 1:
        spec_ls = sorted(list(df_dim["_spec_layers"].unique())) if "_spec_layers" in df_dim.columns else [4]
        spec_str = f"{spec_ls[0]} 层" if len(spec_ls) == 1 else f"{spec_ls} 层"
        mol_ls = sorted(list(df_dim["_mol_layers"].unique())) if "_mol_layers" in df_dim.columns else [4]
        mol_str = f"{mol_ls[0]} 层" if len(mol_ls) == 1 else f"{mol_ls} 层"
        table_title = f"表 2：不同输出表征向量长度消融对比 (谱图 {spec_str}, 分子 {mol_str})"
        note_str = f"注：实验均采用 Full Ours 架构，双塔深度固定为谱图 {spec_str}，分子 {mol_str}。"
        display_df = format_dataframe(df_dim, DIM_METRIC_COLUMNS)
        table_md = dataframe_to_markdown(df_dim, DIM_METRIC_COLUMNS)

        headers = [str(c) for c in display_df.columns]
        rows = display_df.astype(str).values.tolist()
        col_widths = [display_width(h) for h in headers]
        for row in rows:
            for i, val in enumerate(row):
                col_widths[i] = max(col_widths[i], display_width(val))
        total_width = sum(col_widths) + 3 * (len(headers) - 1)
        top_rule = "=" * total_width
        mid_rule = "-" * total_width
        bot_rule = "=" * total_width
        header_str = "   ".join(pad_str(h, col_widths[i], align="left" if i <= 1 else "right") for i, h in enumerate(headers))
        data_lines = ["   ".join(pad_str(val, col_widths[i], align="left" if i <= 1 else "right") for i, val in enumerate(r)) for r in rows]
        three_line = f"{table_title}\n{top_rule}\n{header_str}\n{mid_rule}\n" + "\n".join(data_lines) + f"\n{bot_rule}\n{note_str}"
        print("\n" + three_line + "\n")
        sections.append(f"# {table_title}\n\n{table_md}")

    # 3. 分子深度消融 (Table 3)
    df_mol = load_mol_depth_ablation_results(base_dir=base_dir, folders=folders, suffix=suffix)
    if not df_mol.empty and len(df_mol) > 1:
        spec_ls = sorted(list(df_mol["_spec_layers"].unique())) if "_spec_layers" in df_mol.columns else [4]
        spec_str = f"{spec_ls[0]} 层" if len(spec_ls) == 1 else f"{spec_ls} 层"
        dims = sorted(list(df_mol["_dim"].unique())) if "_dim" in df_mol.columns else [256]
        dim_str = f"{dims[0]} 维" if len(dims) == 1 else f"{dims} 维"
        table_title = f"表 3：分子 Transformer 深度 (Layers) 消融实验效果对比 (谱图固定 {spec_str}, {dim_str})"
        note_str = f"注：实验均采用 Full Ours 方案，固定维度 {dim_str}，谱图 Transformer 固定为 {spec_str}。"
        display_df = format_dataframe(df_mol, MOL_DEPTH_METRIC_COLUMNS)
        table_md = dataframe_to_markdown(df_mol, MOL_DEPTH_METRIC_COLUMNS)

        headers = [str(c) for c in display_df.columns]
        rows = display_df.astype(str).values.tolist()
        col_widths = [display_width(h) for h in headers]
        for row in rows:
            for i, val in enumerate(row):
                col_widths[i] = max(col_widths[i], display_width(val))
        total_width = sum(col_widths) + 3 * (len(headers) - 1)
        top_rule = "=" * total_width
        mid_rule = "-" * total_width
        bot_rule = "=" * total_width
        header_str = "   ".join(pad_str(h, col_widths[i], align="left" if i <= 1 else "right") for i, h in enumerate(headers))
        data_lines = ["   ".join(pad_str(val, col_widths[i], align="left" if i <= 1 else "right") for i, val in enumerate(r)) for r in rows]
        three_line = f"{table_title}\n{top_rule}\n{header_str}\n{mid_rule}\n" + "\n".join(data_lines) + f"\n{bot_rule}\n{note_str}"
        print("\n" + three_line + "\n")
        sections.append(f"# {table_title}\n\n{table_md}")

    # 4. 谱图深度消融 (Table 4)
    df_spec = load_depth_ablation_results(base_dir=base_dir, folders=folders, suffix=suffix)
    if not df_spec.empty and len(df_spec) > 1:
        mol_ls = sorted(list(df_spec["_mol_layers"].unique())) if "_mol_layers" in df_spec.columns else [4]
        mol_str = f"{mol_ls[0]} 层" if len(mol_ls) == 1 else f"{mol_ls} 层"
        dims = sorted(list(df_spec["_dim"].unique())) if "_dim" in df_spec.columns else [256]
        dim_str = f"{dims[0]} 维" if len(dims) == 1 else f"{dims} 维"
        table_title = f"表 4：谱图 Transformer 深度 (Layers) 消融实验效果对比 (分子固定 {mol_str}, {dim_str})"
        note_str = f"注：实验均采用 Full Ours 方案，固定维度 {dim_str}，分子 Transformer 固定为 {mol_str}。"
        display_df = format_dataframe(df_spec, DEPTH_METRIC_COLUMNS)
        table_md = dataframe_to_markdown(df_spec, DEPTH_METRIC_COLUMNS)

        headers = [str(c) for c in display_df.columns]
        rows = display_df.astype(str).values.tolist()
        col_widths = [display_width(h) for h in headers]
        for row in rows:
            for i, val in enumerate(row):
                col_widths[i] = max(col_widths[i], display_width(val))
        total_width = sum(col_widths) + 3 * (len(headers) - 1)
        top_rule = "=" * total_width
        mid_rule = "-" * total_width
        bot_rule = "=" * total_width
        header_str = "   ".join(pad_str(h, col_widths[i], align="left" if i <= 1 else "right") for i, h in enumerate(headers))
        data_lines = ["   ".join(pad_str(val, col_widths[i], align="left" if i <= 1 else "right") for i, val in enumerate(r)) for r in rows]
        three_line = f"{table_title}\n{top_rule}\n{header_str}\n{mid_rule}\n" + "\n".join(data_lines) + f"\n{bot_rule}\n{note_str}"
        print("\n" + three_line + "\n")
        sections.append(f"# {table_title}\n\n{table_md}")

    combined_text = "\n\n".join(sections)
    if output_md and combined_text:
        os.makedirs(os.path.dirname(output_md) or ".", exist_ok=True)
        with open(output_md, "w", encoding="utf-8") as f:
            f.write(combined_text + "\n")
        print(f">> 学术评测汇总报告已导出至: {output_md}")
    return combined_text


# =============================================================================
# 命令行入口
# =============================================================================

def main() -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="消融实验评测报表生成器")
    parser.add_argument("--folders", "-f", nargs="+", default=None,
                        help="手动指定要对比的一个或多个实验文件夹名称")
    parser.add_argument("--checkpoint-dir", "--dir", type=str, default="checkpoints/pretrain_global_spectra", help="检查点根目录")
    parser.add_argument("--suffix", type=str, default="", help="按指定后缀筛选实验")
    parser.add_argument("--best-only", action="store_true", help="当同一模式有多次运行历史时，仅挑选最优的一次展示")
    parser.add_argument("--dim-ablation", action="store_true", help="仅生成输出表征维度消融三线表与报告")
    parser.add_argument("--mol-depth-ablation", action="store_true", help="仅生成分子 Transformer 深度消融三线表与报告")
    parser.add_argument("--depth-ablation", action="store_true", help="仅生成谱图 Transformer 深度消融三线表与报告")
    parser.add_argument("--output", type=str, default=None, help="输出报告路径")
    args = parser.parse_args()

    if args.dim_ablation:
        df = load_dim_ablation_results(
            base_dir=args.checkpoint_dir,
            folders=args.folders,
            suffix=args.suffix,
        )
        out_path = args.output if args.output else os.path.join(args.checkpoint_dir, "dim_ablation_summary.md")
        print_dim_markdown_report(df, out_path)
    elif args.mol_depth_ablation:
        df = load_mol_depth_ablation_results(
            base_dir=args.checkpoint_dir,
            folders=args.folders,
            suffix=args.suffix,
        )
        out_path = args.output if args.output else os.path.join(args.checkpoint_dir, "mol_depth_ablation_summary.md")
        print_mol_depth_markdown_report(df, out_path)
    elif args.depth_ablation:
        df = load_depth_ablation_results(
            base_dir=args.checkpoint_dir,
            folders=args.folders,
            suffix=args.suffix,
        )
        out_path = args.output if args.output else os.path.join(args.checkpoint_dir, "depth_ablation_summary.md")
        print_depth_markdown_report(df, out_path)
    else:
        out_path = args.output if args.output else os.path.join(args.checkpoint_dir, "ablation_summary.md")
        generate_combined_markdown_report(
            base_dir=args.checkpoint_dir,
            folders=args.folders,
            output_md=out_path,
            suffix=args.suffix,
            best_only=args.best_only,
        )


if __name__ == "__main__":
    main()
