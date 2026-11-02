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
import statistics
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
    "Macro S->M R@1 (%)",
    "M->组 R@1 (%)",
    "M->单谱 R@1 (%)",
    "跨能量余弦",
    "同分子谱图余弦",
    "同分子同加合比率",
    "加合 kNN (%)",
    "能量等级平衡准确率 (%)",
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
    "Macro S->M R@1 (%)",
    "M->组 R@1 (%)",
    "M->单谱 R@1 (%)",
    "跨能量余弦",
    "同分子谱图余弦",
    "同分子同加合比率",
    "加合 kNN (%)",
    "能量等级平衡准确率 (%)",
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
    "Macro S->M R@1 (%)",
    "M->组 R@1 (%)",
    "M->单谱 R@1 (%)",
    "跨能量余弦",
    "同分子谱图余弦",
    "同分子同加合比率",
    "加合 kNN (%)",
    "能量等级平衡准确率 (%)",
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
    "Macro S->M R@1 (%)",
    "M->组 R@1 (%)",
    "M->单谱 R@1 (%)",
    "跨能量余弦",
    "同分子谱图余弦",
    "同分子同加合比率",
    "加合 kNN (%)",
    "能量等级平衡准确率 (%)",
    "指纹 Spearman",
    "质量 MAE (Da)",
]

METRIC_EXPLANATIONS: dict[str, tuple[str, str, str, str, str]] = {
    # key: (Chinese label, category, unit, preferred direction, meaning/calculation)
    "val_loss": ("验证加权损失", "损失", "加权损失", "↓", "对验证阶段有有效样本的损失分量取均值后按配置权重求和。eval 模式关闭随机掩码，因此不含 MSM/MMM 掩码重构项；不与训练总损失直接比较。"),
    "test_loss": ("测试加权损失", "损失", "加权损失", "↓", "对测试阶段有有效样本的损失分量取均值后按配置权重求和。eval 模式关闭随机掩码，因此不含 MSM/MMM 掩码重构项。"),
    "loss_spec_msm": ("谱图 MSM 损失", "损失", "Smooth L1", "↓", "掩码峰的归一化 m/z 与相对丰度重构误差；正式 eval 不启用随机掩码时计数为 0。"),
    "loss_mol_mmm": ("分子 MMM 损失", "损失", "交叉熵", "↓", "被掩码 SMILES token 的重构交叉熵；正式 eval 不启用随机掩码时计数为 0。"),
    "recall_s2m@1": ("谱图→分子 R@1", "检索", "%", "↑", "每张谱图对验证/测试集全部唯一分子打分；目标 InChIKey 排名为第 1 即命中。"),
    "recall_s2m@5": ("谱图→分子 R@5", "检索", "%", "↑", "每张谱图对全部唯一分子检索；目标分子进入前 5 即命中。"),
    "recall_s2m@10": ("谱图→分子 R@10", "检索", "%", "↑", "每张谱图对全部唯一分子检索；目标分子进入前 10 即命中。"),
    "macro_recall_s2m@1": ("分子宏平均 S→M R@1", "检索", "%", "↑", "先对每个分子计算其所有谱图的 R@1，再对分子等权平均，减少谱图多的分子主导结果。"),
    "macro_recall_s2m@5": ("分子宏平均 S→M R@5", "检索", "%", "↑", "先对每个分子计算其所有谱图的 R@5，再对分子等权平均。"),
    "macro_recall_s2m@10": ("分子宏平均 S→M R@10", "检索", "%", "↑", "先对每个分子计算其所有谱图的 R@10，再对分子等权平均。"),
    "mrr_s2m": ("谱图→分子 MRR", "检索", "倒数排名均值", "↑", "对每张谱图取目标分子的倒数排名，再对谱图平均；分子候选唯一。"),
    "macro_mrr_s2m": ("分子宏平均 S→M MRR", "检索", "倒数排名均值", "↑", "先计算每个分子各谱图的 MRR，再对分子等权平均。"),
    "recall_m2s@1": ("分子→谱图组 R@1", "检索", "%", "↑", "每个分子向量检索每个分子的多谱图平均表征 z_group；这是与对称训练损失一致的组级反向检索。"),
    "recall_m2s@5": ("分子→谱图组 R@5", "检索", "%", "↑", "分子向量对所有分子级 z_group 候选检索，目标分子组进入前 5 即命中。"),
    "recall_m2s@10": ("分子→谱图组 R@10", "检索", "%", "↑", "分子向量对所有分子级 z_group 候选检索，目标分子组进入前 10 即命中。"),
    "mrr_m2s": ("分子→谱图组 MRR", "检索", "倒数排名均值", "↑", "每个分子检索其对应的平均谱图组表征，取目标组倒数排名并对分子平均。"),
    "recall_m2s_spectrum@1": ("分子→单张谱图 R@1", "检索", "%", "↑", "每个分子向量对验证/测试集全部单张谱图检索；同一分子的任一谱图排第 1 即命中。"),
    "recall_m2s_spectrum@5": ("分子→单张谱图 R@5", "检索", "%", "↑", "每个分子向量对全部单张谱图检索；同一分子的任一谱图进入前 5 即命中。"),
    "recall_m2s_spectrum@10": ("分子→单张谱图 R@10", "检索", "%", "↑", "每个分子向量对全部单张谱图检索；同一分子的任一谱图进入前 10 即命中。"),
    "mrr_m2s_spectrum": ("分子→单张谱图 MRR", "检索", "倒数排名均值", "↑", "对每个分子取其第一张相关谱图的倒数排名，再对分子平均。"),
    "retrieval_candidate_molecules": ("检索分子候选数", "样本规模", "个分子", "—", "S→M 和组级 M→S 检索使用的唯一分子候选数量。"),
    "retrieval_candidate_spectra": ("检索谱图候选数", "样本规模", "张谱图", "—", "单谱 M→S 检索使用的单张谱图候选数量。"),
    "cross_energy_pos_cos": ("跨能量余弦", "能量一致性", "余弦相似度", "↑", "仅在同一分子内，先按不同有效能量签名求谱图中心，再计算不同能量中心的两两余弦；先分子内平均，再对分子宏平均。"),
    "cross_energy_pair_count": ("跨能量组对数", "能量一致性", "组对", "—", "所有具有至少两种有效能量的分子中，不同能量组中心的组合数。"),
    "cross_energy_molecule_coverage": ("跨能量分子覆盖率", "能量一致性", "%", "—", "具有至少两种有效能量签名的分子数，占本次评测全部分子数的比例。"),
    "same_energy_intra_cos": ("同能量分子内余弦", "能量一致性", "余弦相似度", "↑", "只比较同一分子、同一能量签名下的不同谱图；先按分子等权平均其能量组，再对分子平均。"),
    "same_energy_pair_count": ("同能量谱图对数", "能量一致性", "谱图对", "—", "同一分子且相同能量签名下的无序谱图对总数，不含谱图自身配对。"),
    "same_energy_molecule_coverage": ("同能量分子覆盖率", "能量一致性", "%", "—", "至少存在一个同分子、同能量签名且含两张以上谱图组的分子数，占评测分子总数的比例。"),
    "energy_consistency_abs_gap": ("跨/同能量余弦差绝对值", "能量一致性", "绝对余弦差", "↓", "只对同时具备至少两种有效能量签名、且至少一个能量组含两张谱图的分子计算：该分子跨能量中心平均余弦与同能量谱图平均余弦之差的绝对值，再对这些分子平均。"),
    "energy_consistency_pair_coverage": ("能量一致性差值覆盖率", "能量一致性", "%", "—", "同时满足跨能量比较和同能量重复谱图比较条件的分子数，占评测分子总数的比例；需结合该覆盖率解释差值。"),
    "intra_molecule_spectrum_cos": ("分子内谱图余弦（宏平均）", "多谱图一致性", "余弦相似度", "↑", "对每个至少有两张谱图的分子，计算所有不同谱图对的平均余弦，再对分子等权平均；排除自配对。"),
    "intra_molecule_spectrum_cos_micro": ("分子内谱图余弦（谱图对加权）", "多谱图一致性", "余弦相似度", "↑", "汇总所有同分子不同谱图对的余弦后求平均；谱图较多的分子权重较大。"),
    "intra_molecule_spectrum_pair_count": ("分子内有效谱图对数", "多谱图一致性", "谱图对", "—", "同一分子内无序的不同谱图对总数，不含自配对。"),
    "intra_molecule_spectrum_molecule_coverage": ("多谱图分子覆盖率", "多谱图一致性", "%", "↑", "至少有两张评测谱图的分子数，占评测分子总数的比例。"),
    "mean_spectra_per_molecule": ("每分子平均谱图数", "样本规模", "张/分子", "—", "评测谱图总数除以评测分子总数。"),
    "adduct_intra_cos": ("同分子同加合余弦", "加合一致性", "余弦相似度", "↑", "仅统计同一分子、相同且非未知加合标签的不同谱图对余弦均值。"),
    "adduct_inter_cos": ("同分子异加合余弦", "加合一致性", "余弦相似度", "↓", "仅统计同一分子、不同且非未知加合标签的不同谱图对余弦均值。"),
    "adduct_cluster_ratio": ("同/异加合相似度比", "加合一致性", "比值", "↑", "(同分子同加合余弦 + 1) / (同分子异加合余弦 + 1)，带 1e-6 稳定项；只在正负谱图对都存在时计算。"),
    "adduct_cluster_gap": ("同/异加合余弦差", "加合一致性", "余弦差", "↑", "同分子同加合余弦减去同分子异加合余弦；只在两类谱图对都存在时计算。"),
    "adduct_knn_acc": ("同分子加合 kNN 准确率", "加合一致性", "%", "↑", "只对含至少两种已知加合标签的分子，在该分子的谱图内取余弦最近邻多数投票预测加合标签。"),
    "adduct_intra_pair_count": ("同分子同加合谱图对数", "加合一致性", "谱图对", "—", "满足同一分子、相同已知加合标签的无序谱图对数。"),
    "adduct_inter_pair_count": ("同分子异加合谱图对数", "加合一致性", "谱图对", "—", "满足同一分子、不同已知加合标签的无序谱图对数。"),
    "adduct_knn_coverage": ("加合 kNN 覆盖率", "加合一致性", "%", "↑", "参与至少含两种已知加合标签分子内 kNN 评测的谱图数，占已知加合谱图数的比例。"),
    "adduct_known_coverage": ("已知加合覆盖率", "标签覆盖", "%", "—", "具有非 [UNK] 加合标签的谱图数，占评测谱图总数的比例。"),
    "acc_adduct": ("加合分类准确率", "辅助预测", "%", "↑", "所有谱图上加合分类正确数除以谱图数，包含 [UNK] 类。"),
    "balanced_acc_adduct": ("加合分类平衡准确率", "辅助预测", "%", "↑", "先按真实标签类别计算召回率，再对本数据中出现的类别等权平均；包含 [UNK] 类。"),
    "macro_f1_adduct": ("加合分类 Macro-F1", "辅助预测", "%", "↑", "对真实或预测中出现的加合类别并集分别计算 F1，再等权平均；包含 [UNK] 类。"),
    "acc_adduct_known": ("已知加合分类准确率", "辅助预测", "%", "↑", "只在非 [UNK] 加合谱图上计算分类准确率。"),
    "balanced_acc_adduct_known": ("已知加合平衡准确率", "辅助预测", "%", "↑", "只在非 [UNK] 加合谱图上按真实类别召回率宏平均。"),
    "macro_f1_adduct_known": ("已知加合 Macro-F1", "辅助预测", "%", "↑", "只在真实非 [UNK] 标签的谱图上，对真实或预测中出现的类别并集计算宏平均 F1；错误预测为 [UNK] 会计为漏报。"),
    "acc_adduct_unknown": ("未知加合识别准确率", "辅助预测", "%", "↑", "只在真实标签为 [UNK] 的谱图中，预测为 [UNK] 的比例。"),
    "acc_ion_mode": ("离子模式准确率", "辅助预测", "%", "↑", "只在正/负模式有效的谱图上计算准确率，排除未知模式。"),
    "balanced_acc_ion_mode": ("离子模式平衡准确率", "辅助预测", "%", "↑", "正、负模式召回率的宏平均。"),
    "macro_f1_ion_mode": ("离子模式 Macro-F1", "辅助预测", "%", "↑", "对真实或预测中出现的正、负模式类别并集计算 F1 并等权平均。"),
    "ion_mode_valid_coverage": ("离子模式标签覆盖率", "标签覆盖", "%", "—", "具有已知正/负模式标签的谱图数占评测谱图总数的比例。"),
    "acc_energy_regime": ("能量等级准确率", "辅助预测", "%", "↑", "只在能量有效的谱图上计算低/中/高能等级准确率。"),
    "balanced_acc_energy_regime": ("能量等级平衡准确率", "辅助预测", "%", "↑", "只在能量有效谱图上，对真实数据中出现的能量等级召回率宏平均。"),
    "macro_f1_energy_regime": ("能量等级 Macro-F1", "辅助预测", "%", "↑", "只在能量有效谱图上，对真实或预测中出现的低/中/高能等级类别并集计算宏平均 F1。"),
    "energy_valid_coverage": ("能量标签覆盖率", "标签覆盖", "%", "—", "有有效 eV 或 NCE 标签的谱图数占评测谱图总数的比例。"),
    "mae_energy_norm": ("归一化能量 MAE", "辅助预测", "归一化单位", "↓", "有效能量谱图上，预测值与真实能量归一化值绝对误差的均值。"),
    "rmse_energy_norm": ("归一化能量 RMSE", "辅助预测", "归一化单位", "↓", "有效能量谱图上，预测值与真实归一化能量误差平方均值的平方根。"),
    "mae_energy_ev": ("碰撞能量 eV MAE", "辅助预测", "eV", "↓", "仅对 eV 标签，将归一化预测与真实值按反函数还原为 eV 后计算 MAE。"),
    "rmse_energy_ev": ("碰撞能量 eV RMSE", "辅助预测", "eV", "↓", "仅对 eV 标签，将归一化预测与真实值还原为 eV，计算误差平方均值的平方根。"),
    "mae_energy_nce": ("碰撞能量 NCE MAE", "辅助预测", "NCE 百分点", "↓", "仅对 NCE 标签，将归一化预测与真实值按反函数还原为 NCE 后计算 MAE。"),
    "rmse_energy_nce": ("碰撞能量 NCE RMSE", "辅助预测", "NCE 百分点", "↓", "仅对 NCE 标签，将归一化预测与真实值还原为 NCE，计算误差平方均值的平方根。"),
    "mae_exact_mass_da": ("精确质量 MAE", "辅助预测", "Da", "↓", "有效母离子精确质量谱图上，预测质量与目标质量的绝对误差均值。"),
    "rmse_exact_mass_da": ("精确质量 RMSE", "辅助预测", "Da", "↓", "有效母离子精确质量谱图上，质量误差平方均值的平方根。"),
    "exact_mass_coverage": ("精确质量标签覆盖率", "标签覆盖", "%", "—", "具有有效精确质量目标的谱图数占评测谱图总数的比例。"),
    "maccs_cosine_sim": ("MACCS 概率余弦", "辅助预测", "余弦相似度", "↑", "sigmoid 后的 166 位 MACCS 预测概率与目标二元指纹之间的逐谱图余弦均值。"),
    "maccs_micro_f1": ("MACCS Micro-F1", "辅助预测", "%", "↑", "阈值 0.5 后汇总所有谱图和 166 个 bit 的 TP/FP/FN 计算 Micro-F1。"),
    "maccs_macro_f1": ("MACCS Macro-F1", "辅助预测", "%", "↑", "阈值 0.5 后逐个 MACCS bit 计算 F1，再对 166 位等权平均。"),
    "maccs_hamming_accuracy": ("MACCS 位准确率", "辅助预测", "%", "↑", "阈值 0.5 后，所有谱图的 166 位预测中正确 bit 的比例。"),
    "maccs_exact_match": ("MACCS 全指纹准确率", "辅助预测", "%", "↑", "阈值 0.5 后，166 个 bit 全部预测正确的谱图比例。"),
    "fp_align_pearson": ("指纹对齐 Pearson", "化学对齐", "相关系数", "↑", "非自身分子有向对上，跨模态余弦相似度与 Morgan Tanimoto 相似度的 Pearson 相关。"),
    "fp_align_spearman": ("指纹对齐 Spearman", "化学对齐", "秩相关系数", "↑", "非自身分子有向对上，跨模态余弦与 Morgan Tanimoto 的 Spearman 相关；并列值使用平均秩。"),
    "fp_align_mae": ("指纹对齐 MAE", "化学对齐", "相似度绝对误差", "↓", "非自身分子有向对上，跨模态余弦相似度与 Morgan Tanimoto 值的绝对误差均值。"),
    "fp_align_pairs": ("指纹对齐分子对数", "化学对齐", "有向分子对", "—", "参与 Pearson、Spearman 与 MAE 计算的无自身分子有向对数；超过上限时用固定种子无放回抽样。"),
    "num_eval_molecules": ("评测分子数", "样本规模", "个分子", "—", "本次完整进入评测的唯一 InChIKey 数量。"),
    "num_eval_spectra": ("评测谱图数", "样本规模", "张谱图", "—", "本次完整进入评测的谱图数量。"),
}


def metric_explanation(metric_key: str) -> tuple[str, str, str, str, str]:
    if metric_key in METRIC_EXPLANATIONS:
        return METRIC_EXPLANATIONS[metric_key]
    for split in ("val", "test"):
        prefix = f"{split}_component_"
        if metric_key.startswith(prefix):
            component = metric_key[len(prefix):]
            return (
                f"{split.upper()} 损失分量：{component}",
                "损失",
                "该分量原始单位",
                "↓",
                "该分量在有有效标签/样本的评测批次中按 loss_count 加权求均值；掩码重构分量在 eval 模式下不产生有效掩码样本。",
            )
    return (metric_key, "其他", "见指标值", "—", "该字段由当前评测版本输出；请结合实验配置与原始 metrics JSON 查看。")


def _escape_markdown_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def _format_metric_value(key: str, value: object) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    label, _, unit, _, _ = metric_explanation(key)
    if unit == "%":
        return f"{numeric:.2f}%"
    if unit in {"个分子", "张谱图", "组对", "谱图对", "有向分子对"}:
        return f"{numeric:,.0f}"
    if key == "mean_spectra_per_molecule":
        return f"{numeric:.2f}"
    return f"{numeric:.4f}"


def render_all_metric_tables(metric_runs: list[dict[str, object]]) -> str:
    """Render a complete result matrix plus a metric-by-metric method glossary."""
    if not metric_runs:
        return ""
    metric_maps = [run.get("metrics", {}) for run in metric_runs]
    metric_keys = {str(key) for metrics in metric_maps if isinstance(metrics, dict) for key, value in metrics.items() if isinstance(value, (int, float))}
    ordered_keys = sorted(metric_keys, key=lambda key: (metric_explanation(key)[1], metric_explanation(key)[0], key))
    run_labels = [str(run.get("label", f"Run {index + 1}")) for index, run in enumerate(metric_runs)]
    table_lines = ["## 全量评测指标结果", "", "数值优先取验证集最佳权重在测试集上的结果；旧实验没有测试结果时使用其保存的验证集结果。", ""]
    headers = ["指标", "类别 / 单位", *run_labels]
    table_lines.append("| " + " | ".join(_escape_markdown_cell(header) for header in headers) + " |")
    table_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for key in ordered_keys:
        label, category, unit, _, _ = metric_explanation(key)
        values = []
        for metrics in metric_maps:
            value = metrics.get(key) if isinstance(metrics, dict) else None
            values.append("—" if value is None else _format_metric_value(key, value))
        row = [label, f"{category} / {unit}", *values]
        table_lines.append("| " + " | ".join(_escape_markdown_cell(cell) for cell in row) + " |")

    table_lines.extend(["", "## 指标定义与计算方法", "", "↑ 表示越高越好，↓ 表示越低越好，— 表示样本规模或覆盖信息，不用于单独判断模型优劣。", ""])
    table_lines.append("| 指标 | 优劣方向 | 含义与计算方法 / 处理口径 |")
    table_lines.append("| --- | --- | --- |")
    for key in ordered_keys:
        label, _, unit, direction, explanation = metric_explanation(key)
        table_lines.append(
            "| " + " | ".join(_escape_markdown_cell(cell) for cell in (label, f"{direction} ({unit})", explanation)) + " |"
        )
    return "\n".join(table_lines)


def load_all_metric_runs(
    base_dir: str,
    folders: list[str] | None = None,
    suffix: str = "",
    best_only: bool = False,
) -> list[dict[str, object]]:
    """Read each experiment's final metric payload for the all-metrics Markdown matrix."""
    json_paths: list[tuple[str, str]] = []
    if folders:
        for folder in folders:
            target_dir = str(folder)
            if not os.path.isdir(target_dir):
                target_dir = os.path.join(base_dir, target_dir)
            json_path = os.path.join(target_dir, "eval_metrics.json")
            if os.path.isfile(json_path):
                json_paths.append((os.path.basename(os.path.normpath(target_dir)), json_path))
                continue
            if os.path.isdir(target_dir):
                for child in os.scandir(target_dir):
                    child_path = os.path.join(child.path, "eval_metrics.json")
                    if child.is_dir() and os.path.isfile(child_path):
                        json_paths.append((child.name, child_path))
    elif os.path.isdir(base_dir):
        for entry in os.scandir(base_dir):
            if not entry.is_dir() or (suffix and suffix not in entry.name):
                continue
            direct_path = os.path.join(entry.path, "eval_metrics.json")
            if os.path.isfile(direct_path):
                json_paths.append((entry.name, direct_path))
                continue
            for child in os.scandir(entry.path):
                child_path = os.path.join(child.path, "eval_metrics.json")
                if child.is_dir() and os.path.isfile(child_path):
                    json_paths.append((child.name, child_path))

    json_paths = list(dict.fromkeys(json_paths))
    runs: list[dict[str, object]] = []
    for folder_name, json_path in json_paths:
        try:
            with open(json_path, "r", encoding="utf-8") as source:
                payload = json.load(source)
        except (OSError, json.JSONDecodeError):
            continue
        test_metrics = payload.get("test_metrics")
        validation_metrics = payload.get("metrics", {})
        metrics = test_metrics if isinstance(test_metrics, dict) and test_metrics else validation_metrics
        if not isinstance(metrics, dict) or not metrics:
            continue
        source_name = "测试集" if test_metrics else "验证集"
        experiment_name = str(payload.get("mode_title") or payload.get("experiment_type") or folder_name)
        # If several runs of one ablation are collapsed, select using the
        # validation score; test metrics are report-only and never select runs.
        selection_score = payload.get("best_recall_1")
        if selection_score is None and isinstance(validation_metrics, dict):
            selection_score = validation_metrics.get("recall_s2m@1", -1.0)
        runs.append({
            "label": f"{experiment_name}（{source_name}，{folder_name}）",
            "experiment_type": str(payload.get("experiment_type") or folder_name),
            "score": float(selection_score if selection_score is not None else -1.0),
            "metrics": metrics,
        })

    if best_only:
        best_by_experiment: dict[str, dict[str, object]] = {}
        for run in runs:
            key = str(run["experiment_type"])
            if key not in best_by_experiment or float(run["score"]) > float(best_by_experiment[key]["score"]):
                best_by_experiment[key] = run
        runs = list(best_by_experiment.values())
    return sorted(runs, key=lambda run: str(run["label"]))


def append_all_metric_glossary(
    output_md: str,
    base_dir: str,
    folders: list[str] | None = None,
    suffix: str = "",
    best_only: bool = False,
) -> None:
    """Make specialized ablation reports carry the same complete metric appendix."""
    metric_runs = load_all_metric_runs(base_dir, folders, suffix, best_only)
    metric_text = render_all_metric_tables(metric_runs)
    if not metric_text:
        return
    existing = ""
    try:
        with open(output_md, "r", encoding="utf-8") as source:
            existing = source.read()
    except OSError:
        pass
    if "## 全量评测指标结果" in existing:
        return
    os.makedirs(os.path.dirname(output_md) or ".", exist_ok=True)
    with open(output_md, "a", encoding="utf-8") as target:
        target.write("\n\n" + metric_text + "\n")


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
        "Macro S->M R@1 (%)": "{:.2f}",
        "M->组 R@1 (%)": "{:.2f}",
        "M->单谱 R@1 (%)": "{:.2f}",
        "跨能量余弦": "{:.4f}",
        "同分子谱图余弦": "{:.4f}",
        "同分子同加合比率": "{:.3f}",
        "加合 kNN (%)": "{:.2f}",
        "能量等级平衡准确率 (%)": "{:.2f}",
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

            test_metrics = data.get("test_metrics")
            m = test_metrics if isinstance(test_metrics, dict) and test_metrics else data.get("metrics", {})
            validation_metrics = data.get("metrics", {})
            experiment_type = str(data.get("experiment_type", folder_name))
            setup_name = SETUP_NAMES.get(mode, f"Exp {mode}")
            if experiment_type.startswith("aux_"):
                setup_name = str(data.get("mode_title") or experiment_type)
            rows.append({
                "组合情况 (Model Setup)": setup_name,
                "Test Loss": m.get("test_loss", m.get("val_loss", 0.0)),
                "S->M R@1 (%)": m.get("recall_s2m@1", 0.0),
                "S->M R@5 (%)": m.get("recall_s2m@5", 0.0),
                "S->M MRR": m.get("mrr_s2m", 0.0),
                "Macro S->M R@1 (%)": m.get("macro_recall_s2m@1", 0.0),
                "M->组 R@1 (%)": m.get("recall_m2s@1", 0.0),
                "M->单谱 R@1 (%)": m.get("recall_m2s_spectrum@1", 0.0),
                "跨能量余弦": m.get("cross_energy_pos_cos", 0.0),
                "同分子谱图余弦": m.get("intra_molecule_spectrum_cos", 0.0),
                "同分子同加合比率": m.get("adduct_cluster_ratio", 0.0),
                "加合 kNN (%)": m.get("adduct_knn_acc", 0.0),
                "能量等级平衡准确率 (%)": m.get("balanced_acc_energy_regime", 0.0),
                "指纹 Spearman": m.get("fp_align_spearman", 0.0),
                "质量 MAE (Da)": m.get("mae_exact_mass_da", 0.0),
                "_mode": mode,
                "_folder": folder_name,
                "_epoch": data.get("epoch", "-"),
                "_dim": hidden_dim,
                "_spec_layers": spec_layers,
                "_mol_layers": mol_layers,
                "_validation_recall_1": float(
                    data.get("best_recall_1", validation_metrics.get("recall_s2m@1", -1.0))
                    if isinstance(validation_metrics, dict) else data.get("best_recall_1", -1.0)
                ),
                "_validation_loss": float(
                    validation_metrics.get("val_loss", float("inf"))
                    if isinstance(validation_metrics, dict) else float("inf")
                ),
            })
        except Exception:
            continue

    if rows:
        df = pd.DataFrame(rows)
        mode_order = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}
        df["_rank"] = df["_mode"].map(lambda x: mode_order.get(x, 99))
        if best_only:
            df = df.sort_values(
                by=["_validation_recall_1", "_validation_loss"],
                ascending=[False, True],
            ).drop_duplicates("_mode", keep="first")
        df = df.drop(columns=["_validation_recall_1", "_validation_loss"], errors="ignore")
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
                "Macro S->M R@1 (%)": m.get("macro_recall_s2m@1", 0.0),
                "M->组 R@1 (%)": m.get("recall_m2s@1", 0.0),
                "M->单谱 R@1 (%)": m.get("recall_m2s_spectrum@1", 0.0),
                "跨能量余弦": m.get("cross_energy_pos_cos", 0.0),
                "同分子谱图余弦": m.get("intra_molecule_spectrum_cos", 0.0),
                "同分子同加合比率": m.get("adduct_cluster_ratio", 0.0),
                "加合 kNN (%)": m.get("adduct_knn_acc", 0.0),
                "能量等级平衡准确率 (%)": m.get("balanced_acc_energy_regime", 0.0),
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
                "Macro S->M R@1 (%)": m.get("macro_recall_s2m@1", 0.0),
                "M->组 R@1 (%)": m.get("recall_m2s@1", 0.0),
                "M->单谱 R@1 (%)": m.get("recall_m2s_spectrum@1", 0.0),
                "跨能量余弦": m.get("cross_energy_pos_cos", 0.0),
                "同分子谱图余弦": m.get("intra_molecule_spectrum_cos", 0.0),
                "同分子同加合比率": m.get("adduct_cluster_ratio", 0.0),
                "加合 kNN (%)": m.get("adduct_knn_acc", 0.0),
                "能量等级平衡准确率 (%)": m.get("balanced_acc_energy_regime", 0.0),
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
                "Macro S->M R@1 (%)": m.get("macro_recall_s2m@1", 0.0),
                "M->组 R@1 (%)": m.get("recall_m2s@1", 0.0),
                "M->单谱 R@1 (%)": m.get("recall_m2s_spectrum@1", 0.0),
                "跨能量余弦": m.get("cross_energy_pos_cos", 0.0),
                "同分子谱图余弦": m.get("intra_molecule_spectrum_cos", 0.0),
                "同分子同加合比率": m.get("adduct_cluster_ratio", 0.0),
                "加合 kNN (%)": m.get("adduct_knn_acc", 0.0),
                "能量等级平衡准确率 (%)": m.get("balanced_acc_energy_regime", 0.0),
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

    all_metric_runs = load_all_metric_runs(
        base_dir=base_dir,
        folders=folders,
        suffix=suffix,
        best_only=best_only,
    )
    all_metric_text = render_all_metric_tables(all_metric_runs)
    if all_metric_text:
        sections.append(all_metric_text)

    combined_text = "\n\n".join(sections)
    if output_md and combined_text:
        os.makedirs(os.path.dirname(output_md) or ".", exist_ok=True)
        with open(output_md, "w", encoding="utf-8") as f:
            f.write(combined_text + "\n")
        print(f">> 学术评测汇总报告已导出至: {output_md}")
    return combined_text


def generate_diffusion_ablation_report(base_dir: str, output_md: str) -> str:
    """Summarize training losses and generated-structure metrics by ablation."""
    runs: dict[str, list[dict[str, object]]] = {}
    sampling_runs: dict[str, list[dict[str, object]]] = {}
    for root, _, files in os.walk(base_dir):
        for filename in files:
            is_training_metrics = filename == "eval_metrics.json"
            is_sampling_metrics = filename.startswith("sampling") and filename.endswith(".json")
            if not is_training_metrics and not is_sampling_metrics:
                continue
            path = os.path.join(root, filename)
            try:
                with open(path, "r", encoding="utf-8") as source:
                    payload = json.load(source)
            except (OSError, json.JSONDecodeError):
                continue
            task = payload.get("task")
            if is_training_metrics and task == "spectrum_conditioned_graph_diffusion":
                mode = str(payload.get("ablation_mode", "unknown"))
                if payload.get("experiment"):
                    mode += " " + json.dumps(payload["experiment"], ensure_ascii=False, sort_keys=True)
                runs.setdefault(mode, []).append(payload)
            elif is_sampling_metrics and task == "spectrum_conditioned_graph_diffusion_sampling":
                mode = str(payload.get("ablation_mode", "unknown"))
                if payload.get("experiment"):
                    mode += " " + json.dumps(payload["experiment"], ensure_ascii=False, sort_keys=True)
                sampling_runs.setdefault(mode, []).append(payload)

    order = (
        "full", "global_only", "supervision_only", "no_fragment_supervision",
        "no_fragment_vector", "no_internal_guidance", "no_boundary_guidance",
        "uniform_peak_weights",
    )

    def mean_std(values: list[float]) -> str:
        if not values:
            return "—"
        average = statistics.mean(values)
        spread = statistics.stdev(values) if len(values) > 1 else 0.0
        return f"{average:.4f} ± {spread:.4f}"

    lines = [
        "# 端到端图扩散消融汇总", "",
        "验证损失用于各模式内选择最佳 epoch；测试损失仅在选出的 checkpoint 上报告。",
        "表中为不同运行的均值 ± 标准差；结构指标汇总带 `sampling*.json` 文件名的采样结果；不同模块配置分组显示。", "",
        "| 消融模式 | 训练运行 | 采样运行 | 每输入采样数 | 随机种子 | 最佳验证总损失 | 测试总损失 | 测试扩散损失 | 测试碎片损失 | 测试向量损失 | Top-1 | Top-k | 合法率 | 分子式符合率 | 唯一率 |",
        "| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in order + tuple(sorted(set(runs) - set(order))):
        entries = runs.get(mode, [])
        if not entries:
            continue
        val = [entry.get("metrics", {}) for entry in entries]
        test = [entry.get("test_metrics", {}) for entry in entries]
        val_total = [float(item["L_total"]) for item in val if isinstance(item, dict) and "L_total" in item]
        test_total = [float(item["L_total"]) for item in test if isinstance(item, dict) and "L_total" in item]
        test_diff = [float(item["L_diff"]) for item in test if isinstance(item, dict) and "L_diff" in item]
        test_frag = [float(item["L_frag"]) for item in test if isinstance(item, dict) and "L_frag" in item]
        test_vector = [float(item["L_vector"]) for item in test if isinstance(item, dict) and "L_vector" in item]
        seeds = ", ".join(str(entry.get("seed", "?")) for entry in sorted(entries, key=lambda item: int(item.get("seed", 0))))
        sampled = sampling_runs.get(mode, [])
        sample_metrics = [entry.get("metrics", {}) for entry in sampled]
        sample_budgets = sorted({
            str(item["samples_per_input"])
            for item in sample_metrics
            if isinstance(item, dict) and "samples_per_input" in item
        }, key=lambda value: (not value.isdigit(), int(value) if value.isdigit() else value))
        top1 = [float(item["top1_exact_match"]) for item in sample_metrics if isinstance(item, dict) and item.get("top1_exact_match") is not None]
        topk = [float(item["topk_exact_match"]) for item in sample_metrics if isinstance(item, dict) and item.get("topk_exact_match") is not None]
        validity = [float(item["validity"]) for item in sample_metrics if isinstance(item, dict) and "validity" in item]
        formula = [float(item["formula_match"]) for item in sample_metrics if isinstance(item, dict) and "formula_match" in item]
        uniqueness = [float(item["uniqueness"]) for item in sample_metrics if isinstance(item, dict) and "uniqueness" in item]
        lines.append(
            f"| {mode} | {len(entries)} | {len(sampled)} | {', '.join(sample_budgets) or '—'} | "
            f"{seeds} | {mean_std(val_total)} | "
            f"{mean_std(test_total)} | {mean_std(test_diff)} | {mean_std(test_frag)} | "
            f"{mean_std(test_vector)} | {mean_std(top1)} | {mean_std(topk)} | "
            f"{mean_std(validity)} | {mean_std(formula)} | {mean_std(uniqueness)} |"
        )
    if len(lines) == 7:
        lines.extend(["", "尚未找到该目录下的扩散消融结果。"])
    unified = [f"{name}@{k}" for name in ("Accuracy", "MCES", "Tanimoto", "Morgan Tanimoto") for k in (1,5,10)] + ["FGSim","Inference Time","MRR@10","Formula Consistency"]
    for mode, entries in sorted(sampling_runs.items()):
        by_budget = {}
        for entry in entries:
            budget = entry.get("metrics",{}).get("samples_per_input")
            by_budget.setdefault(budget,[]).append(entry.get("metrics",{}))
        for budget, group in by_budget.items():
            lines.extend(["", f"## {mode}（每谱生成 {budget} 个图）", "", "| 指标 | 均值 ± 标准差 | 有效运行数 |", "| --- | ---: | ---: |"])
            for metric in unified:
                values = [float(item[metric]) for item in group if item.get(metric) is not None]
                lines.append(f"| {metric} | {mean_std(values)} | {len(values)}/{len(group)} |")
            lines.append("MCES 缺失值不当作零；跨配置和不同生成预算不混合统计。")
    report = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(output_md)), exist_ok=True)
    with open(output_md, "w", encoding="utf-8") as target:
        target.write(report)
    return report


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
    parser.add_argument("--checkpoint-dir", "--dir", type=str, default="checkpoints", help="检查点根目录")
    parser.add_argument("--suffix", type=str, default="", help="按指定后缀筛选实验")
    parser.add_argument("--best-only", action="store_true", help="当同一模式有多次运行历史时，仅挑选最优的一次展示")
    parser.add_argument("--dim-ablation", action="store_true", help="仅生成输出表征维度消融三线表与报告")
    parser.add_argument("--mol-depth-ablation", action="store_true", help="仅生成分子 Transformer 深度消融三线表与报告")
    parser.add_argument("--depth-ablation", action="store_true", help="仅生成谱图 Transformer 深度消融三线表与报告")
    parser.add_argument(
        "--diffusion-ablation",
        action="store_true",
        help="汇总端到端图扩散消融的验证/测试损失与随机种子统计",
    )
    parser.add_argument("--output", type=str, default=None, help="输出报告路径")
    args = parser.parse_args()

    def default_report(name):
        from datetime import datetime
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return os.path.join("outputs", "reports", f"{stamp}_{name}", "summary.md")

    if args.diffusion_ablation:
        out_path = args.output or default_report("diffusion_ablation_summary")
        report = generate_diffusion_ablation_report(args.checkpoint_dir, out_path)
        print(report)
        print(f"消融汇总已保存至: {out_path}")
    elif args.dim_ablation:
        df = load_dim_ablation_results(
            base_dir=args.checkpoint_dir,
            folders=args.folders,
            suffix=args.suffix,
        )
        out_path = args.output if args.output else default_report("dim_ablation_summary")
        print_dim_markdown_report(df, out_path)
        append_all_metric_glossary(out_path, args.checkpoint_dir, args.folders, args.suffix, args.best_only)
    elif args.mol_depth_ablation:
        df = load_mol_depth_ablation_results(
            base_dir=args.checkpoint_dir,
            folders=args.folders,
            suffix=args.suffix,
        )
        out_path = args.output if args.output else default_report("mol_depth_ablation_summary")
        print_mol_depth_markdown_report(df, out_path)
        append_all_metric_glossary(out_path, args.checkpoint_dir, args.folders, args.suffix, args.best_only)
    elif args.depth_ablation:
        df = load_depth_ablation_results(
            base_dir=args.checkpoint_dir,
            folders=args.folders,
            suffix=args.suffix,
        )
        out_path = args.output if args.output else default_report("depth_ablation_summary")
        print_depth_markdown_report(df, out_path)
        append_all_metric_glossary(out_path, args.checkpoint_dir, args.folders, args.suffix, args.best_only)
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
