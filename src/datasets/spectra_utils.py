"""质谱预处理工具：归一化、截断与特征化。"""
from __future__ import annotations

import numpy as np


def normalize_spectrum(
    mz,
    intensity,
    max_peaks: int | None = None,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """按强度降序排列并截断谱峰，将强度归一化到 [0, 1]。

    :return: (mz, intensity) 对齐后的数组。
    """
    mz = np.asarray(mz, dtype=np.float32)
    intensity = np.asarray(intensity, dtype=np.float32)

    if intensity.size == 0:
        return mz, intensity

    # 归一化强度
    max_i = intensity.max()
    intensity = intensity / (max_i + eps)

    # 按强度降序
    order = np.argsort(-intensity)
    mz = mz[order]
    intensity = intensity[order]

    if max_peaks is not None and mz.shape[0] > max_peaks:
        mz = mz[:max_peaks]
        intensity = intensity[:max_peaks]

    return mz, intensity


def featurize_spectrum(
    mz,
    intensity,
    max_peaks: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """构造模型输入谱特征 S = (K, 2)。

    第 0 维：log(m/z) 归一化；第 1 维：归一化强度。
    :return: (S (K,2), peak_mask (K,))
    """
    mz, intensity = normalize_spectrum(mz, intensity, max_peaks=max_peaks)
    K = mz.shape[0]
    if K == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=bool)

    mz_log = np.log(np.maximum(mz, 1.0))
    mz_max = mz_log.max() if mz_log.size else 1.0
    mz_norm = mz_log / (mz_max + 1e-8)

    S = np.stack([mz_norm, intensity], axis=-1).astype(np.float32)
    peak_mask = np.ones(K, dtype=bool)
    return S, peak_mask
