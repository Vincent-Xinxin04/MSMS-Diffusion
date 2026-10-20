"""可视化工具（质谱与分子图）。"""
from __future__ import annotations

from typing import Optional


def plot_spectrum(
    mz,
    intensity,
    save_path: Optional[str] = None,
    title: str = "MS/MS spectrum",
) -> None:
    """绘制质谱棒图。"""
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 3))
    plt.stem(mz, intensity, basefmt=" ")
    plt.xlabel("m/z")
    plt.ylabel("Relative intensity")
    plt.title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()
    plt.close()


def plot_molecule(smiles: str, save_path: Optional[str] = None) -> None:
    """渲染分子 2D 结构图。"""
    from rdkit import Chem
    from rdkit.Chem import Draw

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"无法解析 SMILES: {smiles}")
    img = Draw.MolToImage(mol, size=(400, 400))
    if save_path:
        img.save(save_path)
    else:
        img.show()
