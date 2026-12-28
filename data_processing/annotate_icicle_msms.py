#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, io, json, logging, math, multiprocessing as mp
import os, platform, re, signal, sqlite3, sys, time, traceback
from bisect import bisect_left, bisect_right
from decimal import Decimal
from pathlib import Path
from collections import Counter, defaultdict, OrderedDict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from enum import IntEnum
from hashlib import blake2b
from typing import Any, DefaultDict, Dict, List, Mapping, Optional, Set, Tuple, Union, cast
from types import SimpleNamespace

try:
    import numpy as np
    import pandas as pd
    from numpy.typing import NDArray
    import rdkit
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
except ImportError as exc:
    raise SystemExit('Missing dependency: '+str(exc)+'\nInstall: python -m pip install numpy pandas rdkit')

UPSTREAM_COMMIT = '4739f2b7462f575ffcab4b564b6c27629de9a1ae'
UPSTREAM_URL = 'https://github.com/coleygroup/icicle/tree/'+UPSTREAM_COMMIT
ADAPTER_VERSION = '2.7.3-msms-nist-precursor-fixes'
UPSTREAM_SHA256 = {'src/icicle/data/fragmentation_engine.py': '9a443dc67df2a0d94bf1b40b1b8407b6e005518bc96154c8811b63df9075a707', 'src/icicle/data/isotope_distribution.py': 'c3c17c0440dc25b20c8327fecd41e9ffb6e2ef4c625bd7888e70a862a46e163d', 'src/icicle/utils/chem/constants.py': '580f8499c5ab9c8678bac4c1bd175f7edfa7a305598a2c0c8279ffe624d9c7ce', 'src/icicle/utils/chem/formula_utils.py': 'fb0b76835af99e07cdb241a5d02aa6809c137ff959eb206e769a70ba5ca4fb1e', 'src/icicle/utils/chem/isotopes.py': '52698ff3eca92a88619e8fbf6f0117ce24c75bd0787a9206a4b841aad1b5d78b', 'src/icicle/utils/chem/mass_spec_utils.py': '025a0519c320032c6caf401f9781b9304d8136d0550582d996a2d07a17488f50', 'examples/scripts/data_processing/label_ground_truth_dags.py': '094ec59f0410615289785b227871f42bafbfd027163bdcd1eb83d765b86339f9', 'LICENSE': '8e08db4f57214a342c64980e018837d901b6a5dbcb058c3b869748b824bc11c3'}

# ===== UPSTREAM CONSTANTS (unchanged definitions) =====
P_TBL = Chem.GetPeriodicTable()


CHEM_FORMULA_SIZE = "([A-Z][a-z]*)([0-9]*)"


VALID_ELEMENTS = [
    "C",
    "N",
    "P",
    "O",
    "S",
    "Si",
    "I",
    "H",
    "Cl",
    "F",
    "Br",
    "B",
    "Se",
    "Fe",
    "Co",
    "As",
    "Na",
    "K",
    "V",
    "Cu",
    "Ag",
    "Sn",
    "Pt",
    "Au",
]


VALID_MONO_MASSES = np.array(
    [P_TBL.GetMostCommonIsotopeMass(i) for i in VALID_ELEMENTS]
)


CHEM_MASSES = VALID_MONO_MASSES[:, None]


ELEMENT_VECTORS = np.eye(len(VALID_ELEMENTS))


ELEMENT_TO_MASS = dict(zip(VALID_ELEMENTS, CHEM_MASSES.squeeze()))


element_to_ind = dict(zip(VALID_ELEMENTS, np.arange(len(VALID_ELEMENTS))))


element_to_position = dict(zip(VALID_ELEMENTS, ELEMENT_VECTORS))



# ===== UPSTREAM FORMULA UTILITIES (unchanged definitions) =====
def formula_to_dense(chem_formula: str) -> np.ndarray:
    """Convert a chemical formula to a dense vector. A dense vector is a vector
    of zeros with a 1 at the position of the element. The position is the index
    of the element in the VALID_ELEMENTS list.

    Args:
        chem_formula (str): Input chemical formula
    Return:
        np.ndarray: Dense vector of the chemical formula
    """
    # Pre-allocate output array
    dense_vec = np.zeros(len(element_to_position))

    # Early return for empty formula
    if not chem_formula:
        return dense_vec

    # Process formula directly without building intermediate lists
    for chem_symbol, num in re.findall(CHEM_FORMULA_SIZE, chem_formula):
        num = 1 if num == "" else int(num)
        position = element_to_position[chem_symbol]
        dense_vec += position * num

    return dense_vec


def vec_to_formula(form_vec: np.ndarray) -> str:
    """Convert a dense vector to a chemical formula.

    Args:
        form_vec (np.ndarray): Input dense vector
    Return:
        str: Chemical formula
    """
    build_str = ""
    if hasattr(form_vec, "device") and str(form_vec.device) != "cpu":
        form_vec = form_vec.cpu()

    for i in np.argwhere(form_vec > 0).flatten():
        el = VALID_ELEMENTS[i]
        ct = int(form_vec[i])
        new_item = f"{el}{ct}" if ct > 1 else f"{el}"
        build_str = build_str + new_item
    return build_str



# ===== UPSTREAM ISOTOPE TABLE (unchanged definitions) =====
ISOTOPE_PATTERNS = {
    "H": [(0, 0.999885), (1, 0.000115)],  # H1, H2
    "B": [(0, 0.199), (1, 0.801)],  # B10, B11
    "C": [(0, 0.9893), (1, 0.0107)],  # C12, C13
    "N": [(0, 0.9962), (1, 0.0038)],  # N14, N15
    "O": [(0, 0.9976), (1, 0.00038), (2, 0.0021)],  # O16, O17, O18
    "F": [(0, 1.0)],  # F19
    "Na": [(0, 1.0)],  # Na23
    "Si": [(0, 0.9223), (1, 0.0468), (2, 0.0309)],  # Si28, Si29, Si30
    "P": [(0, 1.0)],  # P31
    "S": [
        (0, 0.9493),
        (1, 0.00076),
        (2, 0.0429),
        (3, 0.0002),
    ],  # S32, S33, S34, S36
    "Cl": [(0, 0.7578), (2, 0.2422)],  # Cl35, Cl37
    "K": [(0, 0.9326), (1, 0.000117), (2, 0.0673)],  # K39, K40, K41
    "Fe": [
        (-2, 0.05845),
        (0, 0.9172),
        (1, 0.022),
        (2, 0.003),
    ],  # Fe54, Fe56, Fe57, Fe58
    "Co": [(0, 1.0)],  # Co57
    "As": [(0, 1.0)],  # As75
    "Se": [
        (-6, 0.0089),
        (-4, 0.0937),
        (-3, 0.0763),
        (-2, 0.2377),
        (0, 0.496),
        (2, 0.087),
        (4, 0.0873),
    ],  # Se74, Se76, Se77, Se78, Se80, Se82
    "Br": [(0, 0.5069), (2, 0.4931)],  # Br79, Br81
    "I": [(0, 1.0)],  # I127
}



# ===== UPSTREAM ISOTOPE CALCULATOR (unchanged definitions) =====
class IsotopePatternCalculator:
    """Calculate isotope patterns for molecular formulas.

    Deprecated for MAGMa labeling / not used for isotope module.
    """

    def __init__(self, min_intensity_threshold: float = 0.01):
        self.min_threshold = min_intensity_threshold

    def parse_formula(self, formula: str) -> Dict[str, int]:
        """Parse molecular formula string into element counts."""
        formula_dict = {}
        i = 0
        while i < len(formula):
            element = formula[i]
            i += 1
            if i < len(formula) and formula[i].islower():
                element += formula[i]
                i += 1

            count_str = ""
            while i < len(formula) and formula[i].isdigit():
                count_str += formula[i]
                i += 1

            count = int(count_str) if count_str else 1
            formula_dict[element] = formula_dict.get(element, 0) + count

        return formula_dict

    def calculate_isotope_distribution(
        self, formula_dict: Dict[str, int]
    ) -> Dict[int, float]:
        """Calculate isotope distribution."""
        distribution = {0: 1.0}  # Start with monoisotopic peak

        for element, count in formula_dict.items():
            if element not in ISOTOPE_PATTERNS or count == 0:
                continue

            isotopes = ISOTOPE_PATTERNS[element]
            if len(isotopes) <= 1:
                continue

            new_distribution = defaultdict(float)

            # FIXED: Handle 2-isotope and multi-isotope elements separately
            if len(isotopes) == 2:
                # Use original binomial method for 2-isotope elements (works perfectly)
                new_distribution = self._calculate_binomial_distribution(
                    distribution, isotopes, count
                )
            else:
                # Use proper multi-isotope method for elements with >2 isotopes
                new_distribution = self._calculate_multi_isotope_distribution(
                    distribution, isotopes, count
                )

            distribution = dict(new_distribution)

        # Normalize to most abundant peak = 1.0
        return self._normalize_distribution(distribution)

    def _calculate_binomial_distribution(
        self, distribution: Dict[int, float], isotopes: list, count: int
    ) -> defaultdict:
        """Original binomial method for 2-isotope elements."""
        new_distribution = defaultdict(float)

        for base_shift, base_intensity in distribution.items():
            max_heavy = min(count, 3)  # Limit to avoid explosion

            for n_heavy in range(max_heavy + 1):
                n_light = count - n_heavy
                if n_light < 0:
                    continue

                heavy_mass_shift = isotopes[1][0]
                total_shift = base_shift + n_heavy * heavy_mass_shift

                # Binomial probability - your original code
                if count <= 10:
                    from math import comb

                    prob = (
                        comb(count, n_heavy)
                        * (isotopes[0][1] ** n_light)
                        * (isotopes[1][1] ** n_heavy)
                    )
                else:
                    lambda_val = count * isotopes[1][1]
                    prob = (
                        np.exp(-lambda_val)
                        * (lambda_val**n_heavy)
                        / math.factorial(n_heavy)
                    )

                intensity = base_intensity * prob
                if intensity >= self.min_threshold:
                    new_distribution[total_shift] += intensity

        return new_distribution

    def _calculate_multi_isotope_distribution(
        self, distribution: Dict[int, float], isotopes: list, count: int
    ) -> defaultdict:
        """Proper multi-isotope method using individual isotope abundances."""
        new_distribution = defaultdict(float)

        for base_shift, base_intensity in distribution.items():
            if count == 1:
                # For single atoms, just use isotope abundances directly
                for iso_shift, abundance in isotopes:
                    if abundance >= 0.001:  # Skip very rare isotopes
                        total_shift = base_shift + iso_shift
                        intensity = base_intensity * abundance
                        if intensity >= self.min_threshold:
                            new_distribution[total_shift] += intensity

            elif count == 2:
                # For pairs of atoms, calculate all combinations
                for i, (shift1, abund1) in enumerate(isotopes):
                    for j, (shift2, abund2) in enumerate(isotopes):
                        if (
                            abund1 * abund2 < 0.00001
                        ):  # Skip very rare combinations
                            continue

                        total_shift = base_shift + shift1 + shift2

                        # Probability: 2 * p1 * p2 if different isotopes, p1^2 if same
                        if i == j:
                            prob = abund1 * abund2
                        else:
                            prob = 2 * abund1 * abund2

                        intensity = base_intensity * prob
                        if intensity >= self.min_threshold:
                            new_distribution[total_shift] += intensity

            else:
                # For count > 2, use approximation with dominant isotope + perturbations
                new_distribution.update(
                    self._approximate_multi_isotope(
                        base_shift, base_intensity, isotopes, count
                    )
                )

        return new_distribution

    def _approximate_multi_isotope(
        self,
        base_shift: int,
        base_intensity: float,
        isotopes: list,
        count: int,
    ) -> Dict[int, float]:
        """Approximate multi-isotope distribution for count > 2."""
        result = {}

        # Find the most abundant isotope
        dominant_idx = max(range(len(isotopes)), key=lambda i: isotopes[i][1])
        dominant_shift, dominant_abundance = isotopes[dominant_idx]

        # Main peak: all atoms are the dominant isotope
        main_shift = base_shift + count * dominant_shift
        main_intensity = base_intensity * (dominant_abundance**count)
        if main_intensity >= self.min_threshold:
            result[main_shift] = main_intensity

        # Add contributions from substituting one dominant isotope with others
        for i, (iso_shift, abundance) in enumerate(isotopes):
            if i == dominant_idx or abundance < 0.01:
                continue

            # Probability of having exactly one of this isotope
            substitution_prob = (
                count * abundance * (dominant_abundance ** (count - 1))
            )
            substitution_shift = (
                base_shift + (count - 1) * dominant_shift + iso_shift
            )
            substitution_intensity = base_intensity * substitution_prob

            if substitution_intensity >= self.min_threshold:
                result[substitution_shift] = (
                    result.get(substitution_shift, 0) + substitution_intensity
                )

        return result

    def _normalize_distribution(
        self, distribution: Dict[int, float]
    ) -> Dict[int, float]:
        """Normalize distribution properly."""
        if not distribution:
            return distribution

        # Find the reference peak for normalization
        # Priority: m+0 peak, then most abundant peak
        if 0 in distribution:
            norm_factor = distribution[0]
        else:
            norm_factor = max(distribution.values())

        if norm_factor > 0:
            return {
                shift: intensity / norm_factor
                for shift, intensity in distribution.items()
                if intensity >= self.min_threshold
            }

        return distribution



# ===== UPSTREAM FRAGMENT ENGINE (unchanged definitions) =====
class BondType(IntEnum):
    """Bond types and their weights for fragmentation."""

    AROMATIC = 2
    DOUBLE = 2
    TRIPLE = 3
    SINGLE = 1


BOND_WEIGHTS = {
    Chem.rdchem.BondType.names["AROMATIC"]: BondType.AROMATIC,
    Chem.rdchem.BondType.names["DOUBLE"]: BondType.DOUBLE,
    Chem.rdchem.BondType.names["TRIPLE"]: BondType.TRIPLE,
    Chem.rdchem.BondType.names["SINGLE"]: BondType.SINGLE,
}

MAX_BONDS = max(BondType) + 1
MAX_ATOM_BONDS = 6


@dataclass
class HeteroWeights:
    """Bond weights for different types."""

    cc_bond: int = 2  # Weight for C-C bonds
    other_bond: int = 1  # Weight for other bonds


@dataclass
class FragmentationParams:
    """Parameters for molecular fragmentation."""

    max_tree_depth: int = 3
    max_broken_bonds: int = 6
    mol_str_type: str = "smiles"
    num_h_shifts: int = 1
    hetero_weights: HeteroWeights = field(default_factory=HeteroWeights)
    detect_isotope_patterns: bool = True
    min_isotope_intensity: float = 0.01


@dataclass
class Fragment:
    """Represents a molecular fragment with its properties."""

    frag: int
    id: int
    sibling_hashes: List[str]
    parents: List[str]
    parent_hashes: List[str]
    parent_ind_removed: List[str]
    max_broken: int
    tree_depth: int
    score: float
    base_mass: float
    form: str
    frag_hs: int
    max_remove_hs: int
    max_add_hs: int


@dataclass
class FragmentInfo:
    """Information about a generated fragment."""

    new_frag: int
    new_hash: str
    removed_atom: int
    rm_bond_t: int


@dataclass
class DrawInfo:
    """Information for drawing a fragment."""

    hatoms: List[int]
    hbonds: List[int]
    mol: Chem.Mol
    smiles: str


class FragmentEngine:
    """Engine for molecular fragmentation analysis.

    This class handles the fragmentation of molecules through bond breaking and
    provides tools for analyzing the resulting fragments, including mass calculation,
    formula generation, and fragment tree construction.

    Attributes
    ----------
        smiles (str): SMILES representation of the molecule
        inchi (str): InChI representation of the molecule
        mol (Chem.Mol): RDKit molecule object
        natoms (int): Number of atoms in the molecule
        atom_symbols (List[str]): List of atomic symbols
        atom_hs (np.ndarray): Number of hydrogens per atom
        total_hs (int): Total number of hydrogens
        atom_weights (np.ndarray): Atomic weights without hydrogens
        atom_weights_h (np.ndarray): Atomic weights including hydrogens
        full_weight (float): Total molecular weight
        frag_to_entry (Dict[str, Fragment]): Maps fragment hashes to Fragment objects
    """

    def __init__(
        self, mol_str: str, params: Optional[FragmentationParams] = None
    ):
        """Initialize FragmentEngine.

        Args:
            mol_str: SMILES or InChI string of the molecule
            params: Fragmentation parameters, uses defaults if None

        Raises
        ------
            RuntimeError: If molecule cannot be parsed
            ValueError: If mol_str_type is invalid
        """
        if params is None:
            params = FragmentationParams()

        self.params = params
        self._initialize_molecule(mol_str)
        self._setup_fragmentation_params()
        self._setup_atoms()
        self._setup_bonds()
        self._initialize_isotope_calculator()

    def _initialize_isotope_calculator(self) -> None:
        """Initialize isotope calculator."""
        self.isotope_calculator = IsotopePatternCalculator(
            min_intensity_threshold=self.params.min_isotope_intensity
        )

    def _initialize_molecule(self, mol_str: str) -> None:
        """Initialize molecule from string representation."""
        if self.params.mol_str_type == "smiles":
            self.smiles = mol_str
            self.mol = Chem.MolFromSmiles(self.smiles)
            if self.mol is None:
                raise RuntimeError(f"Could not parse SMILES: {self.smiles}")
            self.inchi = Chem.MolToInchi(self.mol)
            self.mol = Chem.MolFromInchi(self.inchi)
        elif self.params.mol_str_type == "inchi":
            self.inchi = mol_str
            self.mol = Chem.MolFromInchi(self.inchi)
            if self.mol is None:
                raise RuntimeError(f"Could not parse InChI: {self.inchi}")
            self.smiles = Chem.MolToSmiles(self.mol)
        else:
            raise ValueError(
                f"Invalid mol_str_type: {self.params.mol_str_type}"
            )

        if self.mol is None:
            raise RuntimeError(
                f"Invalid molecule encountered. SMILES: {self.smiles}, InChI: {self.inchi}"
            )

        self.natoms = self.mol.GetNumAtoms()
        Chem.Kekulize(self.mol, clearAromaticFlags=True)

    def _setup_atoms(self) -> None:
        """Setup atomic properties and weights."""
        self.atom_symbols = [atom.GetSymbol() for atom in self.mol.GetAtoms()]
        self.atom_symbols_ar = np.array(self.atom_symbols)
        self.atom_hs = np.array(
            [
                atom.GetNumImplicitHs() + atom.GetNumExplicitHs()
                for atom in self.mol.GetAtoms()
            ]
        )
        self.total_hs = self.atom_hs.sum()
        self.atom_weights = np.array(
            [ELEMENT_TO_MASS[symbol] for symbol in self.atom_symbols]
        )
        self.atom_weights_h = (
            self.atom_hs * ELEMENT_TO_MASS["H"] + self.atom_weights
        )
        self.full_weight = np.sum(self.atom_weights_h)
        # Integer initial hashes for WL — stable element index, no string needed
        # Cast to plain Python int to avoid numpy int64 overflow in hash arithmetic
        self._atom_init_hashes: List[int] = [
            int(element_to_ind.get(s, 0)) for s in self.atom_symbols
        ]

    def _setup_bonds(self) -> None:
        """Setup bond information and scoring."""
        # Initialize bond storage structures
        self._initialize_bond_arrays()

        # Process all bonds
        for bond in self.mol.GetBonds():
            self._process_bond(bond)

    def _process_bond(self, bond: Chem.rdchem.Bond) -> None:
        """Process a single bond and update bond-related data structures.

        Args:
            bond: RDKit bond object

        Updates:
            - bonded_atoms: Lists of bonded atoms
            - bonded_types: Lists of bond types
            - bonded_atoms_np: NumPy array of bonded atoms
            - bonded_types_np: NumPy array of bond types
            - num_bonds_np: NumPy array of bond counts
            - bond_to_type: Dictionary mapping bond bits to types
            - bonds: Set of bond bits
            - bonds_list: List of bond bits
            - bond_types_list: List of bond types
            - bond_inds_list: List of bond atom indices
            - bondscore: Dictionary mapping bond bits to scores
        """
        # Get atoms involved in the bond
        atom1, atom2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()

        # Update bonded atoms lists
        self.bonded_atoms[atom1].append(atom2)
        self.bonded_atoms[atom2].append(atom1)

        # Update numpy arrays for bonded atoms
        self.bonded_atoms_np[atom1, self.num_bonds_np[atom1]] = atom2
        self.bonded_atoms_np[atom2, self.num_bonds_np[atom2]] = atom1

        # Create bond bits (binary representation of bond)
        bond_bits = 1 << atom1 | 1 << atom2

        # Calculate bond score based on bond type and atoms involved
        bond_score = (
            BOND_WEIGHTS[bond.GetBondType()]
            * self.hetero_weights[
                self.atom_symbols[atom1] != "C"
                or self.atom_symbols[atom2] != "C"
            ]
        )

        # Get bond type
        bond_type = BOND_WEIGHTS[bond.GetBondType()]

        # Update bonded types lists
        self.bonded_types[atom1].append(bond_type)
        self.bonded_types[atom2].append(bond_type)

        # Update numpy arrays for bond types
        self.bonded_types_np[atom1, self.num_bonds_np[atom1]] = bond_type
        self.bonded_types_np[atom2, self.num_bonds_np[atom2]] = bond_type

        # Increment number of bonds for both atoms
        self.num_bonds_np[atom1] += 1
        self.num_bonds_np[atom2] += 1

        # Update bond type mapping
        self.bond_to_type[bond_bits] = bond_type

        # Update bond score mapping
        self.bondscore[bond_bits] = bond_score

        # Update bond collections if this is a new bond
        if bond_bits not in self.bonds:
            self.bonds_list.append(bond_bits)
            self.bond_types_list.append(bond_type)
            self.bond_inds_list.append((atom1, atom2))

        # Add to set of bonds
        self.bonds.add(bond_bits)

    def _initialize_bond_arrays(self) -> None:
        """Initialize arrays for storing bond information."""
        self.bonded_atoms: List[List[int]] = [[] for _ in self.atom_symbols]
        self.bonded_types: List[List[int]] = [[] for _ in self.atom_symbols]
        self.bonded_atoms_np = np.zeros(
            (self.natoms, MAX_ATOM_BONDS), dtype=int
        )
        self.bonded_types_np = np.zeros(
            (self.natoms, MAX_ATOM_BONDS), dtype=int
        )
        self.num_bonds_np = np.zeros(self.natoms, dtype=int)
        self.bond_to_type: Dict[int, int] = {}
        self.bonds: Set[int] = set()
        self.bonds_list: List[int] = []
        self.bond_types_list: List[int] = []
        self.bond_inds_list: List[Tuple[int, int]] = []
        self.bondscore: Dict[int, float] = {}

    def _setup_fragmentation_params(self) -> None:
        """Setup parameters for fragmentation."""
        self.shift_buckets = (
            np.arange(self.params.num_h_shifts * 2 + 1)
            - self.params.num_h_shifts
        )
        self.shift_bucket_inds = np.arange(self.params.num_h_shifts * 2 + 1)
        self.shift_bucket_masses = self.shift_buckets * ELEMENT_TO_MASS["H"]
        self.frag_to_entry: Dict[str, Fragment] = {}
        self._hash_cache: Dict[int, str] = {}

        self.hetero_weights = {
            False: self.params.hetero_weights.cc_bond,
            True: self.params.hetero_weights.other_bond,
        }

    def _create_root_frag(self) -> Any:
        return (1 << self.natoms) - 1

    def _create_root_fragment(self, frag: int, cur_id: int) -> Fragment:
        """Create the root fragment of the fragmentation tree."""
        score = self.score_fragment(frag)[1]
        stats = self.atom_pass_stats(frag, depth=0)

        return Fragment(
            frag=frag,
            id=cur_id,
            sibling_hashes=[],
            parents=[],
            parent_hashes=[],
            parent_ind_removed=[],
            max_broken=0,
            tree_depth=0,
            score=float(score),
            base_mass=float(stats["base_mass"]),
            form=str(stats["form"]),
            frag_hs=int(stats["frag_hs"]),
            max_remove_hs=int(stats["max_remove_hs"]),
            max_add_hs=int(stats["max_add_hs"]),
        )

    def _process_fragment(
        self, frag_hash: int, cur_id: int, new_fragments: List[str]
    ) -> int:
        """Process a fragment to generate its sub-fragments."""
        parent_entry = self.frag_to_entry[frag_hash]  # type: ignore
        fragment = parent_entry.frag
        parent_broken = parent_entry.max_broken

        for atom in range(self.natoms):
            extended_fragments = self.remove_atom(fragment, atom)

            sibling_hashes = {
                frag_info.new_hash for frag_info in extended_fragments
            }

            for frag_info in extended_fragments:
                removed_atom = frag_info.removed_atom
                new_frag_hash = frag_info.new_hash
                rm_bond_t = frag_info.rm_bond_t
                new_frag = frag_info.new_frag

                temp_sibs = list(sibling_hashes - {new_frag_hash})
                max_broken = parent_broken + rm_bond_t

                old_entry = self.frag_to_entry.get(new_frag_hash)

                if old_entry is None:
                    cur_id += 1
                    score = self.score_fragment(new_frag)[1]
                    stats = self.atom_pass_stats(new_frag, depth=max_broken)

                    new_entry = Fragment(
                        frag=new_frag,
                        id=cur_id,
                        sibling_hashes=([temp_sibs[0]] if temp_sibs else []),
                        parents=[parent_entry.id],  # type: ignore
                        parent_hashes=[frag_hash],  # type: ignore
                        parent_ind_removed=[removed_atom],  # type: ignore
                        max_broken=max_broken,
                        tree_depth=parent_entry.tree_depth + 1,
                        score=float(score),
                        base_mass=float(stats["base_mass"]),
                        form=str(stats["form"]),
                        frag_hs=int(stats["frag_hs"]),
                        max_remove_hs=int(stats["max_remove_hs"]),
                        max_add_hs=int(stats["max_add_hs"]),
                    )

                    self.frag_to_entry[new_frag_hash] = new_entry
                    new_fragments.append(new_frag_hash)

                elif old_entry.max_broken == max_broken:
                    old_entry.parent_ind_removed.append(removed_atom)  # type: ignore
                    old_entry.parents.append(parent_entry.id)  # type: ignore
                    old_entry.parent_hashes.append(frag_hash)  # type: ignore
                    if temp_sibs:
                        old_entry.sibling_hashes.append(
                            temp_sibs[0]
                        )  # Keep as int

        return cur_id

    def get_root_frag(self) -> int:
        """get_root_frag."""
        return (1 << self.natoms) - 1

    def get_frag_masses(self):
        """Enhanced version that includes isotope variants."""
        frag_hashes, frag_inds, shift_inds, masses, scores = [], [], [], [], []

        for frag_hash, fragment_entry in self.frag_to_entry.items():
            base_mass = fragment_entry.base_mass
            score = fragment_entry.score
            formula_str = fragment_entry.form
            max_remove_h = fragment_entry.max_remove_hs
            max_add_h = fragment_entry.max_add_hs

            # Calculate isotope distribution if enabled
            if self.params.detect_isotope_patterns and self.isotope_calculator:
                formula_dict = self.isotope_calculator.parse_formula(
                    formula_str
                )
                isotope_dist = (
                    self.isotope_calculator.calculate_isotope_distribution(
                        formula_dict
                    )
                )
            else:
                isotope_dist = {0: 1.0}  # Only monoisotopic

            # Generate H-shift variants
            for h_shift in range(-max_remove_h, max_add_h + 1):
                h_mass_shift = h_shift * 1.007825
                h_shifted_mass = base_mass + h_mass_shift

                # For each H-shift, add isotope variants
                for iso_shift, rel_abundance in isotope_dist.items():
                    if rel_abundance >= self.params.min_isotope_intensity:
                        final_mass = h_shifted_mass + iso_shift
                        unit_mass = round(final_mass)

                        frag_hashes.append(frag_hash)
                        frag_inds.append(fragment_entry.frag)
                        shift_inds.append(h_shift)
                        masses.append(unit_mass)
                        scores.append(score)

        return (
            np.array(frag_hashes),
            np.array(frag_inds),
            np.array(shift_inds),
            np.array(masses),
            np.array(scores),
        )

    def get_frag_forms(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get fragment forms and their masses."""
        masses, form_vecs = [], []
        form_set: Set[str] = set()

        for k, v in self.frag_to_entry.items():
            max_remove, max_add = v.max_remove_hs, v.max_add_hs
            base_mass = v.base_mass
            base_form_str = v.form
            base_form_vec = formula_to_dense(base_form_str)

            for num_shift, shift_ind, shift_mass in zip(
                self.shift_buckets,
                self.shift_bucket_inds,
                self.shift_bucket_masses,
            ):
                if (num_shift >= -max_remove) and (num_shift <= max_add):
                    new_form_vec = (
                        base_form_vec
                        + num_shift * ELEMENT_VECTORS[element_to_ind["H"]]
                    )
                    str_code = str(new_form_vec)
                    if str_code in form_set:
                        continue

                    masses.append(base_mass + shift_mass)
                    form_vecs.append(new_form_vec)
                    form_set.add(str_code)

        return np.array(form_vecs), np.array(masses)

    def atom_pass_stats(
        self, frag: int, depth: Optional[int] = None
    ) -> Dict[str, Union[str, float, int]]:
        """Calculate atom-based statistics for a fragment.

        Args:
            frag: Integer representation of fragment
            depth: Maximum depth to consider for hydrogen shifts

        Returns
        -------
            Dictionary containing:
                - form: Molecular formula string
                - base_mass: Fragment mass
                - frag_hs: Number of hydrogens
                - max_remove_hs: Maximum number of removable hydrogens
                - max_add_hs: Maximum number of addable hydrogens
        """
        fragment_mass = 0.0
        form_vec = np.zeros(len(VALID_ELEMENTS))
        h_pos = element_to_ind["H"]

        # Calculate mass and element counts
        for atom in range(self.natoms):
            if frag & (1 << atom):
                fragment_mass += self.atom_weights_h[atom]
                dense_pos = element_to_ind[self.atom_symbols[atom]]
                form_vec[dense_pos] += 1
                form_vec[h_pos] += self.atom_hs[atom]

        form = vec_to_formula(form_vec)
        frag_hs = int(form_vec[h_pos])

        # Calculate hydrogen shift limits
        max_remove = int(min(frag_hs, self.params.num_h_shifts))
        max_add = int(min(self.total_hs - frag_hs, self.params.num_h_shifts))

        if depth is not None:
            max_remove = int(min(depth, max_remove))
            max_add = int(min(depth, max_add))

        return {
            "form": form,
            "base_mass": float(fragment_mass),
            "frag_hs": frag_hs,
            "max_remove_hs": max_remove,
            "max_add_hs": max_add,
        }

    def generate_fragments(self) -> None:
        cur_id = 0
        frag = self._create_root_frag()

        # Initialize root fragment
        root = self._create_root_fragment(frag, cur_id)
        frag_hash = self.wl_hash(frag)

        self.frag_to_entry[frag_hash] = root

        current_fragments: List[str] = [frag_hash]
        new_fragments: List[str] = []

        # Generate fragments for max_tree_depth steps
        for step in range(self.params.max_tree_depth):
            for frag_hash in current_fragments:
                parent_entry = self.frag_to_entry[frag_hash]

                if parent_entry.max_broken >= self.params.max_broken_bonds:
                    continue

                cur_id = self._process_fragment(
                    frag_hash,  # type: ignore
                    cur_id,
                    new_fragments,
                )

            current_fragments = new_fragments.copy()
            new_fragments = []

    def remove_atom(self, fragment: int, atom: int) -> List[FragmentInfo]:
        if not ((1 << atom) & fragment):
            return []

        template_fragment = fragment ^ (1 << atom)

        list_ext_atoms: Set[int] = set()
        ext_atom_to_bo: Dict[int, int] = {}

        # Get neighboring atoms
        for a in self.bonded_atoms[atom]:
            if (1 << a) & template_fragment:
                list_ext_atoms.add(a)
                bond_num = (1 << atom) | (1 << a)
                bond_type = self.bond_to_type[bond_num]
                ext_atom_to_bo[a] = bond_type

        # Handle single bond case
        if len(list_ext_atoms) == 1:
            if template_fragment == 0:
                return []
            bo = next(iter(ext_atom_to_bo.values()))
            new_frag_hash = self.wl_hash(template_fragment)
            return [
                FragmentInfo(
                    new_frag=template_fragment,
                    new_hash=new_frag_hash,
                    removed_atom=atom,
                    rm_bond_t=bo,
                )
            ]

        # Handle multi-bond case
        extended_fragments: List[FragmentInfo] = []
        for a in list_ext_atoms:
            is_ring = any(
                (1 << a) & frag.new_frag for frag in extended_fragments
            )
            if not is_ring:
                rm_bond_t = ext_atom_to_bo[a]
                new_fragment = self._extend_atom(a, template_fragment)

                if new_fragment == 0:
                    continue

                new_frag_hash = self.wl_hash(new_fragment)
                extended_fragments.append(
                    FragmentInfo(
                        new_frag=new_fragment,
                        new_hash=new_frag_hash,
                        removed_atom=atom,
                        rm_bond_t=rm_bond_t,
                    )
                )

        return extended_fragments

    def _extend_atom(self, atom: int, template_fragment: int) -> int:
        """Direct port of legacy extend() implementation."""
        stack = [atom]
        new_fragment = 0

        while len(stack) > 0:  # Match legacy len() check
            atom = stack.pop()  # Use atom to match legacy naming
            for a in self.bonded_atoms[atom]:
                atombit = 1 << a
                # Exact same condition order as legacy
                if (not (atombit & template_fragment)) or (
                    atombit & new_fragment
                ):
                    continue
                new_fragment = new_fragment | atombit  # Use | instead of |=
                stack.append(a)

        return new_fragment

    def export_edges(self, frag_hashes: List[int]) -> List[Tuple[int, int]]:
        """Get edges between fragments in the fragment tree.

        Args:
            frag_hashes: List of fragment hashes to consider

        Returns
        -------
            List of (parent_hash, child_hash) tuples representing edges
        """
        explored = set(frag_hashes)
        return [
            (p, i)  # type: ignore
            for i in frag_hashes
            for p in self.frag_to_entry[i].parent_hashes  # type: ignore
            if p in explored
        ]

    def export_edges_dict(
        self, frag_hashes: List[int]
    ) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
        """Get incoming and outgoing edges for each fragment."""
        incoming = defaultdict(list)
        outgoing = defaultdict(list)
        explored = set(frag_hashes)

        for i in frag_hashes:
            for p in self.frag_to_entry[i].parent_hashes:  # type: ignore
                if p in explored:
                    incoming[i].append(p)
                    outgoing[p].append(i)

        return dict(incoming), dict(outgoing)  # type: ignore

    def get_present_atoms(self, frag: int) -> Tuple[List[int], List[str]]:
        """Get atoms present in a fragment.

        Args:
            frag: Integer representation of fragment

        Returns
        -------
            Tuple of (atom_indices, atom_symbols)
        """
        indices = []
        symbols = []

        for atom in range(self.natoms):
            if (1 << atom) & frag:
                indices.append(atom)
                symbols.append(self.atom_symbols[atom])

        return indices, symbols

    def get_present_edges(
        self, frag: int
    ) -> Tuple[List[int], List[Tuple[int, int]]]:
        """Get bonds present in a fragment.

        Args:
            frag: Integer representation of fragment

        Returns
        -------
            Tuple of (bond_types, bond_indices)
        """
        bond_types = []
        bond_indices = []

        for bond, bond_inds in zip(self.bonds_list, self.bond_inds_list):
            if (frag & bond) == bond:
                bond_types.append(self.bond_to_type[bond])
                bond_indices.append(bond_inds)

        return bond_types, bond_indices

    def get_atoms_hash(self, frag_hash: int) -> Tuple[List[int], List[str]]:
        """Get atoms for a fragment specified by hash.

        Args:
            frag_hash: Hash identifying the fragment

        Returns
        -------
            Tuple of (atom_indices, atom_symbols)
        """
        frag = self.frag_to_entry[frag_hash].frag  # type: ignore
        return self.get_present_atoms(frag)

    def get_draw_dict(self, frag: int) -> DrawInfo:
        """Get information needed to draw a fragment.

        Args:
            frag: Integer representation of fragment

        Returns
        -------
            DrawInfo object with drawing information
        """
        keep_atoms, _ = self.get_present_atoms(frag)
        _, keep_bonds = self.get_present_edges(frag)
        bond_indices = [
            self.mol.GetBondBetweenAtoms(*i).GetIdx() for i in keep_bonds
        ]

        return DrawInfo(
            hatoms=keep_atoms,
            hbonds=bond_indices,
            mol=self.mol,
            smiles=self.smiles,
        )

    def frags_to_intens(
        self, frags: Dict[str, Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Convert fragments to intensity data."""
        mass_to_obj: DefaultDict[float, Dict[str, Any]] = defaultdict(dict)

        # Collect intensities for each mass
        for frag_hash, frag_data in frags.items():
            masses = frag_data["base_mass"] + self.shift_bucket_masses
            intensities = frag_data["intens"]

            for mass, intensity in zip(masses, intensities):
                if intensity <= 0:
                    continue

                current = mass_to_obj[mass]
                if current.get("inten", 0) > 0:
                    if current["inten"] < intensity:
                        current["frag_hash"] = frag_hash
                    current["inten"] += intensity
                else:
                    current.update(
                        {"inten": intensity, "frag_hash": frag_hash}
                    )

        # Normalize intensities
        max_inten = max(
            (obj["inten"] for obj in mass_to_obj.values()), default=1e-9
        )

        # Convert to regular dict with properly typed values
        mass_to_obj_dict: Dict[float, Dict[str, Any]] = {
            mass: {
                "inten": float(data["inten"]) / max_inten,
                "frag_hash": str(data["frag_hash"]),
            }
            for mass, data in mass_to_obj.items()
        }

        return [
            {"mz": mass, **data} for mass, data in mass_to_obj_dict.items()
        ]

    def wl_hash(
        self,
        template_fragment: int,
    ) -> str:
        """Build a multiround WL fingerprint and canonical graph identity.

        Same WL neighborhood-aggregation logic as before, but uses integer
        arithmetic instead of blake2b + string formatting.  Results are cached
        per engine instance keyed on the bitmask integer, so the same fragment
        reached via different BFS paths is only hashed once. The canonical
        induced-subgraph representation is included in the returned key so a
        WL collision cannot merge non-isomorphic fragments.

        Args:
            template_fragment: Int defining template fragment (bitmask over atoms)

        Return:
            Stable identity string for the fragment graph
        """
        if template_fragment in self._hash_cache:
            return self._hash_cache[template_fragment]

        fragment_atoms = [
            atom for atom in range(self.natoms)
            if template_fragment & (1 << atom)
        ]
        cur_hashes = list(self._atom_init_hashes)

        # Refine exactly once per fragment atom. 1-WL colors are not expected
        # to become numerically identical between rounds, so a color-count
        # stabilization check is not a sound stopping condition here.
        for _ in range(len(fragment_atoms)):
            new_hashes = []
            for atom in range(self.natoms):
                atombit = 1 << atom
                cur_hash = cur_hashes[atom]

                if not atombit & template_fragment:
                    new_hashes.append(cur_hash)
                    continue

                neighbor_labels = []
                for targind in self.bonded_atoms[atom]:
                    targbit = 1 << targind
                    if not targbit & template_fragment:
                        continue
                    bondbit = targbit | atombit
                    bondtype = self.bond_to_type[bondbit]
                    neighbor_labels.append((bondtype, cur_hashes[targind]))

                neighbor_labels.sort()
                vals = [cur_hash] + [
                    v for pair in neighbor_labels for v in pair
                ]
                new_hashes.append(_poly_hash_ints(vals))

            # This assignment is the state transition for the next WL round.
            cur_hashes = new_hashes

        wl_graph_hash = _get_graph_hash_int([cur_hashes[a] for a in fragment_atoms])
        try:
            canonical_graph = Chem.MolFragmentToSmiles(
                self.mol,
                atomsToUse=fragment_atoms,
                canonical=True,
                isomericSmiles=False,
                allHsExplicit=True,
                allBondsExplicit=True,
            )
            # The WL digest is useful for indexing, but is not a proof of graph
            # identity. Include RDKit's canonical induced-subgraph form in the
            # key so non-isomorphic graphs with a colliding WL digest stay apart.
            result = f'{hex(wl_graph_hash)}:{canonical_graph}'
        except Exception:
            # If canonicalization fails, prefer retaining duplicate nodes over
            # merging structures on an unverified WL digest.
            result = f'{hex(wl_graph_hash)}:mask:{template_fragment}'
        self._hash_cache[template_fragment] = result
        return result

    def score_fragment(self, fragment: int) -> Tuple[int, float]:
        """Score a fragment based on broken bonds.

        Args:
            fragment: Integer representation of fragment

        Returns
        -------
            Tuple of (number of breaks, score)
        """
        score, breaks = 0.0, 0
        for bond in self.bonds:
            if 0 < (fragment & bond) < bond:
                score += self.bondscore[bond]
                breaks += 1
        return breaks, score

    def single_mass(self, frag: int) -> float:
        """Calculate mass of fragment."""
        fragment_mass = 0.0
        for atom in range(self.natoms):
            if frag & (1 << atom):
                fragment_mass += self.atom_weights_h[atom]
        return fragment_mass

    def formula_from_frag(self, frag: int, h_shift: int = 0) -> str:
        """Generate molecular formula for fragment."""
        form_vec = np.zeros(len(VALID_ELEMENTS))
        h_pos = element_to_ind["H"]
        for atom in range(self.natoms):
            if frag & (1 << atom):
                dense_pos = element_to_ind[self.atom_symbols[atom]]
                form_vec[dense_pos] += 1
                form_vec[h_pos] += self.atom_hs[atom]

        form_vec[h_pos] += h_shift
        return vec_to_formula(form_vec)

    def formula_from_kept_inds(self, kept_inds: np.ndarray) -> str:
        """Generate molecular formula from kept atom indices."""
        form_vec = np.zeros(len(VALID_ELEMENTS))
        h_count = self.atom_hs[kept_inds].sum()
        h_pos = element_to_ind["H"]
        form_vec[h_pos] = h_count
        atom_cts = Counter(self.atom_symbols_ar[kept_inds])
        for atom_type, atom_ct in atom_cts.items():
            form_vec[element_to_ind[atom_type]] = atom_ct
        return vec_to_formula(form_vec)


_WL_PRIME = 1000003  # small prime with good avalanche for polynomial hashing


_WL_MASK = 0xFFFFFFFFFFFFFFFF  # 64-bit mask


def _poly_hash_ints(vals) -> int:
    """Deterministic polynomial hash over a sequence of integers."""
    h = 0
    for v in vals:
        h = (h * _WL_PRIME ^ v) & _WL_MASK
    return h


def _get_graph_hash_int(atom_hashes) -> int:
    """Order-invariant (multiset) hash of integer atom hashes."""
    counter = Counter(atom_hashes)
    h = 0
    for val, cnt in sorted(counter.items()):
        h = ((h * _WL_PRIME ^ val) * _WL_PRIME ^ cnt) & _WL_MASK
    return h


def _hash_label(label, digest_size=32):
    """Create hash from label string."""
    return blake2b(label.encode("ascii"), digest_size=digest_size).hexdigest()


def extend(atom: int, bonded_atoms: list, template_fragment: int) -> int:
    """DFS extension of atom through template fragment.

    Args:
        atom: Starting atom position
        bonded_atoms: List mapping atoms to bonded atoms
        template_fragment: Binary template of fragment

    Returns
    -------
        int: New fragment
    """
    stack = [atom]
    new_fragment = 0
    while len(stack) > 0:
        atom = stack.pop()
        for a in bonded_atoms[atom]:
            atombit = 1 << a
            if (not (atombit & template_fragment)) or (atombit & new_fragment):
                continue
            new_fragment = new_fragment | atombit
            stack.append(a)
    return new_fragment


def bit_array(num: int) -> np.ndarray:
    """Convert a positive integer into a bit vector.

    Args:
        num: Positive integer to convert

    Returns
    -------
        Numpy array of bits
    """
    return np.array(list(f"{num:b}")).astype(float)


def create_new_ids(
    frags: Dict[str, Fragment],
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Create mappings between fragment hashes and sequential IDs.

    Args:
        frags: Dictionary of fragments

    Returns
    -------
        Tuple of (hash->id, id->hash) mappings
    """
    frag_to_id = {
        i: id
        for id, i in enumerate(
            sorted(frags, key=lambda x: frags[x]["tree_depth"])
        )
    }
    id_to_frag = {id: i for i, id in frag_to_id.items()}
    return frag_to_id, id_to_frag



# ===== UPSTREAM SPECTRUM FILTER (unchanged definitions) =====
def filter_spectra_by_intensity(
    spec: NDArray[np.float64], max_num_inten: int = 60, inten_thresh: float = 0
) -> NDArray[np.float64]:
    """Normalize and filter spectra so that the top max_num_inten peaks are
    returned.

    Args:
        spec: 2D spectra array
        max_num_inten: Max number of peaks
        inten_thresh: Min intensity to alloow in returned peak

    Return:
        Spec filtered down
    """
    spec_masses, spec_intens = spec[:, 0], spec[:, 1]

    # Make sure to only take max of each formula
    # Sort by intensity and select top subpeaks
    new_sort_order = np.argsort(spec_intens)[::-1]
    if max_num_inten is not None:
        new_sort_order = new_sort_order[:max_num_inten]

    spec_masses = spec_masses[new_sort_order]
    spec_intens = spec_intens[new_sort_order]

    spec_mask = spec_intens > inten_thresh
    spec_masses = spec_masses[spec_mask]
    spec_intens = spec_intens[spec_mask]
    spec = np.vstack([spec_masses, spec_intens]).transpose(1, 0)
    return spec



# ===== UPSTREAM SPECTRUM PROCESSOR (unchanged definitions) =====
@dataclass
class ProcessingConfig:
    """Configuration for MAGMA processing."""

    spectra_dir: Path
    output_dir: Path
    spec_labels: Path
    max_peaks: int
    num_h_shifts: int
    max_tree_depth: int
    max_broken_bonds: int
    workers: int
    debug: bool = False
    batch_size: int = 100
    detect_isotope_patterns: bool = False
    # Optimization settings
    enable_caching: bool = True
    cache_size: int = 1000
    optimize_memory: bool = True
    cuda_memory_fraction: float = 0.8

    # Error handling
    log_errors: bool = False
    continue_on_error: bool = True


class SpectrumProcessor:
    """Unified processor for MAGMA mass spectrometry analysis.

    This class combines all functionality from legacy implementations into a
    single, optimized, and maintainable processor.
    """

    def __init__(self, config: ProcessingConfig):
        """Initialize the MAGMA processor.

        Args:
            config: Processing configuration object
        """

        self.config = config
        self._setup_logging()
        self._setup_error_handling()
        self._setup_memory_management()
        self._setup_caching()

    def _setup_logging(self) -> None:
        """Configure logging system."""
        logging.basicConfig(
            level=logging.DEBUG if self.config.debug else logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            handlers=[logging.StreamHandler(sys.stdout)],
        )
        self.logger = logging.getLogger(__name__)

        # Suppress RDKit warnings
        RDLogger.DisableLog("rdApp.*")

    def _setup_error_handling(self) -> None:
        """Setup error logging infrastructure."""
        if self.config.log_errors:
            self.error_file = self.config.output_dir / "magma_errors.log"
            self.config.output_dir.mkdir(exist_ok=True, parents=True)

            if not self.error_file.exists():
                with open(self.error_file, "w") as f:
                    f.write("timestamp\tspec_name\tsmiles\terror_message\n")
        else:
            self.error_file = None

    def _setup_memory_management(self) -> None:
        """Configure memory management and optimization settings."""
        if not self.config.optimize_memory:
            return

        # CUDA optimization
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(
                self.config.cuda_memory_fraction
            )
            torch.backends.cudnn.benchmark = True
            self.logger.info("CUDA memory optimization enabled")

        # NumPy optimization
        np.set_printoptions(threshold=10000)

    def _setup_caching(self) -> None:
        """Setup caching mechanisms."""
        if self.config.enable_caching:
            # Initialize manual cache
            self._cache = {}
            self.logger.info(
                f"Caching enabled with size {self.config.cache_size}"
            )

    def clear_cache(self) -> None:
        """Clear processing cache."""
        if self.config.enable_caching and hasattr(self, "_cache"):
            self._cache.clear()
            self.logger.info("Processing cache cleared")

    # CORE PROCESSING METHODS

    def process_all_spectra(self) -> None:
        """Main entry point for processing all spectra."""
        self.logger.info("Starting MAGMA spectrum processing")

        # Setup output directory
        self.config.output_dir.mkdir(exist_ok=True, parents=True)

        # Load metadata
        params = self._load_spectrum_parameters()

        # Process spectra
        results = self._execute_processing(params)

        # Save results
        self._save_results(results)

        self.logger.info("MAGMA processing completed successfully")

    def _load_spectrum_parameters(self) -> List[Dict[str, Any]]:
        """Load and prepare spectrum processing parameters."""
        self.logger.info("Loading spectrum metadata")

        # Read metadata files
        df = pd.read_csv(self.config.spec_labels, sep="\t")
        # Use mol_id directly as index for faster lookup
        df.set_index("inchikey", inplace=True)

        params = []
        try:
            # Correctly load the HDF5 file and iterate over the top-level keys
            with h5py.File(self.config.spectra_dir, "r") as spec_h5:
                for spectrum_key in tqdm(
                    spec_h5.keys(), desc="Loading spectra"
                ):
                    required_keys = [
                        "inchi_key",
                        "masses",
                        "intensities",
                        "standardized_smiles",
                    ]
                    if not all(
                        key in spec_h5[spectrum_key] for key in required_keys
                    ):
                        self.logger.warning(
                            f"Spectrum {spectrum_key} is missing required keys"
                        )
                        continue

                    inchikey = spec_h5[f"{spectrum_key}/inchi_key"][()].decode(
                        "utf-8"
                    )
                    # Ensure the mol_id from HDF5 exists in the metadata
                    if inchikey in df.index:
                        masses = spec_h5[f"{spectrum_key}/masses"][:]
                        intensities = spec_h5[f"{spectrum_key}/intensities"][:]
                        smiles = spec_h5[
                            f"{spectrum_key}/standardized_smiles"
                        ][()].decode("utf-8")
                        spec_data = np.vstack([masses, intensities]).transpose(
                            1, 0
                        )
                        mol_id_from_metadata = df.loc[inchikey, "mol_id"]
                        params.append(
                            {
                                "mol_id": mol_id_from_metadata,
                                "inchikey": inchikey,
                                "smiles": smiles,
                                "spec_data": spec_data,
                            }
                        )

        except Exception as e:
            self.logger.error(f"Error loading spectrum parameters: {e}")
            raise e

        self.logger.info(f"Loaded {len(params)} spectra for processing")
        return params

    def _execute_processing(
        self, params: List[Dict[str, Any]]
    ) -> List[Tuple[str, Dict[str, str], Dict[str, str]]]:
        """Execute spectrum processing with parallelization."""

        self.logger.info(
            f"Processing {len(params)} spectra with {self.config.workers} workers"
        )
        results = chunked_parallel(
            params,
            self.process_single_spectrum,
            max_cpu=self.config.workers,
            chunks=self.config.batch_size,
        )

        valid_results = [r for r in results if r is not None]

        self.logger.info(
            f"Successfully processed {len(valid_results)} spectra"
        )

        results = valid_results

        # Print the first result
        self.logger.info(f"Results for tsv")
        key = list(results[0][0].keys())[0]
        tsv_data = results[0][0][key]
        self.logger.info(f"TSV data: {tsv_data}")

        # Get just the tree part
        self.logger.info(f"Results for tree")
        key = list(results[0][1].keys())[0]
        tree_data = results[0][1][key]
        tree_content = json.loads(tree_data)  # Parse the JSON

        self.logger.info(f"Tree data: {tree_content.keys()}")

        self.logger.info(f"Root molecule: {tree_content['root_inchi']}")
        self.logger.info(f"Number of fragments: {len(tree_content['frags'])}")

        # Show observed fragments (ones that appear in your spectrum)
        observed_frags = [
            frag
            for frag in tree_content["frags"].values()
            if frag["is_observed"]
        ]
        self.logger.info(f"Observed fragments: {len(observed_frags)}")

        # Show a specific fragment
        first_frag = list(tree_content["frags"].values())[0]
        self.logger.info(f"Example fragment mass: {first_frag['base_mass']}")
        return results

    def process_single_spectrum(
        self, param: Dict[str, Any]
    ) -> Optional[Tuple[Dict[str, str], Dict[str, str]]]:
        """Process a single spectrum with comprehensive error handling."""

        mol_id = param["mol_id"]
        smiles = param["smiles"]

        try:
            # Validate inputs
            if not self._validate_inputs(param):
                return None

            # Generate molecular fragments
            fragment_engine = self._create_fragment_engine(smiles)
            if fragment_engine is None:
                return None

            # Analyze spectrum against fragments
            tsv_dict, tree_dict = self._analyze_spectrum(
                spectrum=param["spec_data"],
                fragment_engine=fragment_engine,
                mol_id=mol_id,
            )

            return tsv_dict, tree_dict

        except Exception as e:
            error_msg = f"Processing error: {str(e)}"
            self.logger.error(f"Error processing {mol_id}: {error_msg}")
            self._log_error(mol_id, smiles, error_msg)

            if not self.config.continue_on_error:
                raise
            return None

    def calculate_pattern_confidence(
        self,
        fragment_formula: str,
        base_mass: int,
        spectrum_lookup: Dict[int, float],
    ) -> float:
        """Calculate confidence that observed peaks match expected isotope
        pattern."""
        if not self.isotope_calculator:
            return 1.0

        formula_dict = self.isotope_calculator.parse_formula(fragment_formula)
        expected_dist = self.isotope_calculator.calculate_isotope_distribution(
            formula_dict
        )

        base_intensity = spectrum_lookup.get(base_mass, 0)
        if base_intensity <= 0:
            return 0.0

        confidence = 0.0
        num_comparisons = 0

        for iso_shift, expected_rel in expected_dist.items():
            peak_mass = base_mass + iso_shift
            observed_intensity = spectrum_lookup.get(peak_mass, 0)

            if expected_rel >= 0.05:  # Check significant peaks
                if observed_intensity > 0:
                    observed_rel = observed_intensity / base_intensity
                    ratio_error = (
                        abs(observed_rel - expected_rel) / expected_rel
                    )
                    match_score = max(0, 1 - ratio_error)
                    confidence += match_score
                else:
                    confidence -= 0.5  # Penalty for missing peak

                num_comparisons += 1

        return (
            max(0.0, confidence / num_comparisons)
            if num_comparisons > 0
            else 1.0
        )

    def _validate_inputs(self, param: Dict[str, Any]) -> bool:
        """Validate spectrum processing inputs."""
        mol_id = param["mol_id"]
        smiles = param["smiles"]

        if not smiles or not isinstance(smiles, str):
            self._log_error(mol_id, smiles, "Missing or invalid SMILES")
            return False

        if not self._validate_smiles(smiles):
            self._log_error(mol_id, smiles, "Invalid SMILES structure")
            return False

        return True

    @staticmethod
    def _validate_smiles(smiles: str) -> bool:
        """Validate SMILES string structure."""
        try:
            mol = Chem.MolFromSmiles(smiles)
            return mol is not None
        except Exception:
            return False

    def _create_fragment_engine(self, smiles: str) -> Optional[FragmentEngine]:
        """Create and initialize fragment engine."""
        try:
            fragment_engine = FragmentEngine(
                mol_str=smiles,
                params=FragmentationParams(
                    max_tree_depth=self.config.max_tree_depth,
                    max_broken_bonds=self.config.max_broken_bonds,
                    num_h_shifts=self.config.num_h_shifts,
                    detect_isotope_patterns=self.config.detect_isotope_patterns,
                    min_isotope_intensity=0.01,
                ),
            )
            fragment_engine.generate_fragments()
            return fragment_engine

        except Exception as e:
            self.logger.error(
                f"Fragment generation failed for {smiles}: {str(e)}"
            )
            return None

    # SPECTRUM ANALYSIS METHODS

    def _analyze_spectrum(
        self,
        spectrum: np.ndarray,
        fragment_engine: FragmentEngine,
        mol_id: str,
    ) -> Tuple[Dict[str, str], Dict[str, str]]:
        """Analyze a single spectrum against molecular fragments."""

        # Scale spectrum so that the highest intensity is 1
        spectrum[:, 1] = spectrum[:, 1] / np.max(spectrum[:, 1])

        # Prepare spectrum
        spectrum = filter_spectra_by_intensity(
            spectrum,
            max_num_inten=self.config.max_peaks,
            inten_thresh=0.01,
        )

        # Get spectrum masses
        spectrum_masses = spectrum[:, 0]

        # Get fragment information
        frag_hashes, frag_inds, shift_inds, masses, scores = (
            fragment_engine.get_frag_masses()
        )

        # Sort by bond breaking scores (lower is better)
        sort_idx = np.argsort(scores)
        frag_hashes = frag_hashes[sort_idx]
        frag_inds = frag_inds[sort_idx]
        shift_inds = shift_inds[sort_idx]
        masses = masses[sort_idx]
        scores = scores[sort_idx]

        # Perform mass comparison
        peak_mask, min_diffs = self._compare_masses(masses, spectrum_masses)

        # Generate outputs
        spec_data = {
            "mol_id": str(mol_id),
        }

        return self._generate_outputs(
            spec_data=spec_data,
            fragment_engine=fragment_engine,
            spectrum=spectrum,
            spectrum_masses=spectrum_masses,
            frag_hashes=frag_hashes,
            frag_inds=frag_inds,
            shift_inds=shift_inds,
            masses=masses,
            scores=scores,
            peak_mask=peak_mask,
            min_diffs=min_diffs,
        )

    def _compare_masses(
        self, masses: np.ndarray, adjusted_masses: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compare fragment masses with observed masses."""

        if self.config.enable_caching:
            # Use cached comparison for better performance
            cache_key = (
                f"{hash(masses.tobytes())}_{hash(adjusted_masses.tobytes())}"
            )
            return self._process_spectrum_cached(
                cache_key, masses, adjusted_masses
            )
        else:
            return self._unit_mass_comparison(masses, adjusted_masses)

    def _process_spectrum_cached(
        self,
        cache_key: str,
        masses: np.ndarray,
        adjusted_masses: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Cached mass comparison for improved performance."""
        # Create a proper cache key from the arrays
        masses_key = hash(masses.tobytes())
        adjusted_masses_key = hash(adjusted_masses.tobytes())
        full_cache_key = f"{cache_key}_{masses_key}_{adjusted_masses_key}"

        # Check if we have a cached result
        if hasattr(self, "_cache") and full_cache_key in self._cache:
            return self._cache[full_cache_key]

        # Compute result
        result = self._unit_mass_comparison(masses, adjusted_masses)

        # Cache the result
        if not hasattr(self, "_cache"):
            self._cache = {}

        # Limit cache size
        if len(self._cache) >= self.config.cache_size:
            # Remove oldest entry (simple FIFO)
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]

        self._cache[full_cache_key] = result
        return result

    def _unit_mass_comparison(
        self, masses: np.ndarray, adjusted_masses: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Perform unit mass-based comparison."""
        rounded_masses = np.round(masses)
        rounded_observed = np.round(adjusted_masses)

        mass_diffs = np.abs(
            rounded_masses[None, :] - rounded_observed[:, None]
        )
        min_diffs = mass_diffs.min(axis=1)
        peak_mask = min_diffs < 1

        return peak_mask, min_diffs

    # OUTPUT GENERATION METHODS

    def _generate_outputs(
        self,
        spec_data: Dict[str, str],
        fragment_engine: FragmentEngine,
        spectrum: np.ndarray,
        spectrum_masses: np.ndarray,
        frag_hashes: np.ndarray,
        frag_inds: np.ndarray,
        shift_inds: np.ndarray,
        masses: np.ndarray,
        scores: np.ndarray,
        peak_mask: np.ndarray,
        min_diffs: np.ndarray,
    ) -> Tuple[Dict[str, str], Dict[str, str]]:
        """Generate TSV and tree outputs for spectrum analysis."""

        # Generate TSV output
        tsv_output = self._generate_tsv_output(
            spec_data,
            spectrum,
            spectrum_masses,
            frag_hashes,
            frag_inds,
            shift_inds,
            masses,
            scores,
            peak_mask,
            min_diffs,
            fragment_engine,
        )

        # Generate tree output
        tree_output = self._generate_tree_output(
            spec_data, fragment_engine, tsv_output
        )

        return tsv_output, tree_output

    def _generate_tsv_output(
        self,
        spec_data: Dict[str, str],
        spectrum: np.ndarray,
        spectrum_masses: np.ndarray,
        frag_hashes: np.ndarray,
        frag_inds: np.ndarray,
        shift_inds: np.ndarray,
        masses: np.ndarray,
        scores: np.ndarray,
        peak_mask: np.ndarray,
        min_diffs: np.ndarray,
        fragment_engine: FragmentEngine,
    ) -> Dict[str, str]:
        """Generate TSV format output."""

        tsv_export_list = []
        spec_masses, spec_intensities = spectrum[:, 0], spectrum[:, 1]

        for ind, was_assigned in enumerate(peak_mask):
            new_entry = {
                "mz_observed": spec_masses[ind],
                "mz_corrected": spectrum_masses[ind],
                "inten": spec_intensities[ind],
                "difference": "",
                "frag_inds": "",
                "frag_mass": "",
                "frag_h_shift": "",
                "frag_base_form": "",
                "frag_hashes": "",
            }

            if was_assigned:
                # Find matching fragments
                rounded_mass = np.round(spec_masses[ind])
                rounded_masses = np.round(masses)
                matched_peaks = np.abs(rounded_masses - rounded_mass) < 1
                min_inds = np.where(matched_peaks)[0]

                # Select best scoring fragments
                if len(min_inds) > 0:
                    # Simple scoring: just use bond breaking scores
                    min_score = np.min(scores[min_inds])
                    best_inds = min_inds[scores[min_inds] == min_score]
                    best_inds = best_inds[:5]  # Limit to top 5

                # Extract fragment information
                frag_info = self._extract_fragment_info(
                    best_inds,
                    frag_hashes,
                    frag_inds,
                    shift_inds,
                    masses,
                    fragment_engine,
                )

                # Update entry
                new_entry.update(
                    {
                        "difference": min_diffs[ind],
                        "frag_inds": ",".join(
                            map(str, frag_info["frag_inds"])
                        ),
                        "frag_hashes": ",".join(frag_info["frag_hashes"]),
                        "frag_mass": ",".join(
                            map(str, frag_info["frag_masses"])
                        ),
                        "frag_h_shift": ",".join(
                            map(str, frag_info["shift_inds"])
                        ),
                        "frag_base_form": ",".join(frag_info["frag_forms"]),
                    }
                )

            tsv_export_list.append(new_entry)

        # Create DataFrame and format output
        df = pd.DataFrame(tsv_export_list)
        df.sort_values(by="mz_observed", inplace=True)

        tsv_filename = spec_data["mol_id"]

        return {tsv_filename: df.to_csv(sep="\t", index=False)}

    def _extract_fragment_info(
        self,
        indices: np.ndarray,
        frag_hashes: np.ndarray,
        frag_inds: np.ndarray,
        shift_inds: np.ndarray,
        masses: np.ndarray,
        fragment_engine: FragmentEngine,
    ) -> Dict[str, List]:
        """Extract fragment information for given indices."""

        return {
            "frag_inds": [int(frag_inds[i]) for i in indices],
            "frag_masses": [masses[i] for i in indices],
            "frag_hashes": [frag_hashes[i] for i in indices],
            "shift_inds": [shift_inds[i] for i in indices],
            "frag_forms": [
                fragment_engine.frag_to_entry[frag_hashes[i]].form
                for i in indices
            ],
        }

    def _generate_tree_output(
        self,
        spec_data: Dict[str, str],
        fragment_engine: FragmentEngine,
        tsv_output: Dict[str, str],
    ) -> Dict[str, str]:
        """Generate tree format output."""

        # Extract observed fragments from TSV data
        tree_nodes = self._extract_tree_nodes(tsv_output)
        if not tree_nodes:
            return {}

        # Build and prune fragment tree
        pruned_nodes = self._build_and_prune_tree(fragment_engine, tree_nodes)
        if not pruned_nodes:
            return {}

        # Create tree structure
        tree_data = self._create_tree_structure(
            fragment_engine, pruned_nodes, tree_nodes, spec_data
        )

        tree_filename = spec_data["mol_id"]

        return {tree_filename: json.dumps(tree_data, indent=2)}

    def _extract_tree_nodes(self, tsv_output: Dict[str, str]) -> List[str]:
        """Extract tree nodes from TSV output."""
        tree_nodes = []

        for tsv_content in tsv_output.values():
            # Parse TSV content to extract fragment hashes
            lines = tsv_content.strip().split("\n")[1:]  # Skip header
            for line in lines:
                fields = line.split("\t")
                if len(fields) > 8:  # Ensure we have frag_hashes field
                    frag_hashes = fields[8]  # frag_hashes column
                    if frag_hashes:
                        tree_nodes.extend(
                            hash.strip()
                            for hash in frag_hashes.split(",")
                            if hash.strip()
                        )

        return list(set(tree_nodes))

    def _build_and_prune_tree(
        self, fragment_engine: FragmentEngine, tree_nodes: List[str]
    ) -> List[str]:
        """Build complete tree and prune using greedy algorithm."""

        # Get all fragments
        all_fragments = list(fragment_engine.frag_to_entry.keys())

        # Explore backwards from tree nodes to find all ancestors
        explore_queue = tree_nodes.copy()
        explored = set(tree_nodes)

        while explore_queue:
            current_node = explore_queue.pop()
            if current_node in fragment_engine.frag_to_entry:
                entry = fragment_engine.frag_to_entry[current_node]
                for parent in entry.parent_hashes:
                    if parent not in explored:
                        explored.add(parent)
                        explore_queue.append(parent)

        # Prune the tree
        included_nodes = sorted(explored)
        return self._greedy_prune(fragment_engine, included_nodes, tree_nodes)

    def _greedy_prune(
        self,
        fragment_engine: FragmentEngine,
        included_nodes: List[str],
        tree_nodes: List[str],
    ) -> List[str]:
        """Prune fragmentation tree using greedy set cover algorithm."""

        tree_set = set(tree_nodes)
        if not tree_set:
            return []

        # Initialize data structures
        included_nodes = sorted(included_nodes)
        hash_to_pos = dict(zip(included_nodes, range(len(included_nodes))))

        node_priorities = np.zeros(len(included_nodes))
        output_mask = np.array([node in tree_set for node in included_nodes])
        node_priorities += output_mask

        # Get graph structure
        incoming_edges, outgoing_edges = fragment_engine.export_edges_dict(
            included_nodes
        )

        # Get scoring information
        entries = [
            fragment_engine.frag_to_entry[node] for node in included_nodes
        ]
        node_scores = [entry.score for entry in entries]
        tree_depths = np.array([entry.tree_depth for entry in entries])

        # Process each depth level
        highest_depth = max(tree_depths) if len(tree_depths) > 0 else 0

        for depth in range(highest_depth, 0, -1):
            cur_layer_inds = tree_depths == depth
            cover_options = np.zeros(len(included_nodes), dtype=bool)
            to_cover = np.logical_and(output_mask, cur_layer_inds)

            # Update parent priorities
            for node_idx in np.where(to_cover)[0]:
                hash_key = included_nodes[node_idx]
                for parent in incoming_edges.get(hash_key, []):
                    if parent in hash_to_pos:
                        parent_pos = hash_to_pos[parent]
                        node_priorities[parent_pos] += 1
                        cover_options[parent_pos] = True

            # Greedy selection
            num_to_cover = np.sum(to_cover)
            while num_to_cover > 0:
                if not np.any(cover_options):
                    break

                max_score = np.max(node_priorities[cover_options])
                best_mask = (node_priorities == max_score) & cover_options
                best_candidates = np.where(best_mask)[0]

                # Break ties using node scores
                best_node = min(best_candidates, key=lambda x: node_scores[x])
                output_mask[best_node] = True

                # Update coverage
                node_hash = included_nodes[best_node]
                for child in outgoing_edges.get(node_hash, []):
                    if child in hash_to_pos:
                        child_pos = hash_to_pos[child]
                        to_cover[child_pos] = False

                        # Update parent priorities
                        for parent in incoming_edges.get(child, []):
                            if parent in hash_to_pos:
                                parent_pos = hash_to_pos[parent]
                                if not output_mask[parent_pos]:
                                    node_priorities[parent_pos] -= 1

                cover_options[best_node] = False
                num_to_cover = np.sum(to_cover)

        return [included_nodes[i] for i in np.where(output_mask)[0]]

    def _create_tree_structure(
        self,
        fragment_engine: FragmentEngine,
        pruned_nodes: List[str],
        tree_nodes: List[str],
        spec_data: Dict[str, str],
    ) -> Dict[str, Any]:
        """Create the final tree data structure with correct atoms_pulled."""

        out_frags = {}
        pruned_node_set = set(pruned_nodes)
        tree_node_set = set(tree_nodes)

        # Use the same approach as the older version
        node_to_pulled: Dict[str, Set[int]] = defaultdict(set)
        node_to_parents: Dict[str, Set[str]] = defaultdict(set)

        # First pass: Collect relationship information from FragmentEngine
        for frag_hash in pruned_nodes:
            entry = fragment_engine.frag_to_entry[frag_hash]

            # Extract atoms_pulled from FragmentEngine's parent_ind_removed
            for parent_hash, pulled_atom in zip(
                entry.parent_hashes, entry.parent_ind_removed
            ):
                if parent_hash in pruned_node_set:
                    node_to_parents[frag_hash].add(parent_hash)
                    node_to_pulled[parent_hash].add(pulled_atom)

        # Second pass: Create fragment entries with correct atoms_pulled
        for frag_hash in pruned_nodes:
            entry = fragment_engine.frag_to_entry[frag_hash]

            # Create fragment entry with REAL atoms_pulled data
            fragment_entry = {
                "frag_hash": frag_hash,
                "frag": entry.frag,
                "is_observed": frag_hash in tree_node_set,
                "atoms_pulled": list(
                    node_to_pulled[frag_hash]
                ),  # ← REAL DATA!
                "parents": list(node_to_parents[frag_hash]),  # ← REAL PARENTS!
                "base_mass": float(entry.base_mass),
                "intens": np.zeros(
                    len(fragment_engine.shift_bucket_inds)
                ).tolist(),
                "id": entry.id,
                "sib": False,
                "max_broken": entry.max_broken,
                "tree_depth": entry.tree_depth,
                "max_remove_hs": entry.max_remove_hs,
                "max_add_hs": entry.max_add_hs,
            }

            out_frags[frag_hash] = fragment_entry

        # Create tree data
        return {
            "root_inchi": fragment_engine.inchi,
            "frags": out_frags,
        }

    def _log_error(self, spec_name: str, smiles: str, error_msg: str) -> None:
        """Log processing errors to file."""
        if not self.error_file:
            return

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            with open(self.error_file, "a") as f:
                f.write(f"{timestamp}\t{spec_name}\t{smiles}\t{error_msg}\n")
        except Exception as e:
            self.logger.error(f"Failed to log error: {e}")

    def _save_results(
        self,
        results: List[Tuple[Dict[str, str], Dict[str, str]]],
    ) -> None:
        """Save processing results to HDF5 files."""
        self.logger.info("Saving results to HDF5 files")

        try:
            tsv_h5 = HDF5Dataset(
                self.config.output_dir / "magma_tsv.hdf5", mode="w"
            )
            tree_h5 = HDF5Dataset(
                self.config.output_dir / "magma_tree.hdf5", mode="w"
            )

            for tsv_dict, tree_dict in tqdm(results, desc="Saving results"):
                if tsv_dict:
                    tsv_h5.write_dict(tsv_dict)
                if tree_dict:
                    tree_h5.write_dict(tree_dict)

        finally:
            tsv_h5.close()
            tree_h5.close()

        self.logger.info("Results saved successfully")

    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics and cache information."""
        stats = {
            "config": self.config,
            "cache_enabled": self.config.enable_caching,
        }

        if self.config.enable_caching and hasattr(self, "_cache"):
            stats["cache_stats"] = {
                "cache_size": len(self._cache),
                "max_size": self.config.cache_size,
            }

        return stats

    def clear_cache(self) -> None:
        """Clear processing cache."""
        if self.config.enable_caching:
            self._process_spectrum_cached.cache_clear()
            self.logger.info("Processing cache cleared")


# ===== JSON/JSONL adapter (new code) =====
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / 'data' / 'Processed data'
DEFAULT_SPLIT_DIR = DEFAULT_DATA_DIR / 'NIST20_json_split_seed42'
DEFAULT_SDF = PROJECT_ROOT / 'data' / 'Raw data' / 'NIST20 Data' / 'hr_msms_nist.SDF'
ANNOTATION_NOTICE = (
    'ICICLE/MAGMa topology candidates matched to MS/MS peaks using exact formula '
    'masses, explicit ion/adduct hypotheses, electron correction, optional '
    'local hydrogen-transfer hypotheses and a McLafferty motif, and a '
    'precision-aware mass tolerance. Candidate matches are hypotheses, not '
    'verified product-ion structures or proven fragmentation pathways.'
)
_ENGINE_CACHE = OrderedDict()
_MSMS_INDEX_CACHE = OrderedDict()
_SOURCE_ATOM_MAPPING_CACHE = OrderedDict()
_AROMATIC_MOL_CACHE = OrderedDict()
SOURCE_ATOM_MAPPING_CACHE_SIZE = 128
SOURCE_ATOM_MAPPING_MAX_MATCHES = 256
AROMATIC_MOL_CACHE_SIZE = 8
ELECTRON_MASS = 0.000548579909065


def parse_formula_counts(formula):
    """Parse a plain molecular formula such as C6H12O6 into element counts."""
    if not isinstance(formula, str) or not formula:
        raise ValueError(f'Invalid molecular formula: {formula!r}')
    tokens = list(re.finditer(r'([A-Z][a-z]?)([0-9]*)', formula))
    if not tokens or ''.join(m.group(0) for m in tokens) != formula:
        raise ValueError(f'Unsupported molecular formula syntax: {formula!r}')
    counts = Counter()
    for match in tokens:
        element = match.group(1)
        if P_TBL.GetAtomicNumber(element) == 0:
            raise ValueError(f'Unknown element in formula: {element}')
        counts[element] += int(match.group(2) or 1)
    return counts


def _adjust_formula_counts(counts, element, delta):
    """Apply a count change even when the element is absent."""
    adjusted = Counter(counts)
    adjusted[element] += int(delta)
    return adjusted


def format_formula_counts(counts):
    """Return a deterministic Hill-style formula for nonnegative atom counts."""
    clean = {element: int(count) for element, count in counts.items() if int(count)}
    if not clean:
        return ''
    order = (
        ['C'] + (['H'] if 'H' in clean else [])
        if 'C' in clean else []
    ) + sorted(element for element in clean if element not in ('C', 'H'))
    if 'C' not in clean:
        order = sorted(clean)
    return ''.join(element + (str(clean[element]) if clean[element] != 1 else '')
                   for element in order)


def formula_exact_mass(counts):
    mass = 0.0
    for element, count in counts.items():
        if count < 0:
            raise ValueError(f'Negative count for {element}: {count}')
        if count:
            atomic_number = P_TBL.GetAtomicNumber(element)
            if atomic_number == 0:
                raise ValueError(f'Unknown element: {element}')
            mass += P_TBL.GetMostCommonIsotopeMass(atomic_number) * int(count)
    return mass


def parse_adduct_term(term):
    """Parse a common adduct term to its atom-count vector.

    FA and OAc are accepted as common shorthand. The returned formula counts
    contain atoms only; charge/electron correction is applied separately.
    """
    aliases = {
        'FA': Counter({'C': 1, 'H': 2, 'O': 2}),
        'OAC': Counter({'C': 2, 'H': 3, 'O': 2}),
        'AC': Counter({'C': 2, 'H': 3, 'O': 2}),
    }
    if term.upper() in aliases:
        return aliases[term.upper()].copy()
    multiplier = 1
    match = re.fullmatch(r'(\d+)([A-Z].*)', term)
    if match:
        multiplier = int(match.group(1))
        term = match.group(2)
    counts = parse_formula_counts(term)
    return Counter({element: amount * multiplier for element, amount in counts.items()})


def parse_precursor_ion(record):
    """Parse NIST M/Cat/An precursor notation and retain unsupported detail."""
    raw = str(record.get('precursor_type') or '').strip()
    suffix = re.search(r'(\d*)([+-])(?:[.+•]*)\s*$', raw)
    mode_text = str(record.get('ion_mode') or '').strip().lower()
    normalized_mode = re.sub(r'[^a-z+-]', '', mode_text)
    metadata_sign = (
        -1 if normalized_mode in {'n', 'neg', 'negative', 'negativeion', '-'}
        or normalized_mode.startswith('neg') else
        1 if normalized_mode in {'p', 'pos', 'positive', 'positiveion', '+'}
        or normalized_mode.startswith('pos') else None
    )
    if suffix:
        magnitude = int(suffix.group(1) or 1)
        sign = 1 if suffix.group(2) == '+' else -1
        charge = sign * magnitude
        mode_source = 'precursor_type_charge_suffix'
    else:
        sign = metadata_sign if metadata_sign is not None else 1
        charge = sign
        mode_source = 'ion_mode' if metadata_sign is not None else 'default_positive_assumption'
    body_match = re.search(
        r'\[\s*(\d*)\s*(M|CAT|AN)([^\]]*)\]', raw, flags=re.IGNORECASE,
    )
    base_species = body_match.group(2).upper() if body_match else None
    molecule_multiplier = (
        int(body_match.group(1) or 1)
        if body_match and base_species == 'M' else 1
    )
    body = body_match.group(3).replace(' ', '') if body_match else ''
    delta = Counter()
    isotope_offset = 0
    parsed = not raw or body_match is not None
    if body_match and (
            molecule_multiplier < 1
            or (base_species != 'M' and bool(body_match.group(1)))):
        parsed = False
    if body:
        terms = list(re.finditer(r'([+-])([^+-]+)', body))
        if not terms or ''.join(m.group(0) for m in terms) != body:
            parsed = False
        else:
            try:
                for term in terms:
                    direction = 1 if term.group(1) == '+' else -1
                    isotope_match = re.fullmatch(r'(\d*)i', term.group(2))
                    if isotope_match:
                        isotope_offset += direction * int(isotope_match.group(1) or 1)
                        continue
                    parsed_term = parse_adduct_term(term.group(2))
                    for element, amount in parsed_term.items():
                        delta[element] += direction * amount
            except (ValueError, TypeError):
                parsed = False
                delta = Counter()
    mode = 'negative' if charge < 0 else 'positive'
    ion_mode_consistent = (
        None if metadata_sign is None else metadata_sign == (1 if charge > 0 else -1)
    )
    return {
        'raw_precursor_type': raw or None,
        'mode': mode,
        'charge': int(charge),
        'adduct_delta': dict(delta),
        'adduct_parsed': bool(parsed),
        'base_species': base_species,
        'molecule_multiplier': molecule_multiplier,
        'isotope_offset': int(isotope_offset),
        'ion_mode_text': record.get('ion_mode'),
        'ion_mode_consistent_with_charge': ion_mode_consistent,
        'mode_source': mode_source,
    }


def product_ion_hypotheses(record):
    """Create explicit plausible ion-state hypotheses for product fragments."""
    spec = parse_precursor_ion(record)
    mode, precursor_charge = spec['mode'], int(spec['charge'])
    delta = Counter({str(k): int(v) for k, v in spec['adduct_delta'].items()})
    raw = (spec['raw_precursor_type'] or '').upper()
    states = []

    # Unknown notation and isotope-selected precursors must not silently fall
    # through to the generic [F+H]+/[F-H]- assumption. Isotope placement among
    # fragment and neutral-loss atoms is not modeled by this annotator.
    if not spec['adduct_parsed'] or spec['isotope_offset']:
        return spec, states

    def add(label, atom_delta, charge, origin, priority):
        atom_delta = Counter({k: int(v) for k, v in atom_delta.items() if int(v)})
        key = (tuple(sorted(atom_delta.items())), int(charge))
        if charge and not any((tuple(sorted(x['atom_delta'].items())), x['charge']) == key
                              for x in states):
            if spec['molecule_multiplier'] > 1:
                origin = 'monomer_product_after_multimer_dissociation; ' + origin
            states.append({
                'ion_hypothesis': label,
                'atom_delta': atom_delta,
                'charge': int(charge),
                'origin': origin,
                'priority': int(priority),
                'precursor_molecule_multiplier': int(spec['molecule_multiplier']),
            })

    explicit_no_adduct = (
        spec['base_species'] is not None
        and not re.search(r'\[\s*\d*\s*(?:M|CAT|AN)([^\]]*)\]', raw, flags=re.I).group(1).strip()
    )
    if mode == 'positive':
        if explicit_no_adduct:
            # Preserve explicit no-adduct M/Cat notation as a charge-retaining ion.
            add('[F] charge-retaining molecular ion', Counter(),
                max(1, precursor_charge),
                f'explicit no-adduct {spec["base_species"]} ion', 0)
        elif 'NH4' in raw:
            # Ammonium adducts commonly yield protonated product ions after NH3 loss.
            add('[F+H]+; NH4 adduct deammoniated', Counter({'H': 1}), 1,
                'proton retained after ammonium-adduct dissociation', 0)
            add('[F+NH4]+; precursor adduct retained', delta, 1,
                'precursor adduct retained', 1)
        elif delta and all(k == 'H' and v > 0 for k, v in delta.items()):
            # Permit charge reduction of multiply protonated precursors.
            max_h = max(1, abs(precursor_charge))
            for charge in range(1, max_h + 1):
                label = '[F+H]+' if charge == 1 else f'[F+{charge}H]{charge}+'
                add(label, Counter({'H': charge}), charge,
                    'protonation state inherited or charge-reduced from precursor', charge - 1)
        elif delta:
            add('precursor adduct retained', delta, max(1, precursor_charge),
                'precursor adduct retained', 0)
        else:
            add('[F+H]+ fallback', Counter({'H': 1}), 1,
                'assumed protonation because precursor type is absent', 2)
    else:
        if explicit_no_adduct:
            add('[F] charge-retaining molecular ion', Counter(),
                min(-1, precursor_charge),
                f'explicit no-adduct {spec["base_species"]} ion', 0)
        elif delta == Counter({'H': -1}):
            add('[F-H]-', Counter({'H': -1}), -1,
                'deprotonated product ion', 0)
        elif any(token in raw for token in ('+CL', '+FA', '+HCOO', '+OAC', '+CH3COO')):
            # The carrier can leave before/after cleavage; keep both explanations.
            add('[F-H]-; anionic analyte product', Counter({'H': -1}), -1,
                'deprotonated product after adduct dissociation', 0)
            add('precursor anion adduct retained', delta, -1,
                'precursor adduct retained', 1)
        elif delta:
            add('precursor anion adduct retained', delta, min(-1, precursor_charge),
                'precursor adduct retained', 0)
        else:
            add('[F-H]- fallback', Counter({'H': -1}), -1,
                'assumed deprotonation because precursor type is absent', 2)
    return spec, states


def precursor_mass_check(record, parent_formula):
    spec = parse_precursor_ion(record)
    observed = record.get('precursor_mz')
    if observed is None or not spec['adduct_parsed']:
        return {'status': 'unavailable', 'reason': 'missing precursor m/z or unparsed adduct'}
    if spec['isotope_offset']:
        return {
            'status': 'unavailable',
            'reason': 'selected precursor isotopologue is not modeled',
            'isotope_offset': spec['isotope_offset'],
        }
    try:
        observed = float(observed)
        multiplier = int(spec['molecule_multiplier'])
        if multiplier < 1:
            raise ValueError('precursor molecule multiplier must be positive')
        counts = Counter({
            element: amount * multiplier
            for element, amount in parse_formula_counts(parent_formula).items()
        })
        mass_basis = 'parsed_precursor_type'
        precursor_delta = Counter({
            element: int(amount) for element, amount in spec['adduct_delta'].items()
        })
        if not spec['raw_precursor_type'] and not precursor_delta:
            precursor_delta['H'] = 1 if spec['charge'] > 0 else -1
            mass_basis = 'assumed_protonation_or_deprotonation_from_mode'
        for element, amount in precursor_delta.items():
            counts[element] += int(amount)
        if any(value < 0 for value in counts.values()):
            raise ValueError('adduct subtraction makes a negative formula count')
        theoretical = (formula_exact_mass(counts) - spec['charge'] * ELECTRON_MASS) / abs(spec['charge'])
        error_da = observed - theoretical
        error_ppm = error_da / theoretical * 1e6
        return {
            'status': 'mass_consistent' if abs(error_ppm) <= 20 else 'mass_mismatch',
            'observed_mz': observed,
            'calculated_mz': theoretical,
            'mass_error_da': error_da,
            'mass_error_ppm': error_ppm,
            'charge': spec['charge'],
            'molecule_multiplier': multiplier,
            'base_species': spec['base_species'],
            'adduct_delta_formula': format_formula_counts(precursor_delta),
            'mass_basis': mass_basis,
        }
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        return {'status': 'unavailable', 'reason': str(exc)}


def peak_rounding_tolerance(mz, cap_da):
    """Estimate half the printed m/z unit from preserved source text only."""
    if not isinstance(mz, str):
        return 0.0
    try:
        value = Decimal(mz)
        exponent = value.as_tuple().exponent
        # Decimal exponent is the signed power-of-ten precision, e.g. -2
        # for two displayed decimal places. The unit is therefore 10**exp.
        half_step = 0.5 * (10 ** exponent)
        return min(float(cap_da), float(half_step))
    except Exception:
        return 0.0


def effective_peak_tolerance(mz, raw_mz, ppm_tolerance, rounding_cap, rounding_aware=True):
    """Combine instrument ppm tolerance with the independent display-rounding error."""
    ppm_da = float(mz) * float(ppm_tolerance) / 1e6
    rounding_da = (
        peak_rounding_tolerance(raw_mz, rounding_cap)
        if rounding_aware and raw_mz is not None else 0.0
    )
    return ppm_da + rounding_da, rounding_da


def validate_full_atom_mapping(source, target, mapping):
    """Verify a complete element/isotope-preserving connectivity isomorphism."""
    if (source.GetNumAtoms() != target.GetNumAtoms()
            or source.GetNumBonds() != target.GetNumBonds()
            or len(mapping) != source.GetNumAtoms()
            or len(set(mapping)) != target.GetNumAtoms()):
        return False
    if rdMolDescriptors.CalcMolFormula(source) != rdMolDescriptors.CalcMolFormula(target):
        return False
    source_charge = sum(atom.GetFormalCharge() for atom in source.GetAtoms())
    target_charge = sum(atom.GetFormalCharge() for atom in target.GetAtoms())
    if source_charge != target_charge:
        return False
    for source_index, target_index in enumerate(mapping):
        source_atom = source.GetAtomWithIdx(source_index)
        target_atom = target.GetAtomWithIdx(int(target_index))
        if (source_atom.GetAtomicNum() != target_atom.GetAtomicNum()
                or source_atom.GetIsotope() != target_atom.GetIsotope()
                or source_atom.GetDegree() != target_atom.GetDegree()):
            return False
    for bond in source.GetBonds():
        if target.GetBondBetweenAtoms(
                int(mapping[bond.GetBeginAtomIdx()]),
                int(mapping[bond.GetEndAtomIdx()])) is None:
            return False
    return True


def source_atom_mapping_options(engine, smiles, max_matches=SOURCE_ATOM_MAPPING_MAX_MATCHES):
    """Return verified source-to-engine graph maps and explain any ambiguity."""
    if not isinstance(smiles, str):
        return (), 'unavailable', 'missing_smiles'
    cache_key = (engine.inchi, smiles)
    if cache_key in _SOURCE_ATOM_MAPPING_CACHE:
        _SOURCE_ATOM_MAPPING_CACHE.move_to_end(cache_key)
        return _SOURCE_ATOM_MAPPING_CACHE[cache_key]

    source = Chem.MolFromSmiles(smiles)
    if source is None:
        result = ((), 'unavailable', 'invalid_smiles')
    else:
        Chem.RemoveStereochemistry(source)
        target = engine.mol
        if (source.GetNumAtoms() != target.GetNumAtoms()
                or source.GetNumBonds() != target.GetNumBonds()
                or rdMolDescriptors.CalcMolFormula(source)
                != rdMolDescriptors.CalcMolFormula(target)):
            result = ((), 'unavailable', 'atom_bond_or_formula_mismatch')
        else:
            truncated = False
            method = 'connectivity_only'

            def collect_matches(query):
                nonlocal truncated
                try:
                    matches = target.GetSubstructMatches(
                        query, uniquify=False, useChirality=False,
                        maxMatches=max_matches + 1,
                    )
                except Exception:
                    return []
                if len(matches) > max_matches:
                    truncated = True
                valid = []
                seen = set()
                for match in matches:
                    mapping = tuple(int(index) for index in match)
                    if mapping in seen or not validate_full_atom_mapping(source, target, mapping):
                        continue
                    seen.add(mapping)
                    valid.append(mapping)
                if len(valid) > max_matches:
                    valid = valid[:max_matches]
                return valid

            query_rw = Chem.RWMol()
            for atom in source.GetAtoms():
                isotope = atom.GetIsotope()
                atom_smarts = (
                    f'[{isotope}#{atom.GetAtomicNum()}]'
                    if isotope else f'[#{atom.GetAtomicNum()}]'
                )
                query_atom = Chem.AtomFromSmarts(atom_smarts)
                if query_atom is None:
                    query_rw = None
                    break
                query_rw.AddAtom(query_atom)
            mappings = []
            if query_rw is not None:
                for bond in source.GetBonds():
                    query_rw.AddBond(
                        bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(),
                        Chem.BondType.UNSPECIFIED,
                    )
                mappings = collect_matches(query_rw.GetMol())

            if not mappings:
                result = ((), 'unavailable', method)
            elif truncated:
                result = (tuple(mappings), 'mapping_search_truncated', method)
            elif len(mappings) == 1:
                result = (tuple(mappings), 'unique', method)
            else:
                result = (tuple(mappings), 'ambiguous_symmetry', method)

    _SOURCE_ATOM_MAPPING_CACHE[cache_key] = result
    while len(_SOURCE_ATOM_MAPPING_CACHE) > SOURCE_ATOM_MAPPING_CACHE_SIZE:
        _SOURCE_ATOM_MAPPING_CACHE.popitem(last=False)
    return result


def invert_source_mappings(source_mappings):
    return tuple(
        {engine_index: source_index for source_index, engine_index in enumerate(mapping)}
        for mapping in source_mappings
    )


def map_engine_atom_set(atom_indices, engine_to_source_maps, mapping_status):
    """Map an atom set only when every valid full-graph map agrees on the set."""
    if not engine_to_source_maps:
        return None, mapping_status
    if mapping_status == 'mapping_search_truncated':
        return None, mapping_status
    variants = {
        tuple(sorted(mapping[index] for index in atom_indices if index in mapping))
        for mapping in engine_to_source_maps
    }
    if len(variants) != 1:
        return None, 'ambiguous_symmetry'
    mapped = next(iter(variants))
    if len(engine_to_source_maps) == 1:
        return list(mapped), 'unique'
    return list(mapped), 'unique_atom_set_across_symmetry'


def map_engine_bonds_to_source(bonds, engine_to_source_maps, mapping_status):
    """Map bond endpoints only if all valid atom maps give the same bond set."""
    if not engine_to_source_maps:
        return None, mapping_status
    if mapping_status == 'mapping_search_truncated':
        return None, mapping_status
    mapped_options = []
    signatures = []
    for mapping in engine_to_source_maps:
        rows = []
        for bond in bonds:
            begin = mapping.get(int(bond['begin']))
            end = mapping.get(int(bond['end']))
            if begin is None or end is None:
                return None, 'unavailable'
            rows.append({
                'bond_index_upstream': int(bond['bond_index']),
                'begin_atom_index': int(begin),
                'end_atom_index': int(end),
                'bond_type': bond['bond_type'],
                'bond_order': float(bond['bond_order']),
            })
        mapped_options.append(rows)
        signatures.append(tuple(sorted(
            (min(row['begin_atom_index'], row['end_atom_index']),
             max(row['begin_atom_index'], row['end_atom_index']),
             row['bond_type'], row['bond_order'])
            for row in rows
        )))
    if any(signature != signatures[0] for signature in signatures[1:]):
        return None, 'ambiguous_symmetry'
    status = 'unique' if len(mapped_options) == 1 else 'unique_bond_set_across_symmetry'
    return mapped_options[0], status


def aromatic_normalized_molecule(engine):
    """Restore aromatic flags on a copy while keeping engine atom indices stable."""
    cache_key = engine.inchi
    if cache_key in _AROMATIC_MOL_CACHE:
        _AROMATIC_MOL_CACHE.move_to_end(cache_key)
        return _AROMATIC_MOL_CACHE[cache_key]
    molecule = Chem.Mol(engine.mol)
    try:
        Chem.SanitizeMol(molecule)
        result = (molecule, True)
    except Exception:
        result = (Chem.Mol(engine.mol), False)
    _AROMATIC_MOL_CACHE[cache_key] = result
    while len(_AROMATIC_MOL_CACHE) > AROMATIC_MOL_CACHE_SIZE:
        _AROMATIC_MOL_CACHE.popitem(last=False)
    return result


def fragment_formula_signature(engine, atom_indices):
    """Reproduce the upstream atom-retention formula for an atom mask."""
    counts = Counter()
    atom_hs = getattr(engine, 'atom_hs', None)
    for index in atom_indices:
        index = int(index)
        atom = engine.mol.GetAtomWithIdx(index)
        counts[atom.GetSymbol()] += 1
        hydrogen_count = (
            int(atom_hs[index]) if atom_hs is not None
            else int(atom.GetNumImplicitHs() + atom.GetNumExplicitHs())
        )
        counts['H'] += hydrogen_count
    return tuple(sorted((element, int(amount)) for element, amount in counts.items() if amount))


def occurrence_bond_signature(bond):
    if bond.GetIsAromatic():
        return ('aromatic',)
    return (str(bond.GetBondType()), float(bond.GetBondTypeAsDouble()))


def fragment_occurrences(engine, atom_indices, source_mapping_options=(),
                         source_mapping_status='unavailable', max_occurrences=200):
    """Find induced connectivity matches and their occurrence-specific bonds."""
    atom_indices = [int(i) for i in atom_indices]
    local = {source_index: i for i, source_index in enumerate(atom_indices)}
    matching_mol, aromatic_normalized = aromatic_normalized_molecule(engine)
    query_rw = Chem.RWMol()
    for source_index in atom_indices:
        source_atom = matching_mol.GetAtomWithIdx(source_index)
        query_atom = Chem.Atom(source_atom.GetAtomicNum())
        query_atom.SetFormalCharge(source_atom.GetFormalCharge())
        query_atom.SetIsotope(source_atom.GetIsotope())
        query_atom.SetIsAromatic(source_atom.GetIsAromatic())
        query_atom.SetNoImplicit(True)
        query_rw.AddAtom(query_atom)
    expected_edges = {}
    for bond in matching_mol.GetBonds():
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if left in local and right in local:
            edge = tuple(sorted((local[left], local[right])))
            expected_edges[edge] = occurrence_bond_signature(bond)
            query_rw.AddBond(edge[0], edge[1], bond.GetBondType())
    cap = max(1, int(max_occurrences))
    occurrence_search_error = None
    raw_matches = ()
    try:
        raw_matches = matching_mol.GetSubstructMatches(
            query_rw.GetMol(), uniquify=True, useChirality=False,
            maxMatches=cap + 1,
        )
    except Exception as exc:
        occurrence_search_error = f'{type(exc).__name__}: {exc}'
    raw_search_truncated = len(raw_matches) > cap
    matches = []
    expected_formula = fragment_formula_signature(engine, atom_indices)
    for match in raw_matches:
        if len(match) != len(atom_indices):
            continue
        target_to_query = {int(target): query for query, target in enumerate(match)}
        actual_edges = {}
        inside = set(target_to_query)
        for bond in matching_mol.GetBonds():
            begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if begin in inside and end in inside:
                edge = tuple(sorted((target_to_query[begin], target_to_query[end])))
                actual_edges[edge] = occurrence_bond_signature(bond)
        if (actual_edges == expected_edges
                and fragment_formula_signature(engine, match) == expected_formula):
            matches.append(tuple(int(index) for index in match))
        if len(matches) > cap:
            raw_search_truncated = True
            break
    if len(matches) > cap:
        matches = matches[:cap]
    if not matches:
        matches = [tuple(atom_indices)]
        occurrence_search_status = (
            'representative_only_fallback_after_search_error'
            if occurrence_search_error
            else 'representative_only_fallback_no_compatible_match'
        )
    elif raw_search_truncated:
        occurrence_search_status = 'truncated'
    else:
        occurrence_search_status = 'complete'
    occurrences = []
    seen = set()
    engine_to_source_maps = invert_source_mappings(source_mapping_options)
    for match in matches[:cap]:
        mask = tuple(sorted(int(i) for i in match))
        if mask in seen:
            continue
        seen.add(mask)
        inside = set(mask)
        internal_bonds, boundary_bonds = [], []
        for bond in engine.mol.GetBonds():
            begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            in_begin, in_end = begin in inside, end in inside
            entry = {
                'bond_index': int(bond.GetIdx()),
                'begin': int(begin),
                'end': int(end),
                'bond_type': str(bond.GetBondType()),
                'bond_order': float(bond.GetBondTypeAsDouble()),
            }
            if in_begin and in_end:
                internal_bonds.append(entry)
            elif in_begin != in_end:
                boundary_bonds.append(entry)
        source_indices, atom_mapping_status = map_engine_atom_set(
            mask, engine_to_source_maps, source_mapping_status,
        )
        internal_bond_indices = [b['bond_index'] for b in internal_bonds]
        boundary_bond_indices = [b['bond_index'] for b in boundary_bonds]

        internal_original, internal_mapping_status = map_engine_bonds_to_source(
            internal_bonds, engine_to_source_maps, source_mapping_status,
        )
        boundary_original, boundary_mapping_status = map_engine_bonds_to_source(
            boundary_bonds, engine_to_source_maps, source_mapping_status,
        )

        occurrences.append({
            'occurrence_index': len(occurrences),
            'atom_indices_upstream': list(mask),
            'atom_mask_decimal': str(sum(1 << i for i in mask)),
            'atom_indices_original_smiles': source_indices,
            'atom_indices_original_smiles_status': atom_mapping_status,
            'internal_bond_indices': internal_bond_indices,
            'boundary_bond_indices': boundary_bond_indices,
            'internal_bonds': internal_bonds,
            'boundary_bonds': boundary_bonds,
            'internal_bonds_original_smiles': internal_original,
            'internal_bonds_original_smiles_status': internal_mapping_status,
            'boundary_bonds_original_smiles': boundary_original,
            'boundary_bonds_original_smiles_status': boundary_mapping_status,
            'boundary_bond_count': len(boundary_bonds),
        })
    return {
        'candidate_occurrences': occurrences,
        'occurrence_count_found': len(matches),
        'occurrence_count_is_lower_bound': (
            raw_search_truncated or occurrence_search_status.startswith('representative_only_')
        ),
        'occurrences_truncated': raw_search_truncated,
        'occurrence_search_status': occurrence_search_status,
        'occurrence_search_error': occurrence_search_error,
        'occurrence_search_basis': (
            'induced_element_isotope_charge_bond_order_and_formula'
            if not aromatic_normalized else
            'induced_element_isotope_charge_formula_with_aromatic_bond_normalization'
        ),
        'aromatic_normalization_applied': aromatic_normalized,
    }


def subgraph_smiles(engine, atom_indices):
    try:
        return Chem.MolFragmentToSmiles(
            engine.mol, atomsToUse=[int(i) for i in atom_indices],
            canonical=True, isomericSmiles=False,
            allHsExplicit=True, allBondsExplicit=True)
    except Exception:
        return None


def _normalized_formula_counts(counts):
    return Counter({str(element): int(amount) for element, amount in counts.items()
                    if int(amount)})


def build_fragment_product_structure(engine, atom_indices, hydrogen_changes=None,
                                     bond_order_changes=None):
    """Build and valence-check a mapped heavy-atom product hypothesis.

    Hydrogens remain attached to their parent heavy atoms as explicit counts;
    `hydrogen_changes` records the event's net H edit on the retained ion.
    This is a candidate structure check, not a gas-phase energy calculation.
    """
    hydrogen_changes = {int(k): int(v) for k, v in (hydrogen_changes or {}).items()}
    bond_order_changes = {
        tuple(sorted((int(k[0]), int(k[1])))): v
        for k, v in (bond_order_changes or {}).items()
    }
    atom_indices = sorted({int(index) for index in atom_indices})
    if not atom_indices:
        return {'status': 'empty_product_graph'}
    local_index = {source: local for local, source in enumerate(atom_indices)}
    rw = Chem.RWMol()
    for source_index in atom_indices:
        source_atom = engine.mol.GetAtomWithIdx(source_index)
        product_atom = Chem.Atom(source_atom)
        product_hs = int(engine.atom_hs[source_index]) + hydrogen_changes.get(source_index, 0)
        if product_hs < 0:
            return {'status': 'negative_product_hydrogen_count'}
        product_atom.SetNumExplicitHs(product_hs)
        product_atom.SetNoImplicit(True)
        rw.AddAtom(product_atom)
    for bond in engine.mol.GetBonds():
        begin, end = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
        if begin not in local_index or end not in local_index:
            continue
        pair = tuple(sorted((begin, end)))
        bond_type = bond_order_changes.get(pair, bond.GetBondType())
        rw.AddBond(local_index[begin], local_index[end], bond_type)
    try:
        product = rw.GetMol()
        Chem.SanitizeMol(product)
        formula = rdMolDescriptors.CalcMolFormula(product)
        counts = _normalized_formula_counts(parse_formula_counts(formula))
        smiles = Chem.MolToSmiles(product, canonical=True, isomericSmiles=False)
    except Exception as exc:
        return {
            'status': 'rdkit_sanitization_failed',
            'error_type': type(exc).__name__,
        }
    return {
        'status': 'rdkit_sanitized',
        'formula': formula,
        'formula_counts': counts,
        'smiles': smiles,
    }


def _event_id(molecule_identity, rule_id, atom_indices, boundary_bond_index, hydrogen_delta,
              graph_edits):
    payload = json.dumps({
        'molecule_identity': str(molecule_identity),
        'rule_id': rule_id,
        'atom_indices': sorted(int(index) for index in atom_indices),
        'boundary_bond_index': boundary_bond_index,
        'hydrogen_delta': int(hydrogen_delta),
        'graph_edits': graph_edits,
    }, sort_keys=True, separators=(',', ':'))
    return blake2b(payload.encode('utf-8'), digest_size=12).hexdigest()


def fragment_chemical_events(engine, fragment, settings, ion_mode):
    """Return direct, adjacent H-transfer, and gated McLafferty hypotheses."""
    atom_indices, _ = engine.get_present_atoms(fragment.frag)
    atom_indices = sorted(int(index) for index in atom_indices)
    inside = set(atom_indices)
    base_counts = _normalized_formula_counts(parse_formula_counts(fragment.form))
    events = [{
        'event_id': _event_id(engine.inchi, 'direct_subgraph_v1', atom_indices, None, 0, []),
        'chemical_event_type': 'direct_topology_fragment',
        'candidate_evidence_tier': 'direct_subgraph_hypothesis',
        'evidence_tier_priority': 0,
        'event_rule_id': 'direct_subgraph_v1',
        'hydrogen_shift': 0,
        'hydrogen_transfer': None,
        'graph_edits': [],
        'candidate_product_smiles': None,
        'candidate_product_formula': fragment.form,
        'candidate_product_structure_status': 'topology_subgraph_only',
        'complementary_product_formula': None,
        'complementary_product_smiles': None,
        'complementary_product_structure_status': 'not_modeled_for_direct_candidate',
        'formula_balance_status': 'not_applicable_direct_candidate',
    }]
    boundaries = []
    for bond in engine.mol.GetBonds():
        begin, end = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
        if (begin in inside) != (end in inside):
            in_atom, out_atom = (begin, end) if begin in inside else (end, begin)
            boundaries.append((bond, in_atom, out_atom))
    if len(boundaries) != 1:
        return events

    boundary_bond, inside_atom, outside_atom = boundaries[0]
    boundary_index = int(boundary_bond.GetIdx())
    complement_indices = sorted(set(range(engine.natoms)) - inside)
    complement_base_counts = _normalized_formula_counts(Counter(dict(
        fragment_formula_signature(engine, complement_indices),
    ))) if complement_indices else Counter()

    if settings.get('hydrogen_transfer_hypotheses', True):
        transfer_directions = (
            (outside_atom, inside_atom, 1, 'complement_to_ion'),
            (inside_atom, outside_atom, -1, 'ion_to_complement'),
        )
        for donor, acceptor, hydrogen_delta, direction in transfer_directions:
            if int(engine.atom_hs[donor]) < 1:
                continue
            edited_atom = acceptor if hydrogen_delta > 0 else donor
            hydrogen_changes = {edited_atom: hydrogen_delta}
            product = build_fragment_product_structure(
                engine, atom_indices, hydrogen_changes=hydrogen_changes,
            )
            complement_edited_atom = donor if hydrogen_delta > 0 else acceptor
            complement_product = build_fragment_product_structure(
                engine, complement_indices,
                hydrogen_changes={complement_edited_atom: -hydrogen_delta},
            )
            expected_counts = _adjust_formula_counts(base_counts, 'H', hydrogen_delta)
            expected_complement_counts = _adjust_formula_counts(
                complement_base_counts, 'H', -hydrogen_delta,
            )
            if (product['status'] != 'rdkit_sanitized'
                    or product['formula_counts'] != _normalized_formula_counts(expected_counts)
                    or complement_product['status'] != 'rdkit_sanitized'
                    or complement_product['formula_counts']
                    != _normalized_formula_counts(expected_complement_counts)):
                continue
            transfer = {
                'direction': direction,
                'hydrogen_species': 'unresolved_h_atom_vs_proton',
                'source_atom_index': int(donor),
                'destination_atom_index': int(acceptor),
                'source_hydrogens_before': int(engine.atom_hs[donor]),
                'transferred_hydrogen_count': 1,
                'source_hydrogen_atom_index': None,
                'boundary_bond_index': boundary_index,
                'retained_product_delta_h': hydrogen_delta,
                'complementary_product_delta_h': -hydrogen_delta,
                'charge_localization_status': 'not_modeled_by_hydrogen_transfer_rule',
            }
            edits = [{
                'operation': 'transfer_hydrogen_across_cleaved_bond',
                **transfer,
                'retained_ion_delta_h': hydrogen_delta,
            }]
            rule_id = 'adjacent_boundary_h_transfer_v1'
            events.append({
                'event_id': _event_id(engine.inchi, rule_id, atom_indices, boundary_index,
                                      hydrogen_delta, edits),
                'chemical_event_type': 'local_hydrogen_transfer',
                'candidate_evidence_tier': 'local_transfer_rule_hypothesis',
                'evidence_tier_priority': 1,
                'event_rule_id': rule_id,
                'hydrogen_shift': hydrogen_delta,
                'hydrogen_transfer': transfer,
                'graph_edits': edits,
                'candidate_product_smiles': product['smiles'],
                'candidate_product_formula': product['formula'],
                'candidate_product_structure_status': product['status'],
                'complementary_product_formula': complement_product['formula'],
                'complementary_product_smiles': complement_product['smiles'],
                'complementary_product_structure_status': complement_product['status'],
                'formula_balance_status': 'balanced_across_cleavage_products',
            })

    if settings.get('mclafferty_rearrangement', True) and ion_mode == 'positive':
        for carbonyl_carbon in atom_indices:
            carbonyl_atom = engine.mol.GetAtomWithIdx(carbonyl_carbon)
            if carbonyl_atom.GetSymbol() != 'C':
                continue
            for oxygen in carbonyl_atom.GetNeighbors():
                oxygen_index = int(oxygen.GetIdx())
                co_bond = engine.mol.GetBondBetweenAtoms(carbonyl_carbon, oxygen_index)
                if (oxygen.GetSymbol() != 'O' or oxygen_index not in inside
                        or co_bond is None or co_bond.GetBondTypeAsDouble() != 2.0):
                    continue
                for alpha in carbonyl_atom.GetNeighbors():
                    alpha_index = int(alpha.GetIdx())
                    ca_bond = engine.mol.GetBondBetweenAtoms(carbonyl_carbon, alpha_index)
                    if (alpha.GetSymbol() != 'C' or alpha_index not in inside
                            or ca_bond is None or ca_bond.GetBondTypeAsDouble() != 1.0):
                        continue
                    if alpha_index != inside_atom:
                        continue
                    beta_index = outside_atom
                    beta = engine.mol.GetAtomWithIdx(beta_index)
                    ab_bond = engine.mol.GetBondBetweenAtoms(alpha_index, beta_index)
                    if (beta.GetSymbol() != 'C' or ab_bond is None
                            or ab_bond.GetBondTypeAsDouble() != 1.0):
                        continue
                    for gamma in beta.GetNeighbors():
                        gamma_index = int(gamma.GetIdx())
                        bg_bond = engine.mol.GetBondBetweenAtoms(beta_index, gamma_index)
                        if (gamma_index in (alpha_index, carbonyl_carbon)
                                or gamma_index in inside or gamma.GetSymbol() != 'C'
                                or bg_bond is None or bg_bond.GetBondTypeAsDouble() != 1.0
                                or int(engine.atom_hs[gamma_index]) < 1):
                            continue
                        changes = {oxygen_index: 1}
                        order_changes = {
                            (carbonyl_carbon, oxygen_index): Chem.rdchem.BondType.SINGLE,
                            (carbonyl_carbon, alpha_index): Chem.rdchem.BondType.DOUBLE,
                        }
                        product = build_fragment_product_structure(
                            engine, atom_indices, hydrogen_changes=changes,
                            bond_order_changes=order_changes,
                        )
                        complement_product = build_fragment_product_structure(
                            engine, complement_indices,
                            hydrogen_changes={gamma_index: -1},
                            bond_order_changes={
                                (beta_index, gamma_index): Chem.rdchem.BondType.DOUBLE,
                            },
                        )
                        expected_counts = _adjust_formula_counts(base_counts, 'H', 1)
                        expected_complement_counts = _adjust_formula_counts(
                            complement_base_counts, 'H', -1,
                        )
                        if (product['status'] != 'rdkit_sanitized'
                                or product['formula_counts'] != _normalized_formula_counts(expected_counts)
                                or complement_product['status'] != 'rdkit_sanitized'
                                or complement_product['formula_counts']
                                != _normalized_formula_counts(expected_complement_counts)):
                            continue
                        transfer = {
                            'direction': 'gamma_to_carbonyl_oxygen',
                            'hydrogen_species': 'gamma_hydrogen_atom',
                            'source_atom_index': gamma_index,
                            'destination_atom_index': oxygen_index,
                            'source_hydrogens_before': int(engine.atom_hs[gamma_index]),
                            'transferred_hydrogen_count': 1,
                            'source_hydrogen_atom_index': None,
                            'boundary_bond_index': boundary_index,
                            'retained_product_delta_h': 1,
                            'complementary_product_delta_h': -1,
                            'charge_localization_status': 'not_modeled_by_motif_rule',
                        }
                        edits = [
                            {'operation': 'cleave_bond', 'bond_index': boundary_index,
                             'atom_indices': [alpha_index, beta_index]},
                            {'operation': 'transfer_gamma_hydrogen', **transfer},
                            {'operation': 'change_bond_order',
                             'atom_indices': [carbonyl_carbon, oxygen_index],
                             'from_order': 2.0, 'to_order': 1.0},
                            {'operation': 'change_bond_order',
                             'atom_indices': [carbonyl_carbon, alpha_index],
                             'from_order': 1.0, 'to_order': 2.0},
                            {'operation': 'change_bond_order_in_complement',
                             'atom_indices': [beta_index, gamma_index],
                             'from_order': 1.0, 'to_order': 2.0},
                        ]
                        rule_id = 'mclafferty_gamma_h_transfer_v1'
                        events.append({
                            'event_id': _event_id(
                                engine.inchi, rule_id, atom_indices, boundary_index, 1, edits,
                            ),
                            'chemical_event_type': 'mclafferty_rearrangement',
                            'candidate_evidence_tier': 'motif_supported_rearrangement_hypothesis',
                            'evidence_tier_priority': 2,
                            'event_rule_id': rule_id,
                            'hydrogen_shift': 1,
                            'hydrogen_transfer': transfer,
                            'graph_edits': edits,
                            'candidate_product_smiles': product['smiles'],
                            'candidate_product_formula': product['formula'],
                            'candidate_product_structure_status': product['status'],
                            'complementary_product_formula': complement_product['formula'],
                            'complementary_product_smiles': complement_product['smiles'],
                            'complementary_product_structure_status': complement_product['status'],
                            'formula_balance_status': 'balanced_across_cleavage_products',
                        })
    return events


def build_msms_mass_index(engine, record, settings):
    """Build exact m/z hypotheses for direct and chemical-event variants."""
    precursor, ion_states = product_ion_hypotheses(record)
    cache_key = (
        engine.inchi,
        precursor['base_species'],
        int(precursor['molecule_multiplier']),
        int(precursor['isotope_offset']),
        tuple((state['ion_hypothesis'], tuple(sorted(state['atom_delta'].items())),
               state['charge'], state['origin']) for state in ion_states),
        bool(settings.get('hydrogen_transfer_hypotheses', True)),
        bool(settings.get('mclafferty_rearrangement', True)),
    )
    if cache_key in _MSMS_INDEX_CACHE:
        _MSMS_INDEX_CACHE.move_to_end(cache_key)
        return precursor, ion_states, _MSMS_INDEX_CACHE[cache_key]
    entries = []
    ion_mode = parse_precursor_ion(record)['mode']
    for frag_hash, fragment in engine.frag_to_entry.items():
        try:
            base_counts = parse_formula_counts(fragment.form)
            base_mass = formula_exact_mass(base_counts)
            atom_indices, _ = engine.get_present_atoms(fragment.frag)
            node_smiles = subgraph_smiles(engine, atom_indices)
            internal_bond_indices = [
                int(b.GetIdx()) for b in engine.mol.GetBonds()
                if b.GetBeginAtomIdx() in atom_indices and b.GetEndAtomIdx() in atom_indices
            ]
            boundary_bond_indices = [
                int(b.GetIdx()) for b in engine.mol.GetBonds()
                if (b.GetBeginAtomIdx() in atom_indices) != (b.GetEndAtomIdx() in atom_indices)
            ]
            _, weighted_cut_score = engine.score_fragment(fragment.frag)
            chemical_events = fragment_chemical_events(
                engine, fragment, settings, ion_mode,
            )
            for event in chemical_events:
                product_counts = Counter(base_counts)
                product_counts['H'] += int(event['hydrogen_shift'])
                if any(value < 0 for value in product_counts.values()):
                    continue
                for ion_state in ion_states:
                    ion_counts = Counter(product_counts)
                    for element, amount in ion_state['atom_delta'].items():
                        ion_counts[element] += int(amount)
                    if any(value < 0 for value in ion_counts.values()):
                        continue
                    ion_formula = format_formula_counts(ion_counts)
                    ion_mass = formula_exact_mass(ion_counts) - ion_state['charge'] * ELECTRON_MASS
                    theoretical_mz = ion_mass / abs(ion_state['charge'])
                    if theoretical_mz <= 0 or not math.isfinite(theoretical_mz):
                        continue
                    is_parent_graph = (
                        len(atom_indices) == engine.natoms
                        and int(precursor['molecule_multiplier']) == 1
                    )
                    entries.append({
                        'theoretical_mz': float(theoretical_mz),
                        'frag_hash': str(frag_hash),
                        'base_formula': fragment.form,
                        'candidate_product_formula': event['candidate_product_formula'],
                        'ion_formula': ion_formula,
                        'neutral_fragment_mass': float(base_mass),
                        'ion_hypothesis': ion_state['ion_hypothesis'],
                        'ion_charge': int(ion_state['charge']),
                        'ion_state_origin': ion_state['origin'],
                        'ion_state_priority': int(ion_state['priority']),
                        'precursor_molecule_multiplier': int(
                            precursor['molecule_multiplier']),
                        'candidate_role': 'precursor' if is_parent_graph else 'fragment',
                        'fragment_is_precursor_graph': is_parent_graph,
                        'atom_mask_decimal': str(int(fragment.frag)),
                        'atom_indices_upstream': [int(i) for i in atom_indices],
                        'fragment_smiles': node_smiles,
                        'candidate_product_smiles': event['candidate_product_smiles'],
                        'candidate_product_structure_status': event['candidate_product_structure_status'],
                        'complementary_product_formula': event['complementary_product_formula'],
                        'complementary_product_smiles': event['complementary_product_smiles'],
                        'complementary_product_structure_status': event['complementary_product_structure_status'],
                        'formula_balance_status': event['formula_balance_status'],
                        'chemical_event_type': event['chemical_event_type'],
                        'candidate_evidence_tier': event['candidate_evidence_tier'],
                        'evidence_tier_priority': int(event['evidence_tier_priority']),
                        'event_rule_id': event['event_rule_id'],
                        'event_id': event['event_id'],
                        'charge_localization_status': (
                            event['hydrogen_transfer']['charge_localization_status']
                            if event['hydrogen_transfer'] else 'not_modeled'
                        ),
                        'hydrogen_transfer': event['hydrogen_transfer'],
                        'graph_edits': event['graph_edits'],
                        'internal_bond_indices': internal_bond_indices,
                        'boundary_bond_indices': boundary_bond_indices,
                        'boundary_bond_count': len(boundary_bond_indices),
                        'tree_depth': int(fragment.tree_depth),
                        'upstream_max_broken': int(fragment.max_broken),
                        'weighted_cut_score': float(weighted_cut_score),
                        'parent_hashes': list(fragment.parent_hashes),
                        'parent_atom_removed_indices': [int(i) for i in fragment.parent_ind_removed],
                        'formal_charge_in_fragment': int(sum(
                            engine.mol.GetAtomWithIdx(int(i)).GetFormalCharge()
                            for i in atom_indices)),
                        'hydrogen_shift': int(event['hydrogen_shift']),
                        'isotope_shift': 0,
                        'is_verified_fragment_structure': False,
                    })
        except Exception:
            # One malformed node must not invalidate every other candidate.
            continue
    if int(precursor['molecule_multiplier']) > 1:
        multiplier = int(precursor['molecule_multiplier'])
        root = next(
            (fragment for fragment in engine.frag_to_entry.values()
             if fragment.tree_depth == 0),
            None,
        )
        if root is not None:
            try:
                aggregate_counts = Counter({
                    element: amount * multiplier
                    for element, amount in parse_formula_counts(root.form).items()
                })
                parent_counts = aggregate_counts.copy()
                for element, amount in precursor['adduct_delta'].items():
                    parent_counts[element] += int(amount)
                if any(value < 0 for value in parent_counts.values()):
                    raise ValueError('multimer adduct makes a negative formula count')
                charge = int(precursor['charge'])
                aggregate_formula = format_formula_counts(aggregate_counts)
                ion_formula = format_formula_counts(parent_counts)
                neutral_mass = formula_exact_mass(aggregate_counts)
                theoretical_mz = (
                    formula_exact_mass(parent_counts) - charge * ELECTRON_MASS
                ) / abs(charge)
                atom_indices, _ = engine.get_present_atoms(root.frag)
                root_mask = int(root.frag)
                rule_id = 'explicit_multimer_precursor_v1'
                edits = [{
                    'operation': 'aggregate_parent_formula',
                    'molecule_multiplier': multiplier,
                    'base_species': precursor['base_species'],
                }]
                entries.append({
                    'theoretical_mz': float(theoretical_mz),
                    'frag_hash': str(engine.wl_hash(root.frag)),
                    'base_formula': root.form,
                    'candidate_product_formula': aggregate_formula,
                    'ion_formula': ion_formula,
                    'neutral_fragment_mass': float(neutral_mass),
                    'ion_hypothesis': precursor['raw_precursor_type'],
                    'ion_charge': charge,
                    'ion_state_origin': (
                        'explicit_multimer_precursor; aggregate mass hypothesis '
                        'with a single-monomer graph'
                    ),
                    'ion_state_priority': 0,
                    'precursor_molecule_multiplier': multiplier,
                    'candidate_role': 'precursor',
                    'fragment_is_precursor_graph': False,
                    'atom_mask_decimal': str(root_mask),
                    'atom_indices_upstream': [int(i) for i in atom_indices],
                    'fragment_smiles': engine.smiles,
                    'candidate_product_smiles': None,
                    'candidate_product_structure_status': (
                        'multimer_aggregate_mass_only_graph_not_explicitly_modeled'
                    ),
                    'complementary_product_formula': None,
                    'complementary_product_smiles': None,
                    'complementary_product_structure_status': (
                        'not_applicable_precursor_candidate'
                    ),
                    'formula_balance_status': 'not_applicable_precursor_candidate',
                    'chemical_event_type': 'multimer_precursor_ion',
                    'candidate_evidence_tier': 'explicit_multimer_precursor_hypothesis',
                    'evidence_tier_priority': 0,
                    'event_rule_id': rule_id,
                    'event_id': _event_id(
                        engine.inchi, rule_id, atom_indices, None, 0, edits,
                    ),
                    'charge_localization_status': 'not_applicable_precursor_candidate',
                    'hydrogen_transfer': None,
                    'graph_edits': edits,
                    'internal_bond_indices': [
                        int(b.GetIdx()) for b in engine.mol.GetBonds()
                    ],
                    'boundary_bond_indices': [],
                    'boundary_bond_count': 0,
                    'tree_depth': 0,
                    'upstream_max_broken': 0,
                    'weighted_cut_score': 0.0,
                    'parent_hashes': [],
                    'parent_atom_removed_indices': [],
                    'formal_charge_in_fragment': int(sum(
                        engine.mol.GetAtomWithIdx(int(i)).GetFormalCharge()
                        for i in atom_indices
                    )),
                    'hydrogen_shift': 0,
                    'isotope_shift': 0,
                    'is_verified_fragment_structure': False,
                })
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                pass
    entries.sort(key=lambda x: x['theoretical_mz'])
    _MSMS_INDEX_CACHE[cache_key] = entries
    while len(_MSMS_INDEX_CACHE) > 2:
        _MSMS_INDEX_CACHE.popitem(last=False)
    return precursor, ion_states, entries


def json_default(value):
    """Convert NumPy scalars without truncating arbitrarily large atom masks."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Cannot serialize {type(value).__name__}')


def dumps(value):
    return json.dumps(value, ensure_ascii=False, default=json_default,
                      separators=(',', ':'), allow_nan=False)


def pack(value):
    return gzip.compress(dumps(value).encode('utf-8'), compresslevel=3, mtime=0)


def unpack(blob):
    return json.loads(gzip.decompress(blob))


class RawJSONFloat(float):
    """Float that retains the exact numeric token read from JSON."""
    def __new__(cls, token):
        value = super().__new__(cls, token)
        value.raw_text = token
        return value


class RawJSONInt(int):
    """Integer that retains the exact numeric token read from JSON."""
    def __new__(cls, token):
        value = super().__new__(cls, token)
        value.raw_text = token
        return value


def raw_peak_mz(peak):
    if isinstance(peak, dict):
        explicit = peak.get('mz_raw')
        if isinstance(explicit, str):
            return explicit
        mz = peak.get('mz')
    elif isinstance(peak, (list, tuple)) and peak:
        mz = peak[0]
    else:
        return None
    return getattr(mz, 'raw_text', None)


def raw_peak_mz_list(peaks):
    if not isinstance(peaks, list):
        return None
    values = [raw_peak_mz(peak) for peak in peaks]
    return values if any(value is not None for value in values) else None


def strict_loads(text):
    def reject_constant(value):
        raise ValueError(f'Non-standard JSON number: {value}')
    return json.loads(
        text, parse_constant=reject_constant, parse_float=RawJSONFloat,
        parse_int=RawJSONInt,
    )


@contextmanager
def time_budget(seconds):
    """On Linux, abort a whole failed task; never silently truncate a DAG."""
    if seconds <= 0 or not hasattr(signal, 'SIGALRM'):
        yield
        return
    def expired(*_):
        raise TimeoutError(f'Task exceeded {seconds:g} seconds; no partial DAG saved')
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def canonicalize(smiles):
    """Index structures without stereochemistry, retaining charge and isotope tags.

    This is an input adapter, not a neutralization/desalting procedure. The
    original SMILES remains in the aliases table and in each input record.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError('Missing or non-string SMILES')
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError('RDKit cannot parse a non-empty molecule from SMILES')
    Chem.RemoveStereochemistry(mol)
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    return hashlib.sha256(canonical.encode()).hexdigest(), canonical


def make_params(settings):
    return FragmentationParams(
        max_tree_depth=settings['max_tree_depth'],
        max_broken_bonds=settings['max_broken_bonds'],
        num_h_shifts=0,
        detect_isotope_patterns=False,
        min_isotope_intensity=0.01,
    )


def make_processor(settings):
    """Use the original analysis/output methods, bypassing unrelated GPU/HDF5 I/O."""
    processor = SpectrumProcessor.__new__(SpectrumProcessor)
    processor.config = ProcessingConfig(
        spectra_dir=Path('.'), output_dir=Path('.'), spec_labels=Path('.'),
        max_peaks=settings['max_peaks'], num_h_shifts=settings['num_h_shifts'],
        max_tree_depth=settings['max_tree_depth'],
        max_broken_bonds=settings['max_broken_bonds'], workers=1,
        detect_isotope_patterns=settings['detect_isotope_patterns'],
        enable_caching=False, optimize_memory=False,
    )
    processor.logger = logging.getLogger('icicle_adapter')
    return processor


def molecule_flags(engine):
    flags = []
    if any(a.GetFormalCharge() for a in engine.mol.GetAtoms()):
        flags.append('charged_structure_upstream_does_not_correct_ion_mass')
    if any(a.GetIsotope() for a in engine.mol.GetAtoms()):
        flags.append('isotope_labeled_input_upstream_uses_element_reference_masses')
    if len(Chem.GetMolFrags(engine.mol)) > 1:
        flags.append('disconnected_input_no_desalting_applied')
    if engine.full_weight > 750:
        flags.append('above_750_Da_paper_training_range_no_enum_mass_filter_applied')
    return flags


def export_full_dag(engine, key, canonical, include_smiles=False):
    """Keep every upstream node; add an explicit representation of its subgraph.

    Atom indices belong to the upstream InChI-roundtripped molecule. Each node
    identifies a canonical induced subgraph, while retaining one representative
    atom mask; annotation output restores all searched parent occurrences.
    SMILES here describe subgraphs, not ion states.
    """
    atoms = [{
        'index': a.GetIdx(), 'element': a.GetSymbol(),
        'formal_charge': a.GetFormalCharge(), 'isotope': a.GetIsotope(),
        'hydrogens_in_upstream_model': int(engine.atom_hs[a.GetIdx()]),
    } for a in engine.mol.GetAtoms()]
    bonds = [{
        'index': b.GetIdx(), 'begin': b.GetBeginAtomIdx(), 'end': b.GetEndAtomIdx(),
        'bond_type': str(b.GetBondType()), 'order': b.GetBondTypeAsDouble(),
    } for b in engine.mol.GetBonds()]
    nodes, edges = {}, []
    for frag_hash, entry in engine.frag_to_entry.items():
        node = asdict(entry)
        indices, symbols = engine.get_present_atoms(entry.frag)
        selected = set(indices)
        breaks, score = engine.score_fragment(entry.frag)
        node.update({
            'frag_hash': frag_hash, 'atom_mask_decimal': str(entry.frag),
            'atom_indices': indices, 'atom_elements': symbols,
            'bond_indices': [b['index'] for b in bonds
                             if b['begin'] in selected and b['end'] in selected],
            'boundary_bond_indices': [b['index'] for b in bonds
                if (b['begin'] in selected) != (b['end'] in selected)],
            'boundary_bond_count': int(breaks),
            'weighted_boundary_score': float(score),
        })
        if include_smiles:
            try:
                node['subgraph_smiles'] = Chem.MolFragmentToSmiles(
                    engine.mol, atomsToUse=indices, canonical=True,
                    isomericSmiles=False, allHsExplicit=True, allBondsExplicit=True)
            except Exception as exc:
                node['subgraph_smiles'] = None
                node['subgraph_smiles_error'] = str(exc)
        nodes[frag_hash] = node
        for parent, removed in zip(entry.parent_hashes, entry.parent_ind_removed):
            edges.append({'parent_hash': parent, 'child_hash': frag_hash,
                          'removed_atom_index': int(removed)})
    root_hash = next(h for h, v in engine.frag_to_entry.items() if v.tree_depth == 0)
    return {
        'schema': 'icicle_full_candidate_dag_v2', 'molecule_key': key,
        'canonical_smiles_no_stereo': canonical, 'root_inchi': engine.inchi,
        'root_hash': root_hash, 'root_atoms': atoms, 'root_bonds': bonds,
        'root_reference_mass': float(engine.full_weight),
        'atom_index_basis': 'upstream_MolFromInchi_then_Kekulize',
        'wl_mapping': 'wl_refinement_plus_canonical_subgraph_identity; one representative mask per identity',
        'flags': molecule_flags(engine), 'nodes': nodes, 'edges': edges,
        'n_nodes': len(nodes), 'n_edges': len(edges),
        'max_broken_is_not_boundary_bond_count': True,
    }


def enumerate_job(job):
    key, canonical, settings, timeout, include_smiles = job
    started = time.monotonic()
    try:
        with time_budget(timeout):
            parsed = Chem.MolFromSmiles(canonical)
            isotope_labels = sorted({
                (atom.GetSymbol(), int(atom.GetIsotope()))
                for atom in parsed.GetAtoms() if atom.GetIsotope()
            })
            if isotope_labels:
                raise ValueError(
                    'Explicitly isotope-labelled structures are unsupported by '
                    f'the monoisotopic fragment mass model: {isotope_labels}'
                )
            unknown = sorted({a.GetSymbol() for a in parsed.GetAtoms()} - set(VALID_ELEMENTS))
            if unknown:
                raise ValueError(f'Elements unsupported by upstream: {unknown}')
            if any(a.GetDegree() > MAX_ATOM_BONDS for a in parsed.GetAtoms()):
                raise ValueError(f'Atom degree exceeds upstream MAX_ATOM_BONDS={MAX_ATOM_BONDS}')
            engine = FragmentEngine(canonical, make_params(settings))
            engine.generate_fragments()
            graph = export_full_dag(engine, key, canonical, include_smiles)
            # An invariant check, not a new chemical filter.
            for edge in graph['edges']:
                parent = graph['nodes'][edge['parent_hash']]
                child = graph['nodes'][edge['child_hash']]
                if parent['tree_depth'] >= child['tree_depth']:
                    graph.setdefault('flags', []).append('upstream_edge_not_strictly_depth_increasing')
                    break
            return key, 'ok', pack(graph), None, time.monotonic() - started
    except Exception as exc:
        return key, 'error', None, f'{type(exc).__name__}: {exc}', time.monotonic() - started


def restore_engine(db_path, key, settings):
    """Read the persistent cache. Enumeration is performed once per structure."""
    cache_key = (db_path, key)
    if cache_key in _ENGINE_CACHE:
        _ENGINE_CACHE.move_to_end(cache_key)
        return _ENGINE_CACHE[cache_key]
    connection = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True, timeout=60)
    try:
        row = connection.execute('SELECT canonical,status,graph,error FROM molecules WHERE key=?', (key,)).fetchone()
    finally:
        connection.close()
    if row is None or row[1] != 'ok':
        raise ValueError('Molecule enumeration unavailable: ' + (str(row[3]) if row else 'unknown key'))
    canonical, _, blob, _ = row
    graph = unpack(blob)
    engine = FragmentEngine(canonical, make_params(settings))
    fields = set(Fragment.__dataclass_fields__)
    engine.frag_to_entry = {
        h: Fragment(**{k: v for k, v in entry.items() if k in fields})
        for h, entry in graph['nodes'].items()
    }
    if engine.inchi != graph['root_inchi'] or engine.natoms != len(graph['root_atoms']):
        raise RuntimeError('Cached atom indexing is incompatible with this RDKit version')
    _ENGINE_CACHE[cache_key] = (engine, graph)
    while len(_ENGINE_CACHE) > 2:
        _ENGINE_CACHE.popitem(last=False)
    return engine, graph


def domain_assessment(record, settings=None):
    spec = parse_precursor_ion(record)
    settings = settings or {}
    return {
        'task': 'MS/MS peak-to-parent-subgraph candidate annotation',
        'ionization': record.get('ionization'),
        'spectrum_type': record.get('spectrum_type'),
        'spectrum_type_status': spectrum_type_status(record),
        'precursor_type_status': precursor_type_status(record),
        'ion_mode': spec['mode'],
        'ion_mode_consistent_with_charge': spec['ion_mode_consistent_with_charge'],
        'ion_mode_source': spec['mode_source'],
        'precursor_type': spec['raw_precursor_type'],
        'precursor_adduct_parsed': spec['adduct_parsed'],
        'precursor_base_species': spec['base_species'],
        'precursor_molecule_multiplier': spec['molecule_multiplier'],
        'precursor_isotope_offset': spec['isotope_offset'],
        'upstream_algorithm_origin': 'ICICLE FragmentEngine / MAGMa-style atom-removal topology enumeration',
        'upstream_paper_domain': 'EI mass spectra',
        'current_input_domain': 'MS/MS; custom ion/adduct and exact-mass adapter',
        'annotation_kind': 'topology_and_rule_constrained_mass_match_hypothesis',
        'is_verified_structure_label': False,
        'hydrogen_transfer_hypotheses_enabled': bool(
            settings.get('hydrogen_transfer_hypotheses', True)),
        'mclafferty_rearrangement_enabled': bool(
            settings.get('mclafferty_rearrangement', True)),
        'isotope_variants_used': False,
        'notice': ANNOTATION_NOTICE,
    }


def precursor_type_status(record):
    """Distinguish supported, missing, and unsafe-to-interpret precursor types."""
    spec = parse_precursor_ion(record)
    if not spec['raw_precursor_type']:
        return (
            'inferred_from_ion_mode'
            if spec['mode_source'] == 'ion_mode'
            else 'default_positive_assumption'
        )
    if not spec['adduct_parsed']:
        return 'unsupported_precursor_type'
    if spec['isotope_offset']:
        return 'unsupported_precursor_isotope_variant'
    if spec['molecule_multiplier'] > 1:
        return 'supported_multimer_monomer_products_only'
    return 'supported_precursor_type'


def spectrum_type_status(record):
    """Classify explicit spectrum types before applying the MS/MS annotator."""
    raw = str(record.get('spectrum_type') or '').strip()
    if not raw:
        return 'missing_spectrum_type'
    normalized = re.sub(r'[^A-Z0-9]+', '', raw.upper())
    if normalized.startswith(('MS2', 'MSMS', 'TANDEM')):
        return 'supported_msms'
    return 'unsupported_non_msms'


def unsupported_input_result(record, engine, graph, settings, line_number,
                             peak_annotations, selected, domain, result_status):
    """Return explicit per-peak statuses when the input domain is unsupported."""
    for peak in peak_annotations:
        peak['status'] = result_status
        peak['annotation_search_status'] = f'not_run_{result_status}'
    precursor, ion_states = product_ion_hypotheses(record)
    original = dict(record)
    original.pop('_adapter_peak_mz_raw', None)
    selected_count = len(selected)
    return {
        'schema': 'icicle_msms_fragment_hypothesis_annotation_v7',
        'input_line_number': line_number,
        'spectrum_index': record.get('spectrum_index'),
        'molecule_key': graph['molecule_key'],
        'status': result_status,
        'domain': domain,
        'molecule_flags': graph['flags'],
        'precursor_ion_hypothesis': precursor,
        'product_ion_hypotheses': [{
            'ion_hypothesis': state['ion_hypothesis'],
            'atom_delta_formula': format_formula_counts(state['atom_delta']),
            'charge': state['charge'],
            'origin': state['origin'],
            'priority': state['priority'],
        } for state in ion_states],
        'source_smiles_atom_mapping_available': False,
        'source_smiles_atom_mapping_status': f'not_run_{result_status}',
        'source_smiles_atom_mapping_method': None,
        'source_atom_index_note': f'No fragment matching was run: {result_status}.',
        'run_parameters': settings,
        'original_record': original,
        'peak_annotations': peak_annotations,
        'coverage': {
            'n_input_peaks': len(peak_annotations),
            'n_selected_peaks': selected_count,
            'n_matched_peaks': 0,
            'n_fragment_matched_peaks': 0,
            'n_precursor_matched_peaks': 0,
            'n_peaks_with_any_candidate': 0,
            'selected_peak_coverage': None,
            'selected_fragment_peak_coverage': None,
            'selected_precursor_peak_coverage': None,
            'selected_any_candidate_peak_coverage': None,
            'selected_intensity_coverage': None,
            'all_valid_intensity_coverage': None,
            'any_candidate_selected_intensity_coverage': None,
            'n_peak_fragment_ion_hypotheses': 0,
            'n_precursor_ion_hypotheses': 0,
            'n_peak_candidate_hypotheses_total': 0,
            'n_strict_ppm_matched_peaks': 0,
            'n_rounding_only_matched_peaks': 0,
            'n_precursor_strict_ppm_matched_peaks': 0,
            'n_precursor_rounding_only_matched_peaks': 0,
            'n_rounding_only_candidate_hypotheses': 0,
            'n_peaks_with_truncated_occurrence_search': 0,
            'n_peaks_with_incomplete_occurrence_search': 0,
            'n_selected_peaks_without_preserved_mz_precision': sum(
                peak_annotations[index].get('mz_raw') is None for index in selected
            ),
            'coverage_is_not_annotation_accuracy_or_verified_chemistry': True,
            'candidate_rank_is_not_a_probability': True,
        },
        'fragment_generation': {
            'max_tree_depth': settings['max_tree_depth'],
            'max_broken_bonds_parameter': settings['max_broken_bonds'],
            'upstream_max_broken_is_weighted_expansion_budget': True,
            'hydrogen_transfer_hypotheses_enabled': bool(
                settings.get('hydrogen_transfer_hypotheses', True)),
            'mclafferty_rearrangement_enabled': bool(
                settings.get('mclafferty_rearrangement', True)),
            'chemical_event_candidate_counts': {},
            'isotope_expansion': False,
            'enumerated_candidate_nodes': len(engine.frag_to_entry),
        },
    }


def prepare_peaks(record, max_peaks):
    """Validate peaks while retaining source m/z text when it is available."""
    raw = record.get('peaks')
    if not isinstance(raw, list):
        raise ValueError('peaks must be a list of {mz, intensity} objects')
    preserved_mz = record.get('_adapter_peak_mz_raw')
    annotations, valid_indices, pairs = [], [], []
    for index, peak in enumerate(raw):
        entry = {'peak_index': index, 'status': 'invalid_peak', 'candidates': []}
        try:
            if isinstance(peak, dict):
                peak_mz, intensity = peak.get('mz'), peak.get('intensity')
                raw_mz = peak.get('mz_raw')
                if not isinstance(raw_mz, str) and isinstance(peak_mz, str):
                    raw_mz = peak_mz
                if not isinstance(raw_mz, str):
                    raw_mz = getattr(peak_mz, 'raw_text', None)
            elif isinstance(peak, (list, tuple)) and len(peak) >= 2:
                peak_mz, intensity = peak[0], peak[1]
                raw_mz = getattr(peak_mz, 'raw_text', None)
            else:
                raise ValueError('Peak must be an object or an [mz, intensity] pair')
            if (not isinstance(raw_mz, str) and isinstance(preserved_mz, list)
                    and index < len(preserved_mz)):
                raw_mz = preserved_mz[index]
            # RawJSONFloat or the split-index sidecar retains the original token.
            if not isinstance(raw_mz, str):
                raw_mz = None
            mz, intensity = float(peak_mz), float(intensity)
            if not math.isfinite(mz) or not math.isfinite(intensity) or mz <= 0 or intensity <= 0:
                raise ValueError('Require finite mz>0 and intensity>0')
            if raw_mz is not None:
                try:
                    printed_mz = Decimal(raw_mz)
                    agrees = (
                        printed_mz.is_finite()
                        and abs(float(printed_mz) - mz) <= max(1e-9, abs(mz) * 1e-12)
                    )
                    if not agrees:
                        raw_mz = None
                except Exception:
                    raw_mz = None
            entry.update(
                mz=mz,
                mz_raw=raw_mz,
                mz_precision_source=(
                    'preserved_source_text' if raw_mz is not None else 'unavailable'
                ),
                intensity=intensity,
            )
            valid_indices.append(index)
            pairs.append([mz, intensity])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            entry['error'] = str(exc)
        annotations.append(entry)
    array = np.asarray(pairs, dtype=float).reshape((-1, 2))
    if len(array) == 0:
        return annotations, array, [], []
    maximum = float(np.max(array[:, 1]))
    normalized = array[:, 1] / maximum if maximum > 0 else np.zeros(len(array), dtype=float)
    ranked = sorted(
        range(len(array)),
        key=lambda i: (-normalized[i], valid_indices[i]),
    )
    if max_peaks > 0 and len(ranked) > max_peaks:
        top_count = max(1, 3 * max_peaks // 4)
        selected_local = ranked[:top_count]
        remaining = sorted(
            ranked[top_count:], key=lambda i: (array[i, 0], valid_indices[i])
        )
        positions = np.linspace(
            0, len(remaining) - 1, max_peaks - top_count, dtype=int
        )
        selected_local.extend(remaining[int(i)] for i in positions)
        selected_local_set = set(selected_local)
    else:
        selected_local = ranked
        selected_local_set = set(selected_local)
    selected = [valid_indices[i] for i in selected_local]
    for local, original in enumerate(valid_indices):
        entry = annotations[original]
        entry['normalized_intensity'] = float(normalized[local])
        entry['status'] = 'unmatched_within_search_budget'
        if maximum <= 0:
            entry['zero_intensity'] = True
        if local not in selected_local_set:
            entry['status'] = 'excluded_by_max_peaks'
    return annotations, array, selected, selected_local


def analyze_record(record, engine, graph, settings, line_number):
    peak_annotations, array, selected, selected_local = prepare_peaks(record, settings['max_peaks'])
    domain = domain_assessment(record, settings)
    if domain['spectrum_type_status'] != 'supported_msms':
        result_status = (
            'missing_spectrum_type'
            if domain['spectrum_type_status'] == 'missing_spectrum_type'
            else 'unsupported_spectrum_type'
        )
        return unsupported_input_result(
            record, engine, graph, settings, line_number,
            peak_annotations, selected, domain, result_status,
        )
    if domain['precursor_type_status'] in {
            'unsupported_precursor_type', 'unsupported_precursor_isotope_variant'}:
        return unsupported_input_result(
            record, engine, graph, settings, line_number,
            peak_annotations, selected, domain, domain['precursor_type_status'],
        )
    original = dict(record)
    original.pop('_adapter_peak_mz_raw', None)
    precursor_spec, ion_states, mass_index = build_msms_mass_index(engine, record, settings)
    mz_index = [item['theoretical_mz'] for item in mass_index]
    ppm_tolerance = float(settings['mass_tolerance_ppm'])
    rounding_aware = bool(settings['rounding_aware'])
    rounding_cap = float(settings['max_rounding_tolerance_da'])
    source_mappings, source_mapping_status, source_mapping_method = (
        source_atom_mapping_options(engine, record.get('smiles'))
    )
    engine_to_source_maps = invert_source_mappings(source_mappings)
    occurrence_cache = {}
    raw_peaks = record.get('peaks') or []
    for peak_index in selected:
        peak = peak_annotations[peak_index]
        mz = float(peak['mz'])
        raw_mz_text = peak.get('mz_raw')
        tolerance_da, rounding_da = effective_peak_tolerance(
            mz, raw_mz_text, ppm_tolerance, rounding_cap, rounding_aware,
        )
        lower = bisect_left(mz_index, mz - tolerance_da)
        upper = bisect_right(mz_index, mz + tolerance_da)
        candidates = []
        for mass_entry in mass_index[lower:upper]:
            theoretical = float(mass_entry['theoretical_mz'])
            error_da = mz - theoretical
            error_ppm = error_da / theoretical * 1e6
            strict_ppm_match = abs(error_ppm) <= ppm_tolerance
            candidate = dict(mass_entry)
            is_parent_graph = bool(candidate.get(
                'fragment_is_precursor_graph',
                len(candidate['atom_indices_upstream']) == engine.natoms
                and int(precursor_spec['molecule_multiplier']) == 1,
            ))
            candidate.update({
                'mass_error_da': error_da,
                'mass_error_ppm': error_ppm,
                'effective_tolerance_da': tolerance_da,
                'tolerance_ppm_setting': ppm_tolerance,
                'rounding_tolerance_da': rounding_da,
                'is_mass_compatible': True,
                'is_strict_ppm_compatible': strict_ppm_match,
                'matched_only_by_rounding': not strict_ppm_match,
                'is_topology_compatible': True,
                'posterior_probability': None,
                'posterior_probability_status': 'not_estimated_by_heuristic_annotator',
                'mass_match_basis': (
                    'strict_ppm' if strict_ppm_match
                    else 'preserved_raw_mz_rounding_expansion'),
                'fragment_is_precursor_graph': is_parent_graph,
                'candidate_role': candidate.get(
                    'candidate_role', 'precursor' if is_parent_graph else 'fragment',
                ),
                'is_verified_fragment_structure': False,
                'top_level_indices_scope': 'representative_occurrence_only',
            })
            transfer = candidate.get('hydrogen_transfer')
            if transfer:
                transfer = dict(transfer)
                for endpoint in ('source', 'destination'):
                    upstream_index = int(transfer[f'{endpoint}_atom_index'])
                    original_indices, original_status = map_engine_atom_set(
                        [upstream_index], engine_to_source_maps,
                        source_mapping_status,
                    )
                    transfer[f'{endpoint}_atom_index_original_smiles'] = (
                        original_indices[0] if original_indices else None
                    )
                    transfer[f'{endpoint}_atom_index_original_smiles_status'] = original_status
                candidate['hydrogen_transfer'] = transfer
            occurrence_key = candidate['frag_hash']
            if occurrence_key not in occurrence_cache:
                occurrence_cache[occurrence_key] = fragment_occurrences(
                    engine,
                    candidate['atom_indices_upstream'],
                    source_mapping_options=source_mappings,
                    source_mapping_status=source_mapping_status,
                    max_occurrences=settings['max_occurrences'],
                )
            candidate.update(occurrence_cache[occurrence_key])
            candidate['candidate_occurrences_complete'] = (
                candidate['occurrence_search_status'] == 'complete'
            )
            (candidate['atom_indices_original_smiles'],
             candidate['atom_indices_original_smiles_status']) = map_engine_atom_set(
                candidate['atom_indices_upstream'], engine_to_source_maps,
                source_mapping_status,
            )
            boundary_records = []
            for bond_index in candidate['boundary_bond_indices']:
                bond = engine.mol.GetBondWithIdx(int(bond_index))
                boundary_records.append({
                    'bond_index': int(bond.GetIdx()),
                    'begin': int(bond.GetBeginAtomIdx()),
                    'end': int(bond.GetEndAtomIdx()),
                    'bond_type': str(bond.GetBondType()),
                    'bond_order': float(bond.GetBondTypeAsDouble()),
                })
            (candidate['boundary_bonds_original_smiles'],
             candidate['boundary_bonds_original_smiles_status']) = map_engine_bonds_to_source(
                boundary_records, engine_to_source_maps, source_mapping_status,
            )
            candidates.append(candidate)
        candidates.sort(key=lambda item: (
            abs(item['mass_error_ppm']),
            item['evidence_tier_priority'],
            item['ion_state_priority'],
            item['weighted_cut_score'],
            item['tree_depth'],
            item['frag_hash'],
        ))
        for rank, candidate in enumerate(candidates, 1):
            candidate['candidate_rank'] = rank
            candidate['candidate_rank_is_probability'] = False
        peak['candidates'] = candidates
        peak['candidate_count'] = len(candidates)
        peak['fragment_candidate_count'] = sum(
            candidate['candidate_role'] == 'fragment' for candidate in candidates
        )
        peak['precursor_candidate_count'] = sum(
            candidate['candidate_role'] == 'precursor' for candidate in candidates
        )
        peak['strict_ppm_candidate_count'] = sum(
            bool(candidate['is_strict_ppm_compatible']) for candidate in candidates
        )
        peak['strict_ppm_fragment_candidate_count'] = sum(
            candidate['candidate_role'] == 'fragment'
            and candidate['is_strict_ppm_compatible'] for candidate in candidates
        )
        peak['strict_ppm_precursor_candidate_count'] = sum(
            candidate['candidate_role'] == 'precursor'
            and candidate['is_strict_ppm_compatible'] for candidate in candidates
        )
        peak['rounding_only_candidate_count'] = sum(
            bool(candidate['matched_only_by_rounding']) for candidate in candidates
        )
        peak['rounding_only_fragment_candidate_count'] = sum(
            candidate['candidate_role'] == 'fragment'
            and candidate['matched_only_by_rounding'] for candidate in candidates
        )
        peak['rounding_only_precursor_candidate_count'] = sum(
            candidate['candidate_role'] == 'precursor'
            and candidate['matched_only_by_rounding'] for candidate in candidates
        )
        peak['mass_match_precision_status'] = (
            'strict_ppm_match' if peak['strict_ppm_candidate_count'] else
            'rounding_expanded_match' if candidates else
            'unmatched_under_effective_tolerance'
        )
        peak['annotation_search_status'] = (
            'candidates_found_within_configured_enumeration'
            if candidates else 'no_candidate_found_within_configured_enumeration'
        )
        peak['candidate_occurrence_search_truncated'] = any(
            candidate['occurrences_truncated'] for candidate in candidates
        )
        peak['candidate_occurrence_search_incomplete'] = any(
            not candidate['candidate_occurrences_complete'] for candidate in candidates
        )
        if candidates:
            peak['status'] = (
                'precursor_match_only'
                if peak['fragment_candidate_count'] == 0
                else 'matched_mass_and_topology_candidate'
            )
        if peak_index < len(raw_peaks) and isinstance(raw_peaks[peak_index], dict):
            peak['source_peak_fields'] = raw_peaks[peak_index]

    any_candidate_peaks = [p for p in peak_annotations if p['candidates']]
    fragment_matched = [
        p for p in peak_annotations
        if any(candidate['candidate_role'] == 'fragment' for candidate in p['candidates'])
    ]
    precursor_matched = [
        p for p in peak_annotations
        if any(candidate['candidate_role'] == 'precursor' for candidate in p['candidates'])
    ]
    selected_sum = sum(peak_annotations[i].get('intensity', 0) for i in selected)
    all_sum = sum(p.get('intensity', 0) for p in peak_annotations if p.get('intensity') is not None)
    fragment_matched_sum = sum(p['intensity'] for p in fragment_matched)
    any_candidate_sum = sum(p['intensity'] for p in any_candidate_peaks)
    root = next((fragment for fragment in engine.frag_to_entry.values()
                 if fragment.tree_depth == 0), None)
    root_formula = root.form if root else None
    precursor_check = precursor_mass_check(record, root_formula) if root_formula else {
        'status': 'unavailable', 'reason': 'root formula unavailable'}
    precursor_gate = {
        'mass_consistent': 'mass_consistent_pending_annotation_quality_review',
        'mass_mismatch': 'review_required_precursor_mass_mismatch',
        'unavailable': 'review_required_precursor_mass_unavailable',
    }.get(precursor_check['status'], 'review_required_unknown_precursor_status')
    strict_ppm_matched_peaks = sum(
        any(candidate['candidate_role'] == 'fragment'
            and candidate['is_strict_ppm_compatible'] for candidate in p['candidates'])
        for p in peak_annotations
        if p['peak_index'] in selected
    )
    rounding_only_matched_peaks = sum(
        (not any(candidate['candidate_role'] == 'fragment'
                 and candidate['is_strict_ppm_compatible'] for candidate in p['candidates']))
        and any(candidate['candidate_role'] == 'fragment'
                and candidate['matched_only_by_rounding'] for candidate in p['candidates'])
        for p in peak_annotations if p['peak_index'] in selected
    )
    rounding_only_candidate_count = sum(
        sum(candidate['matched_only_by_rounding'] for candidate in p['candidates']
            if candidate['candidate_role'] == 'fragment')
        for p in peak_annotations
    )
    precursor_strict_ppm_matched_peaks = sum(
        any(candidate['candidate_role'] == 'precursor'
            and candidate['is_strict_ppm_compatible'] for candidate in p['candidates'])
        for p in peak_annotations if p['peak_index'] in selected
    )
    precursor_rounding_only_matched_peaks = sum(
        (not any(candidate['candidate_role'] == 'precursor'
                 and candidate['is_strict_ppm_compatible'] for candidate in p['candidates']))
        and any(candidate['candidate_role'] == 'precursor'
                and candidate['matched_only_by_rounding'] for candidate in p['candidates'])
        for p in peak_annotations if p['peak_index'] in selected
    )
    occurrence_truncated_peaks = sum(
        bool(p.get('candidate_occurrence_search_truncated')) for p in peak_annotations
    )
    occurrence_incomplete_peaks = sum(
        bool(p.get('candidate_occurrence_search_incomplete')) for p in peak_annotations
    )
    total_fragment_matches = sum(
        candidate['candidate_role'] == 'fragment'
        for p in peak_annotations for candidate in p['candidates']
    )
    total_precursor_matches = sum(
        candidate['candidate_role'] == 'precursor'
        for p in peak_annotations for candidate in p['candidates']
    )
    chemical_event_counts = Counter(item['chemical_event_type'] for item in mass_index)
    return {
        'schema': 'icicle_msms_fragment_hypothesis_annotation_v7',
        'input_line_number': line_number, 'spectrum_index': record.get('spectrum_index'),
        'molecule_key': graph['molecule_key'], 'status': 'ok',
        'domain': domain,
        'molecule_flags': graph['flags'],
        'precursor_ion_hypothesis': precursor_spec,
        'product_ion_hypotheses': [{
            'ion_hypothesis': state['ion_hypothesis'],
            'atom_delta_formula': format_formula_counts(state['atom_delta']),
            'charge': state['charge'],
            'origin': state['origin'],
            'priority': state['priority'],
        } for state in ion_states],
        'precursor_mass_check': precursor_check,
        'precursor_supervision_gate': precursor_gate,
        'precursor_check_gates_supervision_only_not_candidate_generation': True,
        'source_smiles_atom_mapping_available': bool(source_mappings),
        'source_smiles_atom_mapping_status': source_mapping_status,
        'source_smiles_atom_mapping_method': source_mapping_method,
        'source_atom_index_note': (
            'atom_indices_upstream use ICICLE InChI-roundtripped molecule order; '
            'original-SMILES atom sets are emitted only when all verified graph maps agree; '
            'symmetry-ambiguous mappings are explicitly marked'),
        'run_parameters': settings,
        'original_record': original,
        'peak_annotations': peak_annotations,
        'coverage': {
            'n_input_peaks': len(peak_annotations), 'n_selected_peaks': len(selected),
            'n_matched_peaks': len(fragment_matched),
            'n_fragment_matched_peaks': len(fragment_matched),
            'n_precursor_matched_peaks': len(precursor_matched),
            'n_peaks_with_any_candidate': len(any_candidate_peaks),
            'selected_peak_coverage': len(fragment_matched) / len(selected) if selected else None,
            'selected_fragment_peak_coverage': len(fragment_matched) / len(selected) if selected else None,
            'selected_precursor_peak_coverage': len(precursor_matched) / len(selected) if selected else None,
            'selected_any_candidate_peak_coverage': len(any_candidate_peaks) / len(selected) if selected else None,
            'selected_intensity_coverage': fragment_matched_sum / selected_sum if selected_sum else None,
            'all_valid_intensity_coverage': fragment_matched_sum / all_sum if all_sum else None,
            'any_candidate_selected_intensity_coverage': any_candidate_sum / selected_sum if selected_sum else None,
            'n_peak_fragment_ion_hypotheses': total_fragment_matches,
            'n_precursor_ion_hypotheses': total_precursor_matches,
            'n_peak_candidate_hypotheses_total': total_fragment_matches + total_precursor_matches,
            'n_strict_ppm_matched_peaks': strict_ppm_matched_peaks,
            'n_rounding_only_matched_peaks': rounding_only_matched_peaks,
            'n_precursor_strict_ppm_matched_peaks': precursor_strict_ppm_matched_peaks,
            'n_precursor_rounding_only_matched_peaks': precursor_rounding_only_matched_peaks,
            'n_rounding_only_candidate_hypotheses': rounding_only_candidate_count,
            'n_peaks_with_truncated_occurrence_search': occurrence_truncated_peaks,
            'n_peaks_with_incomplete_occurrence_search': occurrence_incomplete_peaks,
            'n_selected_peaks_without_preserved_mz_precision': sum(
                peak_annotations[i].get('mz_raw') is None for i in selected
            ),
            'coverage_is_not_annotation_accuracy_or_verified_chemistry': True,
            'candidate_rank_is_not_a_probability': True,
        },
        'fragment_generation': {
            'max_tree_depth': settings['max_tree_depth'],
            'max_broken_bonds_parameter': settings['max_broken_bonds'],
            'upstream_max_broken_is_weighted_expansion_budget': True,
            'hydrogen_transfer_hypotheses_enabled': bool(
                settings.get('hydrogen_transfer_hypotheses', True)),
            'mclafferty_rearrangement_enabled': bool(
                settings.get('mclafferty_rearrangement', True)),
            'chemical_event_candidate_counts': dict(chemical_event_counts),
            'candidate_rank_uses_evidence_tier_after_mass_error': True,
            'isotope_expansion': False,
            'enumerated_candidate_nodes': len(engine.frag_to_entry),
        },
    }


def annotation_job(job):
    line, key, raw, db_path, settings, timeout = job
    started = time.monotonic()
    try:
        with time_budget(timeout):
            record = strict_loads(raw)
            engine, graph = restore_engine(db_path, key, settings)
            result = analyze_record(record, engine, graph, settings, line)
            storage_status = (
                'unsupported'
                if result['status'] in (
                    'unsupported_spectrum_type', 'missing_spectrum_type',
                    'unsupported_precursor_type',
                    'unsupported_precursor_isotope_variant',
                )
                else 'ok'
            )
            return line, storage_status, pack(result), None, time.monotonic() - started
    except Exception as exc:
        return line, 'error', None, f'{type(exc).__name__}: {exc}', time.monotonic() - started


def bounded_results(function, jobs, workers):
    """Keep at most 2*workers tasks in flight; workers never write the database."""
    if workers == 1:
        for job in jobs:
            yield function(job)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'), initializer=worker_init) as pool:
        iterator, futures, exhausted = iter(jobs), set(), False
        while futures or not exhausted:
            while not exhausted and len(futures) < workers * 2:
                try:
                    futures.add(pool.submit(function, next(iterator)))
                except StopIteration:
                    exhausted = True
            if futures:
                ready, futures = wait(futures, return_when=FIRST_COMPLETED)
                for future in ready:
                    yield future.result()


def worker_init():
    RDLogger.DisableLog('rdApp.warning')


def connect_database(path):
    db = sqlite3.connect(path, timeout=60)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=NORMAL')
    db.executescript('''
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS molecules (
            key TEXT PRIMARY KEY, canonical TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
            graph BLOB, error TEXT, seconds REAL);
        CREATE TABLE IF NOT EXISTS aliases (
            source TEXT NOT NULL, position INTEGER NOT NULL, smiles TEXT, molecule_key TEXT,
            error TEXT, PRIMARY KEY(source, position));
        CREATE TABLE IF NOT EXISTS spectra (
            line INTEGER PRIMARY KEY, molecule_key TEXT, raw TEXT NOT NULL,
            input_error TEXT, status TEXT NOT NULL DEFAULT 'pending', result BLOB,
            error TEXT, seconds REAL);
        CREATE INDEX IF NOT EXISTS spectrum_status_idx ON spectra(status);
        CREATE INDEX IF NOT EXISTS molecule_status_idx ON molecules(status);
    ''')
    return db


def signature_text(value):
    """Canonical, type-aware text that preserves original JSON number tokens."""
    def frame(tag, text):
        return f'{tag}{len(text)}:{text}'

    if isinstance(value, RawJSONFloat):
        return frame('f', value.raw_text)
    if isinstance(value, RawJSONInt):
        return frame('i', value.raw_text)
    if value is None:
        return 'n'
    if isinstance(value, bool):
        return 't' if value else 'b'
    if isinstance(value, str):
        return frame('s', value)
    if isinstance(value, int):
        return frame('i', str(value))
    if isinstance(value, float):
        return frame('d', repr(value))
    if isinstance(value, (list, tuple)):
        return frame('l', ''.join(signature_text(item) for item in value))
    if isinstance(value, dict):
        entries = sorted(value.items(), key=lambda item: str(item[0]))
        return frame('o', ''.join(
            signature_text(str(key)) + signature_text(item) for key, item in entries
        ))
    raise TypeError(f'Unsupported input-signature value: {type(value).__name__}')


def input_signature(path, include_content_hash=True):
    stat = path.stat()
    signature = {
        'path': str(path.resolve()), 'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns,
    }
    if include_content_hash:
        digest = blake2b(digest_size=32)
        with path.open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
        signature['content_blake2b'] = digest.hexdigest()
    return signature


def iter_split_json(path):
    """Stream the existing InChIKey -> molecule JSON without loading it all."""
    decoder = json.JSONDecoder(parse_float=RawJSONFloat, parse_int=RawJSONInt)
    chunk_size = 1024 * 1024
    with path.open('r', encoding='utf-8', newline='') as source:
        buffer = source.read(chunk_size)
        position = 0
        eof = False

        def refill():
            nonlocal buffer, position, eof
            remainder = buffer[position:]
            chunk = source.read(chunk_size)
            buffer = remainder + chunk
            position = 0
            eof = not bool(chunk)

        def skip_space():
            nonlocal position
            while True:
                while position < len(buffer) and buffer[position].isspace():
                    position += 1
                if position < len(buffer) or eof:
                    return
                refill()

        def decode_value():
            nonlocal position
            while True:
                try:
                    value, position = decoder.raw_decode(buffer, position)
                    return value
                except json.JSONDecodeError:
                    if eof:
                        raise
                    refill()

        skip_space()
        if position >= len(buffer) or buffer[position] != '{':
            raise ValueError(f'Split 顶层必须是 JSON 对象：{path}')
        position += 1
        first = True
        while True:
            skip_space()
            if position >= len(buffer):
                raise ValueError(f'Split JSON 对象没有闭合：{path}')
            if buffer[position] == '}':
                position += 1
                skip_space()
                if position < len(buffer):
                    raise ValueError(f'Split JSON 结束符后存在多余内容：{path}')
                return
            if not first:
                if buffer[position] != ',':
                    raise ValueError(f'Split JSON 对象的分子键之间缺少逗号：{path}')
                position += 1
                skip_space()
            inchikey = decode_value()
            if not isinstance(inchikey, str):
                raise ValueError(f'Split 分子键不是字符串 InChIKey：{path}')
            skip_space()
            if position >= len(buffer) or buffer[position] != ':':
                raise ValueError(f'InChIKey 后缺少冒号：{inchikey}')
            position += 1
            skip_space()
            molecule = decode_value()
            if not isinstance(molecule, dict):
                raise ValueError(f'Split 分子值不是 JSON 对象：{inchikey}')
            yield inchikey.strip().upper(), molecule
            first = False
            if position > chunk_size:
                buffer = buffer[position:]
                position = 0


def default_split_annotation_dir(train_json):
    """新注释统一放入 processed data，以时间戳、来源划分和用途命名。"""
    from datetime import datetime
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return DEFAULT_DATA_DIR / f'{stamp}_{train_json.parent.name}_fragments'


def iter_sdf_records(path):
    """Yield one SDF record at a time, keeping memory bounded."""
    record = bytearray()
    with path.open('rb') as source:
        for line in source:
            record.extend(line)
            if line.strip() == b'$$$$':
                yield bytes(record)
                record.clear()
    if record.strip():
        yield bytes(record)


def parse_sdf_record(record):
    property_pattern = re.compile(rb'^\s*>\s*<([^>]+)>')
    lines = record.splitlines()
    properties = {}
    index = 0
    while index < len(lines):
        match = property_pattern.match(lines[index])
        if not match:
            index += 1
            continue
        name = match.group(1).decode('utf-8', errors='replace').strip().upper()
        index += 1
        values = []
        while index < len(lines) and lines[index].strip():
            values.append(lines[index].decode('utf-8', errors='replace').strip())
            index += 1
        properties[name] = '\n'.join(values)
        index += 1
    mol_block = []
    for line in record.splitlines(keepends=True):
        mol_block.append(line)
        if line.strip() == b'M  END':
            break
    return properties, b''.join(mol_block).decode('utf-8', errors='replace')


def collect_split_keys(split_paths, args):
    """Collect requested keys and hash exactly the split content selected for output."""
    keys_by_split = {}
    content_signatures = {}
    for split_name, path in split_paths.items():
        keys = set()
        digest = blake2b(digest_size=32)
        molecule_count = spectrum_count = 0
        file_size_gib = path.stat().st_size / (1024 ** 3)
        print(
            f'Scanning {split_name} split JSON ({file_size_gib:.2f} GiB)',
            flush=True,
        )
        scan_start = last_progress_time = time.monotonic()
        for inchikey, molecule in iter_split_json(path):
            if args.limit_molecules is not None and molecule_count >= args.limit_molecules:
                break
            molecule_count += 1
            if molecule_count % 1_000 == 0:
                now = time.monotonic()
                if molecule_count % 10_000 == 0 or now - last_progress_time >= 15:
                    print(
                        f'{split_name} split scan: molecules={molecule_count:,}; '
                        f'elapsed={now - scan_start:.0f}s',
                        flush=True,
                    )
                    last_progress_time = now
            spectra = molecule.get('spectra')
            if not isinstance(spectra, list) or not spectra:
                if args.stage == 'enumerate':
                    keys.add(inchikey)
                    selected_molecule = dict(molecule)
                    selected_molecule['spectra'] = []
                    digest.update(signature_text((inchikey, selected_molecule)).encode('utf-8'))
                continue
            if args.stage != 'enumerate' and args.limit_spectra is not None:
                remaining = args.limit_spectra - spectrum_count
                if remaining <= 0:
                    break
                spectra = spectra[:remaining]
            if spectra or args.stage == 'enumerate':
                keys.add(inchikey)
                spectrum_count += len(spectra)
                selected_molecule = dict(molecule)
                selected_molecule['spectra'] = spectra
                digest.update(signature_text((inchikey, selected_molecule)).encode('utf-8'))
        keys_by_split[split_name] = keys
        content_signatures[split_name] = digest.hexdigest()
        print(
            f'{split_name} split scan complete: molecules={molecule_count:,}; '
            f'spectra={spectrum_count:,}',
            flush=True,
        )
    split_names = list(keys_by_split)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1:]:
            overlap = keys_by_split[left].intersection(keys_by_split[right])
            if overlap:
                examples = sorted(overlap)[:5]
                raise ValueError(
                    f'分子级 split 存在 InChIKey 交叉：{left}/{right}，'
                    f'共 {len(overlap)} 个；示例={examples}'
                )
    return keys_by_split, content_signatures


def recover_split_smiles(sdf_path, wanted_keys):
    """Recover canonical SDF structures for the split InChIKeys."""
    smiles_by_key = {}
    errors = {}
    if not wanted_keys:
        return smiles_by_key, errors
    RDLogger.DisableLog('rdApp.*')
    for index, record in enumerate(iter_sdf_records(sdf_path), start=1):
        properties, mol_block = parse_sdf_record(record)
        inchikey = properties.get('INCHIKEY', '').strip().upper()
        if inchikey not in wanted_keys or inchikey in smiles_by_key:
            continue
        try:
            molecule = Chem.MolFromMolBlock(
                mol_block, sanitize=True, removeHs=False, strictParsing=False
            )
            if molecule is None or molecule.GetNumAtoms() == 0:
                raise ValueError('SDF 记录没有可解析分子')
            molecule = Chem.RemoveHs(molecule)
            observed_key = Chem.MolToInchiKey(molecule).upper()
            if observed_key != inchikey:
                molecule_no_stereo = Chem.Mol(molecule)
                Chem.RemoveStereochemistry(molecule_no_stereo)
                if Chem.MolToInchiKey(molecule_no_stereo).upper() != inchikey:
                    raise ValueError('SDF 分子结构与 InChIKey 不一致')
                molecule = molecule_no_stereo
            smiles = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
            roundtrip = Chem.MolFromSmiles(smiles) if smiles else None
            if roundtrip is None or Chem.MolToInchiKey(roundtrip).upper() != inchikey:
                raise ValueError('SDF SMILES 往返校验失败')
            smiles_by_key[inchikey] = smiles
            errors.pop(inchikey, None)
        except Exception as exc:
            errors.setdefault(inchikey, f'{type(exc).__name__}: {exc}')
        if index % 100_000 == 0:
            print(
                f'SDF structures scanned={index:,}; recovered={len(smiles_by_key):,}/{len(wanted_keys):,}',
                flush=True,
            )
        if len(smiles_by_key) == len(wanted_keys):
            break
    for inchikey in wanted_keys.difference(smiles_by_key):
        errors.setdefault(inchikey, 'SDF 里没有对应 InChIKey 结构')
    return smiles_by_key, errors


def index_split_inputs(db, args, split_name, split_path, smiles_by_inchikey, structure_errors):
    """Index the existing molecule-grouped NIST split directly into SQLite."""
    if db.execute("SELECT value FROM metadata WHERE key='indexed'").fetchone():
        return
    molecule_count = spectrum_count = 0
    source = f'{split_name}_json'
    for position, (inchikey, molecule) in enumerate(iter_split_json(split_path)):
        if args.limit_molecules is not None and position >= args.limit_molecules:
            break
        spectra = molecule.get('spectra')
        if not isinstance(spectra, list):
            spectra = []
        if args.stage == 'enumerate':
            spectra = []
        elif args.limit_spectra is not None:
            remaining = args.limit_spectra - spectrum_count
            if remaining <= 0:
                break
            spectra = spectra[:remaining]
        if not spectra and args.stage != 'enumerate':
            continue
        molecule_count += 1
        smiles = smiles_by_inchikey.get(inchikey)
        molecule_key, canonical, structure_error = None, None, None
        if smiles:
            try:
                molecule_key, canonical = canonicalize(smiles)
                db.execute(
                    'INSERT OR IGNORE INTO molecules(key,canonical) VALUES (?,?)',
                    (molecule_key, canonical),
                )
            except Exception as exc:
                structure_error = f'{type(exc).__name__}: {exc}'
        else:
            structure_error = structure_errors.get(inchikey, 'SDF 里没有对应 InChIKey 结构')
        db.execute(
            'INSERT OR REPLACE INTO aliases VALUES (?,?,?,?,?)',
            (source, position, smiles, molecule_key, structure_error),
        )
        for spectrum in spectra:
            spectrum_count += 1
            line = spectrum_count
            input_error = structure_error
            if not isinstance(spectrum, dict):
                record = {'invalid_spectrum_record': spectrum}
                input_error = input_error or 'spectrum 记录不是 JSON 对象'
            else:
                record = dict(spectrum)
                record.update(
                    smiles=smiles,
                    inchikey=inchikey,
                    sample_id=f'{split_name}-{line:08d}',
                    spectrum_index=spectrum.get('id') or line,
                )
                if molecule.get('formula') is not None:
                    record.setdefault('formula', molecule.get('formula'))
                if molecule.get('name') is not None:
                    record.setdefault('molecule_name', molecule.get('name'))
            peak_mz_raw = raw_peak_mz_list(record.get('peaks'))
            if peak_mz_raw is not None:
                record['_adapter_peak_mz_raw'] = peak_mz_raw
            db.execute(
                'INSERT OR IGNORE INTO spectra(line,molecule_key,raw,input_error,status) '
                'VALUES (?,?,?,?,?)',
                (line, molecule_key, dumps(record), input_error,
                 'input_error' if input_error else 'pending'),
            )
        if spectrum_count and spectrum_count % 1000 == 0:
            db.commit()
            print(f'{split_name} indexed={spectrum_count:,} spectra', flush=True)
    db.execute("INSERT OR REPLACE INTO metadata VALUES ('indexed','true')")
    db.commit()
    print(
        f'{split_name}: indexed {molecule_count:,} molecules / {spectrum_count:,} spectra',
        flush=True,
    )


def index_inputs(db, args):
    """Join using each spectrum's SMILES, never by list position or spectrum index."""
    if db.execute("SELECT value FROM metadata WHERE key='indexed'").fetchone():
        return
    def register(smiles, source, position):
        try:
            key, canonical = canonicalize(smiles)
            db.execute('INSERT OR IGNORE INTO molecules(key,canonical) VALUES (?,?)', (key, canonical))
            error = None
        except Exception as exc:
            key, error = None, f'{type(exc).__name__}: {exc}'
        db.execute('INSERT OR REPLACE INTO aliases VALUES (?,?,?,?,?)',
                   (source, position, smiles if isinstance(smiles, str) else dumps(smiles), key, error))
        return key, error
    with args.smiles.open(encoding='utf-8-sig') as stream:
        smiles_list = strict_loads(stream.read())
    if not isinstance(smiles_list, list):
        raise ValueError('all_smiles.json must contain a JSON list of SMILES strings')
    for position, smiles in enumerate(smiles_list):
        if args.limit_molecules is not None and position >= args.limit_molecules:
            break
        register(smiles, 'smiles_json', position)
        if position % 1000 == 0:
            db.commit()
    del smiles_list
    if args.stage != 'enumerate':
        count = 0
        with args.spectra.open(encoding='utf-8-sig') as stream:
            for line, raw in enumerate(stream, 1):
                if not raw.strip():
                    continue
                if args.limit_spectra is not None and count >= args.limit_spectra:
                    break
                count += 1
                key, error = None, None
                try:
                    record = strict_loads(raw)
                    if not isinstance(record, dict):
                        raise ValueError('JSONL line must contain an object')
                    key, error = register(record.get('smiles'), 'spectra_jsonl', line)
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                db.execute('INSERT OR IGNORE INTO spectra(line,molecule_key,raw,input_error,status) VALUES (?,?,?,?,?)',
                           (line, key, raw.rstrip('\n'), error, 'input_error' if error else 'pending'))
                if count % 1000 == 0:
                    db.commit()
                    print(f'Indexed {count} spectra', flush=True)
    db.execute("INSERT OR REPLACE INTO metadata VALUES ('indexed','true')")
    db.commit()


def run_enumeration(db, args, settings):
    if args.retry_failed:
        db.execute("UPDATE molecules SET status='pending',error=NULL WHERE status='error'")
        db.commit()
    rows = db.execute("SELECT key,canonical FROM molecules WHERE status='pending' ORDER BY rowid").fetchall()
    jobs = ((key, canonical, settings, args.timeout, args.include_fragment_smiles) for key, canonical in rows)
    total, done, failures, last = len(rows), 0, 0, time.monotonic()
    print(f'Enumerating {total} uncached structures with {args.workers} worker(s)', flush=True)
    for key, status, blob, error, seconds in bounded_results(enumerate_job, jobs, args.workers):
        db.execute('UPDATE molecules SET status=?,graph=?,error=?,seconds=? WHERE key=?',
                   (status, blob, error, seconds, key))
        done += 1
        failures += status == 'error'
        if done % 20 == 0 or done == total or time.monotonic() - last > 10:
            db.commit()
            print(f'Enumeration {done}/{total}; failed={failures}', flush=True)
            last = time.monotonic()
    db.commit()


def run_annotations(db, args, settings, db_path):
    if args.retry_failed:
        db.execute("UPDATE spectra SET status='pending',error=NULL WHERE status='error'")
        db.commit()
    total = db.execute("SELECT count(*) FROM spectra WHERE status='pending'").fetchone()[0]
    def jobs():
        # A dedicated reader avoids invalidating the streaming SELECT by writes.
        reader = sqlite3.connect(db_path)
        try:
            for line, key, raw in reader.execute("SELECT line,molecule_key,raw FROM spectra WHERE status='pending' ORDER BY line"):
                yield line, key, raw, str(db_path), settings, args.timeout
        finally:
            reader.close()
    done, failures, last = 0, 0, time.monotonic()
    print(f'Annotating {total} uncached spectra', flush=True)
    for line, status, blob, error, seconds in bounded_results(annotation_job, jobs(), args.workers):
        db.execute('UPDATE spectra SET status=?,result=?,error=?,seconds=? WHERE line=?',
                   (status, blob, error, seconds, line))
        done += 1
        failures += status == 'error'
        if done % 20 == 0 or done == total or time.monotonic() - last > 10:
            db.commit()
            print(f'Annotation {done}/{total}; failed={failures}', flush=True)
            last = time.monotonic()
    db.commit()


@contextmanager
def atomic_text(path, compressed=False, compression_level=None):
    temporary = path.with_name(path.name + '.tmp')
    if compressed:
        gzip_options = {} if compression_level is None else {
            'compresslevel': compression_level,
        }
        stream_context = gzip.open(temporary, 'wt', encoding='utf-8', newline='', **gzip_options)
    else:
        stream_context = open(temporary, 'wt', encoding='utf-8', newline='')
    with stream_context as stream:
        yield stream
    with open(temporary, 'rb') as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    if os.name != 'nt':
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass


def export_results(db, args, settings, signature):
    out = args.output
    counts = {'molecules': dict(db.execute('SELECT status,count(*) FROM molecules GROUP BY status')),
              'spectra': dict(db.execute('SELECT status,count(*) FROM spectra GROUP BY status'))}
    with atomic_text(out / 'molecules.jsonl.gz', True) as stream:
        for key, canonical, status, blob, error, seconds in db.execute('SELECT * FROM molecules ORDER BY rowid'):
            graph = unpack(blob) if blob else {'molecule_key': key, 'canonical_smiles_no_stereo': canonical}
            graph.update(status=status, error=error, enumeration_seconds=seconds)
            stream.write(dumps(graph) + '\n')
    with atomic_text(out / 'smiles_mapping.jsonl.gz', True) as stream:
        for source, position, smiles, key, error in db.execute('SELECT * FROM aliases ORDER BY source,position'):
            stream.write(dumps(dict(source=source, position=position, original_smiles=smiles,
                                   molecule_key=key, error=error)) + '\n')
    n_selected = n_matched = n_input = n_matches = 0
    n_any_candidate_peaks = n_precursor_matched_peaks = n_precursor_matches = 0
    n_strict_ppm_matched = n_rounding_only_matched = 0
    n_rounding_only_candidates = n_truncated_occurrence_peaks = 0
    n_incomplete_occurrence_peaks = 0
    n_peaks_without_preserved_mz_precision = 0
    n_unsupported_spectra = n_unsupported_input_peaks = 0
    columns = ['input_line_number', 'spectrum_index', 'molecule_key', 'peak_index',
               'mz', 'mz_raw', 'mz_precision_source', 'intensity', 'normalized_intensity',
               'status', 'mass_match_precision_status', 'annotation_search_status',
               'candidate_occurrence_search_truncated',
               'candidate_occurrence_search_incomplete', 'candidate_rank',
               'candidate_role', 'fragment_is_precursor_graph',
               'fragment_candidate_count', 'precursor_candidate_count',
               'frag_hash', 'base_formula', 'candidate_product_formula',
               'ion_formula', 'ion_hypothesis', 'chemical_event_type',
               'candidate_evidence_tier', 'event_rule_id', 'event_id',
               'hydrogen_shift', 'hydrogen_transfer', 'charge_localization_status',
               'graph_edits',
               'candidate_product_smiles', 'candidate_product_structure_status',
               'complementary_product_formula', 'complementary_product_smiles',
               'complementary_product_structure_status', 'formula_balance_status',
               'ion_charge', 'theoretical_mz', 'mass_error_da', 'mass_error_ppm',
               'effective_tolerance_da', 'weighted_cut_score', 'tree_depth',
               'upstream_max_broken', 'boundary_bond_count', 'atom_mask_decimal',
               'atom_indices_upstream', 'atom_indices_original_smiles',
               'atom_indices_original_smiles_status',
               'boundary_bonds_original_smiles',
               'boundary_bonds_original_smiles_status', 'fragment_smiles',
               'ion_state_origin', 'rounding_tolerance_da', 'is_mass_compatible',
               'is_strict_ppm_compatible', 'matched_only_by_rounding',
               'is_topology_compatible', 'posterior_probability',
               'candidate_occurrences', 'candidate_occurrences_complete',
               'occurrence_count_found', 'occurrence_count_is_lower_bound',
               'occurrence_search_status', 'top_level_indices_scope']
    with atomic_text(out / 'annotations.jsonl.gz', True) as annotated, \
         atomic_text(out / 'peak_annotations.tsv.gz', True) as peaks, \
         atomic_text(out / 'errors.jsonl') as errors:
        writer = csv.DictWriter(peaks, fieldnames=columns, delimiter='\t', extrasaction='ignore')
        writer.writeheader()
        for line, key, raw, input_error, status, blob, error, seconds in db.execute('SELECT * FROM spectra ORDER BY line'):
            if blob:
                result = unpack(blob)
                coverage = result['coverage']
                if result.get('status') == 'ok':
                    n_selected += coverage['n_selected_peaks']
                    n_matched += coverage['n_matched_peaks']
                    n_input += coverage['n_input_peaks']
                    n_matches += coverage['n_peak_fragment_ion_hypotheses']
                    n_any_candidate_peaks += coverage['n_peaks_with_any_candidate']
                    n_precursor_matched_peaks += coverage['n_precursor_matched_peaks']
                    n_precursor_matches += coverage['n_precursor_ion_hypotheses']
                    n_strict_ppm_matched += coverage['n_strict_ppm_matched_peaks']
                    n_rounding_only_matched += coverage['n_rounding_only_matched_peaks']
                    n_rounding_only_candidates += coverage['n_rounding_only_candidate_hypotheses']
                    n_truncated_occurrence_peaks += coverage['n_peaks_with_truncated_occurrence_search']
                    n_incomplete_occurrence_peaks += coverage['n_peaks_with_incomplete_occurrence_search']
                    n_peaks_without_preserved_mz_precision += coverage[
                        'n_selected_peaks_without_preserved_mz_precision'
                    ]
                else:
                    n_unsupported_spectra += 1
                    n_unsupported_input_peaks += coverage['n_input_peaks']
                for peak in result['peak_annotations']:
                    base = {'input_line_number': line, 'spectrum_index': result['spectrum_index'],
                            'molecule_key': key, **peak}
                    candidates = peak['candidates']
                    if candidates:
                        for rank, candidate in enumerate(candidates, 1):
                            row = {**base, **candidate, 'candidate_rank': rank}
                            for json_column in (
                                    'candidate_occurrences', 'hydrogen_transfer', 'graph_edits'):
                                row[json_column] = dumps(candidate.get(json_column))
                            writer.writerow(row)
                    else:
                        writer.writerow(base)
            else:
                try:
                    original = strict_loads(raw)
                except Exception:
                    original = {'unparsed_jsonl_text': raw}
                result = dict(input_line_number=line, molecule_key=key, status=status,
                              original_record=original, error=input_error or error)
                errors.write(dumps(dict(stage='spectrum', input_line_number=line,
                                        molecule_key=key, error=input_error or error)) + '\n')
            result['annotation_seconds'] = seconds
            annotated.write(dumps(result) + '\n')
        for key, canonical, error in db.execute("SELECT key,canonical,error FROM molecules WHERE status!='ok'"):
            errors.write(dumps(dict(stage='enumeration', molecule_key=key, smiles=canonical, error=error)) + '\n')
        for source, position, smiles, error in db.execute('SELECT source,position,smiles,error FROM aliases WHERE error IS NOT NULL'):
            errors.write(dumps(dict(stage='input', source=source, position=position, smiles=smiles, error=error)) + '\n')
    manifest = {
        'adapter_version': ADAPTER_VERSION, 'upstream_commit': UPSTREAM_COMMIT,
        'upstream_url': UPSTREAM_URL, 'upstream_source_sha256': UPSTREAM_SHA256,
        'settings': settings, 'input_and_runtime_signature': signature,
        'counts': counts, 'n_input_peaks_in_successful_spectra': n_input,
        'n_unsupported_spectra': n_unsupported_spectra,
        'n_unsupported_input_peaks': n_unsupported_input_peaks,
        'n_selected_peaks': n_selected, 'n_matched_effective_tolerance_peaks': n_matched,
        'n_peaks_with_any_candidate': n_any_candidate_peaks,
        'n_precursor_matched_peaks': n_precursor_matched_peaks,
        'n_strict_ppm_matched_peaks': n_strict_ppm_matched,
        'n_rounding_only_matched_peaks': n_rounding_only_matched,
        'n_rounding_only_candidate_hypotheses': n_rounding_only_candidates,
        'n_peaks_with_truncated_occurrence_search': n_truncated_occurrence_peaks,
        'n_peaks_with_incomplete_occurrence_search': n_incomplete_occurrence_peaks,
        'n_selected_peaks_without_preserved_mz_precision': n_peaks_without_preserved_mz_precision,
        'n_peak_fragment_ion_hypotheses': n_matches,
        'n_precursor_ion_hypotheses': n_precursor_matches,
        'aggregate_effective_tolerance_peak_coverage': n_matched / n_selected if n_selected else None,
        'aggregate_strict_ppm_peak_coverage': n_strict_ppm_matched / n_selected if n_selected else None,
        'aggregate_rounding_only_peak_coverage': n_rounding_only_matched / n_selected if n_selected else None,
        'coverage_is_not_annotation_accuracy_or_verified_chemistry': True,
        'candidate_rank_is_not_a_probability': True,
        'notice': ANNOTATION_NOTICE,
        'timeout_seconds_per_task': args.timeout,
        'full_dag_is_unpruned': True,
        'upstream_nominal_EI_peak_matching_used': False,
        'upstream_adduct_ion_matching_used': False,
        'custom_msms_adduct_exact_mass_matching_used': True,
        'all_valid_peaks_in_supported_msms_annotated_unless_max_peaks_set': True,
    }
    with atomic_text(out / 'manifest.json') as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, default=json_default)
    print(json.dumps(counts, ensure_ascii=False), flush=True)
    print(f'Outputs: {out.resolve()}', flush=True)
    return counts


def export_split_annotation(db, args):
    """Write one grouped JSON annotation file, preserving the input split shape."""
    output_suffix = '.json.gz' if args.split_output_compression == 'gzip' else '.json'
    output_path = args.output / f'{args.split_name}_annotation{output_suffix}'
    temporary_path = output_path.with_name(output_path.name + '.tmp')
    source = f'{args.split_name}_json'
    molecule_limit = args.limit_molecules
    spectrum_limit = args.limit_spectra
    total_spectra = db.execute('SELECT count(*) FROM spectra').fetchone()[0]
    if spectrum_limit is not None:
        total_spectra = min(total_spectra, spectrum_limit)
    molecule_position = spectrum_count = annotated_count = unsupported_count = error_count = 0
    started = last_progress = time.monotonic()
    last_reported_molecules = 0
    completion_reported = False

    compressed = args.split_output_compression == 'gzip'
    with atomic_text(output_path, compressed=compressed, compression_level=1) as stream:
        def report_export_progress():
            nonlocal last_progress, last_reported_molecules, completion_reported
            now = time.monotonic()
            complete = total_spectra > 0 and spectrum_count >= total_spectra
            if (molecule_position - last_reported_molecules < 1000
                    and not (complete and not completion_reported)
                    and now - last_progress < 30):
                return
            stream.flush()
            written_bytes = temporary_path.stat().st_size if temporary_path.exists() else 0
            elapsed = now - started
            if total_spectra:
                progress = 100.0 * spectrum_count / total_spectra
                spectrum_progress = (
                    f'spectra={spectrum_count:,}/{total_spectra:,} ({progress:.1f}%)'
                )
            else:
                spectrum_progress = f'spectra={spectrum_count:,}'
            print(
                f'{args.split_name}: export progress molecules_read={molecule_position:,}; '
                f'{spectrum_progress}; written={written_bytes / (1024 ** 3):.2f} GiB; '
                f'elapsed={elapsed:.0f}s',
                flush=True,
            )
            last_progress = now
            last_reported_molecules = molecule_position
            completion_reported = completion_reported or complete

        print(
            f'{args.split_name}: exporting grouped JSON; spectra=0/{total_spectra:,}; '
            f'compression={args.split_output_compression}',
            flush=True,
        )
        stream.write('{')
        first_molecule = True
        for inchikey, molecule in iter_split_json(args.split_path):
            if molecule_limit is not None and molecule_position >= molecule_limit:
                break
            position = molecule_position
            molecule_position += 1
            spectra = molecule.get('spectra')
            if not isinstance(spectra, list):
                spectra = []
            if spectrum_limit is not None:
                remaining = spectrum_limit - spectrum_count
                if remaining <= 0:
                    break
                spectra = spectra[:remaining]
            if not spectra and args.stage != 'enumerate':
                report_export_progress()
                continue

            alias = db.execute(
                'SELECT smiles,error FROM aliases WHERE source=? AND position=?',
                (source, position),
            ).fetchone()
            smiles = alias[0] if alias else None
            molecule_out = dict(molecule)
            molecule_out['inchikey'] = molecule_out.get('inchikey') or inchikey
            molecule_out['smiles'] = smiles
            annotated_spectra = []

            if args.stage == 'enumerate':
                for spectrum in spectra:
                    spectrum_count += 1
                    spectrum_out = dict(spectrum) if isinstance(spectrum, dict) else {
                        'source_spectrum': spectrum,
                    }
                    spectrum_out['annotation'] = {'status': 'not_run_enumerate_only'}
                    annotated_spectra.append(spectrum_out)
            else:
                for spectrum in spectra:
                    spectrum_count += 1
                    row = db.execute(
                        'SELECT status,result,error,input_error FROM spectra WHERE line=?',
                        (spectrum_count,),
                    ).fetchone()
                    if row is None:
                        status, blob, error, input_error = (
                            'error', None, 'missing indexed spectrum row', None
                        )
                    else:
                        status, blob, error, input_error = row

                    if blob:
                        result = unpack(blob)
                        spectrum_out = dict(result.get('original_record') or {})
                        annotation = {
                            key: value for key, value in result.items()
                            if key not in {
                                'original_record', 'input_line_number',
                                'spectrum_index', 'molecule_key',
                            }
                        }
                        if result.get('status') == 'ok':
                            annotated_count += 1
                        elif result.get('status') in (
                                'unsupported_spectrum_type', 'missing_spectrum_type',
                                'unsupported_precursor_type',
                                'unsupported_precursor_isotope_variant'):
                            unsupported_count += 1
                        else:
                            error_count += 1
                    else:
                        spectrum_out = dict(spectrum) if isinstance(spectrum, dict) else {
                            'source_spectrum': spectrum,
                        }
                        spectrum_out.update(
                            smiles=smiles,
                            inchikey=inchikey,
                            sample_id=f'{args.split_name}-{spectrum_count:08d}',
                            spectrum_index=(
                                spectrum.get('id') or spectrum_count
                                if isinstance(spectrum, dict) else spectrum_count
                            ),
                        )
                        annotation = {
                            'status': status,
                            'error': input_error or error or (alias[1] if alias else None),
                        }
                        error_count += 1
                    spectrum_out['annotation'] = annotation
                    annotated_spectra.append(spectrum_out)

            molecule_out['spectra'] = annotated_spectra
            if not first_molecule:
                stream.write(',')
            first_molecule = False
            stream.write(json.dumps(inchikey, ensure_ascii=False, separators=(',', ':')) + ':')
            molecule_json = json.dumps(
                molecule_out, ensure_ascii=False, separators=(',', ':'),
                default=json_default,
            )
            stream.write(molecule_json)
            report_export_progress()
        stream.write('}')

    print(
        f'{args.split_name}: JSON={output_path.resolve()}; '
        f'annotated={annotated_count:,}; unsupported={unsupported_count:,}; '
        f'errors={error_count:,}',
        flush=True,
    )
    counts = {'spectra': {
        'ok': annotated_count, 'unsupported': unsupported_count, 'error': error_count,
    }}
    manifest_path = output_path.with_name(output_path.name + '.manifest.json')
    temporary_manifest = manifest_path.with_name(manifest_path.name + '.tmp')
    temporary_manifest.write_text(
        json.dumps({
            'schema_version': 1,
            'split': args.split_name,
            'annotation_file': output_path.name,
            'counts': counts,
        }, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    os.replace(temporary_manifest, manifest_path)
    return counts


def cleanup_split_work(work_root, split_names):
    """Remove only this script's known SQLite files after successful exports."""
    for split_name in split_names:
        work_dir = work_root / split_name
        for name in ('checkpoint.sqlite3', 'checkpoint.sqlite3-wal', 'checkpoint.sqlite3-shm'):
            (work_dir / name).unlink(missing_ok=True)
        try:
            work_dir.rmdir()
        except OSError:
            pass
    try:
        work_root.rmdir()
    except OSError:
        pass


def self_test():
    """Check heavy-atom enumeration, adduct masses, and all-peak annotation."""
    settings = dict(
        max_tree_depth=3, max_broken_bonds=6, num_h_shifts=0,
        detect_isotope_patterns=False, max_peaks=0,
        mass_tolerance_ppm=10.0, rounding_aware=True,
        max_rounding_tolerance_da=0.05, max_occurrences=20,
        hydrogen_transfer_hypotheses=True, mclafferty_rearrangement=True,
    )
    tested = []
    for smiles, expected in [('C', 1), ('CC', 2), ('CCO', 6), ('c1ccccc1', 8)]:
        key, canonical = canonicalize(smiles)
        engine = FragmentEngine(canonical, make_params(settings))
        engine.generate_fragments()
        assert len(engine.frag_to_entry) == expected, (smiles, len(engine.frag_to_entry))
        source_mappings, source_mapping_status, _ = source_atom_mapping_options(engine, smiles)
        assert source_mappings and len(source_mappings[0]) == engine.natoms
        inverse_mappings = invert_source_mappings(source_mappings)
        mapped_all, mapped_status = map_engine_atom_set(
            range(engine.natoms), inverse_mappings, source_mapping_status,
        )
        assert mapped_all == list(range(engine.natoms))
        assert mapped_status in ('unique', 'unique_atom_set_across_symmetry')
        graph = export_full_dag(engine, key, canonical)
        assert all(e['parent_hash'] in graph['nodes'] and e['child_hash'] in graph['nodes'] for e in graph['edges'])
        root = next(f for f in engine.frag_to_entry.values() if f.tree_depth == 0)
        formula_counts = parse_formula_counts(root.form)
        proton_mass = (formula_exact_mass(Counter(formula_counts) + Counter({'H': 1}))
                       - ELECTRON_MASS)
        raw = {
            'smiles': smiles, 'spectrum_index': 7, 'ionization': 'ESI',
            'spectrum_type': 'MS2', 'ion_mode': 'positive',
            'precursor_type': '[M+H]+', 'precursor_mz': proton_mass,
            'peaks': [
                {'mz': proton_mass, 'intensity': 100},
                {'mz': 9999.0, 'intensity': 50},
                {'mz': 1.0, 'intensity': 0.5},
            ],
        }
        result = analyze_record(raw, engine, graph, settings, 1)
        assert result['schema'] == 'icicle_msms_fragment_hypothesis_annotation_v7'
        assert result['coverage']['n_selected_peaks'] == 3
        assert result['peak_annotations'][0]['status'] == 'precursor_match_only'
        assert result['peak_annotations'][0]['candidates'][0]['fragment_is_precursor_graph']
        assert result['peak_annotations'][0]['candidates'][0]['candidate_role'] == 'precursor'
        assert result['coverage']['n_matched_peaks'] == 0
        assert result['coverage']['n_precursor_matched_peaks'] == 1
        assert result['peak_annotations'][1]['status'] == 'unmatched_within_search_budget'
        assert result['peak_annotations'][2]['status'] == 'unmatched_within_search_budget'
        assert result['precursor_mass_check']['status'] == 'mass_consistent'
        assert result['original_record'] == raw
        if smiles == 'C':
            dimer_counts = Counter(formula_counts)
            for element in list(dimer_counts):
                dimer_counts[element] *= 2
            dimer_counts['H'] += 1
            dimer_mz = formula_exact_mass(dimer_counts) - ELECTRON_MASS
            dimer_record = dict(
                raw,
                precursor_type='[2M+H]+',
                precursor_mz=dimer_mz,
                peaks=[[dimer_mz, 100.0]],
            )
            dimer_annotation = analyze_record(
                dimer_record, engine, graph, settings, 2,
            )
            dimer_candidate = dimer_annotation['peak_annotations'][0]['candidates'][0]
            assert dimer_annotation['precursor_mass_check']['status'] == 'mass_consistent'
            assert dimer_candidate['chemical_event_type'] == 'multimer_precursor_ion'
            assert dimer_candidate['candidate_role'] == 'precursor'
            assert not dimer_candidate['fragment_is_precursor_graph']
        unsupported = analyze_record(
            dict(raw, spectrum_type='MS1'), engine, graph, settings, 2,
        )
        assert unsupported['status'] == 'unsupported_spectrum_type'
        assert all(not peak['candidates'] for peak in unsupported['peak_annotations'])
        assert all(peak['status'] == 'unsupported_spectrum_type'
                   for peak in unsupported['peak_annotations'])
        missing_type = analyze_record(
            dict(raw, spectrum_type=None), engine, graph, settings, 3,
        )
        assert missing_type['status'] == 'missing_spectrum_type'
        assert all(not peak['candidates'] for peak in missing_type['peak_annotations'])
        unparsed_precursor = analyze_record(
            dict(raw, precursor_type='[M+H+2x]+'), engine, graph, settings, 4,
        )
        assert unparsed_precursor['status'] == 'unsupported_precursor_type'
        assert all(not peak['candidates'] for peak in unparsed_precursor['peak_annotations'])
        isotope_precursor = analyze_record(
            dict(raw, precursor_type='[M+H+2i]+'), engine, graph, settings, 5,
        )
        assert isotope_precursor['status'] == 'unsupported_precursor_isotope_variant'
        assert all(not peak['candidates'] for peak in isotope_precursor['peak_annotations'])
        tested.append({'smiles': smiles, 'nodes': expected})
    pair_peaks, _, pair_selected, _ = prepare_peaks(
        {'peaks': [[45.0, 10], [46.0, 5]]}, max_peaks=64
    )
    assert pair_selected == [0, 1]
    assert [peak['mz'] for peak in pair_peaks] == [45.0, 46.0]
    am, states = product_ion_hypotheses({
        'precursor_type': '[M+NH4]+', 'ion_mode': 'positive'})
    assert am['adduct_parsed'] and states[0]['atom_delta'] == Counter({'H': 1})
    assert any(s['atom_delta'] == Counter({'N': 1, 'H': 4}) for s in states)
    negative, neg_states = product_ion_hypotheses({
        'precursor_type': '[M-H]-', 'ion_mode': 'negative'})
    assert negative['charge'] == -1 and neg_states[0]['atom_delta'] == Counter({'H': -1})
    negative_short = parse_precursor_ion({'ion_mode': 'N'})
    positive_short = parse_precursor_ion({'ion_mode': 'P'})
    assert negative_short['mode'] == 'negative' and negative_short['charge'] == -1
    assert positive_short['mode'] == 'positive' and positive_short['charge'] == 1
    inferred_positive = precursor_mass_check({
        'ion_mode': 'P', 'precursor_mz': (
            formula_exact_mass(Counter({'C': 2, 'H': 5})) - ELECTRON_MASS
        ),
    }, 'C2H4')
    assert inferred_positive['status'] == 'mass_consistent'
    assert inferred_positive['mass_basis'] == 'assumed_protonation_or_deprotonation_from_mode'
    inferred_negative = precursor_mass_check({
        'ion_mode': 'N', 'precursor_mz': (
            formula_exact_mass(Counter({'C': 2, 'H': 3})) + ELECTRON_MASS
        ),
    }, 'C2H4')
    assert inferred_negative['status'] == 'mass_consistent'
    conflict = parse_precursor_ion({'precursor_type': '[M+H]+', 'ion_mode': 'N'})
    assert conflict['mode'] == 'positive' and not conflict['ion_mode_consistent_with_charge']
    sodium, na_states = product_ion_hypotheses({
        'precursor_type': '[M+Na]+', 'ion_mode': 'positive'})
    assert sodium['adduct_parsed'] and na_states[0]['atom_delta'] == Counter({'Na': 1})
    multicharge, multi_states = product_ion_hypotheses({
        'precursor_type': '[M+2H]2+', 'ion_mode': 'positive'})
    assert multicharge['charge'] == 2 and [s['charge'] for s in multi_states] == [1, 2]
    formate, fa_states = product_ion_hypotheses({
        'precursor_type': '[M+FA-H]-', 'ion_mode': 'negative'})
    assert formate['adduct_parsed'] and fa_states[0]['atom_delta'] == Counter({'H': -1})
    radical, radical_states = product_ion_hypotheses({
        'precursor_type': '[M]+', 'ion_mode': 'positive'})
    assert radical_states[0]['atom_delta'] == Counter()
    for element in ('V', 'Cu', 'Ag', 'Sn', 'Pt', 'Au'):
        assert element in element_to_ind and ELEMENT_TO_MASS[element] > 0
    isotope_key, isotope_smiles = canonicalize('[2H]O')
    _, isotope_status, _, isotope_error, _ = enumerate_job(
        (isotope_key, isotope_smiles, settings, 0, False),
    )
    assert isotope_status == 'error' and 'isotope-labelled structures are unsupported' in isotope_error
    cat, cat_states = product_ion_hypotheses({'precursor_type': '[Cat]+'})
    assert cat['adduct_parsed'] and cat['base_species'] == 'CAT'
    assert cat_states[0]['atom_delta'] == Counter() and cat_states[0]['charge'] == 1
    anion, anion_states = product_ion_hypotheses({'precursor_type': '[An]-'})
    assert anion['adduct_parsed'] and anion['base_species'] == 'AN'
    assert anion_states[0]['atom_delta'] == Counter() and anion_states[0]['charge'] == -1
    dimer, dimer_states = product_ion_hypotheses({'precursor_type': '[2M+H]+'})
    assert dimer['adduct_parsed'] and dimer['molecule_multiplier'] == 2
    assert precursor_type_status({'precursor_type': '[2M+H]+'}) == (
        'supported_multimer_monomer_products_only'
    )
    assert dimer_states[0]['atom_delta'] == Counter({'H': 1})
    assert 'monomer_product_after_multimer_dissociation' in dimer_states[0]['origin']
    dimer_mass_record = {
        'precursor_type': '[2M+H]+', 'precursor_mz': (
            formula_exact_mass(Counter({'C': 4, 'H': 9})) - ELECTRON_MASS
        ),
    }
    assert precursor_mass_check(dimer_mass_record, 'C2H4')['status'] == 'mass_consistent'
    isotopologue, isotope_states = product_ion_hypotheses({
        'precursor_type': '[M+H+2i]+', 'ion_mode': 'P'})
    assert isotopologue['adduct_parsed'] and isotopologue['isotope_offset'] == 2
    assert not isotope_states
    assert precursor_type_status({'precursor_type': '[M+H+2i]+'}) == (
        'unsupported_precursor_isotope_variant'
    )
    unparsed, unparsed_states = product_ion_hypotheses({
        'precursor_type': '[M+H+2x]+'})
    assert not unparsed['adduct_parsed'] and not unparsed_states
    assert precursor_type_status({'precursor_type': '[M+H+2x]+'}) == (
        'unsupported_precursor_type'
    )
    assert peak_rounding_tolerance('45.96', 0.05) == 0.005
    assert peak_rounding_tolerance('45.9600', 0.05) == 0.00005
    assert peak_rounding_tolerance('1467.0', 0.05) == 0.05
    raw_peak_record = strict_loads('{"peaks":[[45.9600,10.0]]}')
    raw_peak_annotation, _, _, _ = prepare_peaks(raw_peak_record, max_peaks=0)
    assert raw_peak_annotation[0]['mz_raw'] == '45.9600'
    integer_mz_record = strict_loads('{"peaks":[[45,10]]}')
    integer_mz_annotation, _, _, _ = prepare_peaks(integer_mz_record, max_peaks=0)
    assert integer_mz_annotation[0]['mz_raw'] == '45'
    assert peak_rounding_tolerance(integer_mz_annotation[0]['mz_raw'], 0.05) == 0.05
    combined_tolerance, rounding_component = effective_peak_tolerance(
        1000.0, '1000.0', 10.0, 0.05,
    )
    assert rounding_component == 0.05
    assert abs(combined_tolerance - 0.06) < 1e-12
    assert signature_text(strict_loads('{"mz":45.9600}')) != signature_text(
        strict_loads('{"mz":45.96}')
    )
    assert spectrum_type_status({'spectrum_type': 'MS2'}) == 'supported_msms'
    assert spectrum_type_status({'spectrum_type': 'MS/MS'}) == 'supported_msms'
    assert spectrum_type_status({'spectrum_type': 'MS1'}) == 'unsupported_non_msms'
    assert spectrum_type_status({}) == 'missing_spectrum_type'
    tautomer_source = Chem.MolFromSmiles('CCNC(=O)C')
    tautomer_target = Chem.MolFromSmiles('CCN=C(O)C')
    tautomer_engine = SimpleNamespace(
        inchi=Chem.MolToInchi(tautomer_target), mol=tautomer_target,
    )
    tautomer_maps, tautomer_status, tautomer_method = source_atom_mapping_options(
        tautomer_engine, 'CCNC(=O)C',
    )
    assert tautomer_maps and tautomer_method == 'connectivity_only'
    assert tautomer_status in ('unique', 'ambiguous_symmetry')
    kekule_target = Chem.MolFromSmiles('C1=CC=CC=C1')
    Chem.Kekulize(kekule_target, clearAromaticFlags=True)
    kekule_engine = SimpleNamespace(
        inchi=Chem.MolToInchi(kekule_target), mol=kekule_target,
    )
    aromatic_maps, aromatic_status, aromatic_method = source_atom_mapping_options(
        kekule_engine, 'c1ccccc1',
    )
    assert len(aromatic_maps) > 1
    assert aromatic_status == 'ambiguous_symmetry'
    assert aromatic_method == 'connectivity_only'
    induced_mol = Chem.MolFromSmiles('CCC.C1CC1')
    induced_engine = SimpleNamespace(inchi=Chem.MolToInchi(induced_mol), mol=induced_mol)
    induced_occurrences = fragment_occurrences(induced_engine, [0, 1, 2], max_occurrences=20)
    assert induced_occurrences['occurrence_search_status'] == 'complete'
    assert [row['atom_indices_upstream'] for row in induced_occurrences['candidate_occurrences']] == [[0, 1, 2]]
    biphenyl = Chem.MolFromSmiles('c1ccccc1-c1ccccc1')
    Chem.Kekulize(biphenyl, clearAromaticFlags=True)
    phenyl_engine = SimpleNamespace(inchi=Chem.MolToInchi(biphenyl), mol=biphenyl)
    phenyl_occurrences = fragment_occurrences(phenyl_engine, list(range(6)), max_occurrences=20)
    assert len(phenyl_occurrences['candidate_occurrences']) == 2
    aromatic_and_saturated_rings = Chem.MolFromSmiles('c1ccccc1.C1CCCCC1')
    Chem.Kekulize(aromatic_and_saturated_rings, clearAromaticFlags=True)
    mixed_ring_engine = SimpleNamespace(
        inchi=Chem.MolToInchi(aromatic_and_saturated_rings),
        mol=aromatic_and_saturated_rings,
    )
    mixed_ring_occurrences = fragment_occurrences(
        mixed_ring_engine, list(range(6)), max_occurrences=20,
    )
    assert [row['atom_indices_upstream'] for row in
            mixed_ring_occurrences['candidate_occurrences']] == [list(range(6))]
    different_hydrogen_counts = Chem.MolFromSmiles('C.CC')
    hydrogen_engine = SimpleNamespace(
        inchi=Chem.MolToInchi(different_hydrogen_counts),
        mol=different_hydrogen_counts,
    )
    methane_occurrences = fragment_occurrences(
        hydrogen_engine, [0], max_occurrences=20,
    )
    assert [row['atom_indices_upstream'] for row in
            methane_occurrences['candidate_occurrences']] == [[0]]

    mclafferty_key, mclafferty_smiles = canonicalize('CC(=O)CCC')
    mclafferty_engine = FragmentEngine(mclafferty_smiles, make_params(settings))
    mclafferty_engine.generate_fragments()
    carbonyl_carbon = next(
        atom.GetIdx() for atom in mclafferty_engine.mol.GetAtoms()
        if atom.GetSymbol() == 'C' and any(
            neighbor.GetSymbol() == 'O'
            and mclafferty_engine.mol.GetBondBetweenAtoms(
                atom.GetIdx(), neighbor.GetIdx()).GetBondTypeAsDouble() == 2.0
            for neighbor in atom.GetNeighbors()
        )
    )
    mclafferty_case_found = False
    local_transfer_case_found = False
    mclafferty_target_fragment = None
    mclafferty_target_events = []
    for alpha in mclafferty_engine.mol.GetAtomWithIdx(carbonyl_carbon).GetNeighbors():
        if alpha.GetSymbol() != 'C':
            continue
        for beta in alpha.GetNeighbors():
            if beta.GetIdx() == carbonyl_carbon or beta.GetSymbol() != 'C':
                continue
            for gamma in beta.GetNeighbors():
                if (gamma.GetIdx() == alpha.GetIdx() or gamma.GetSymbol() != 'C'
                        or int(mclafferty_engine.atom_hs[gamma.GetIdx()]) < 1):
                    continue
                retained = set(range(mclafferty_engine.natoms)) - {
                    int(beta.GetIdx()), int(gamma.GetIdx()),
                }
                bitmask = sum(1 << index for index in retained)
                fragment = next((entry for entry in mclafferty_engine.frag_to_entry.values()
                                 if int(entry.frag) == bitmask), None)
                if fragment is None:
                    continue
                events = fragment_chemical_events(
                    mclafferty_engine, fragment, settings, 'positive',
                )
                mclafferty_case_found |= any(
                    event['chemical_event_type'] == 'mclafferty_rearrangement'
                    and event['candidate_product_structure_status'] == 'rdkit_sanitized'
                    and event['hydrogen_shift'] == 1
                    for event in events
                )
                if any(event['chemical_event_type'] == 'mclafferty_rearrangement'
                       for event in events):
                    mclafferty_target_fragment = fragment
                    mclafferty_target_events = events
                local_transfer_case_found |= any(
                    event['chemical_event_type'] == 'local_hydrogen_transfer'
                    and event['candidate_product_structure_status'] == 'rdkit_sanitized'
                    for event in events
                )
    assert mclafferty_case_found, mclafferty_smiles
    assert local_transfer_case_found, mclafferty_smiles
    assert all(
        event['formula_balance_status'] == 'balanced_across_cleavage_products'
        for event in mclafferty_target_events
        if event['chemical_event_type'] in {
            'local_hydrogen_transfer', 'mclafferty_rearrangement'}
    )
    disabled_events = fragment_chemical_events(
        mclafferty_engine, mclafferty_target_fragment,
        dict(settings, hydrogen_transfer_hypotheses=False,
             mclafferty_rearrangement=False), 'positive',
    )
    assert all(event['chemical_event_type'] == 'direct_topology_fragment'
               for event in disabled_events)
    negative_events = fragment_chemical_events(
        mclafferty_engine, mclafferty_target_fragment, settings, 'negative',
    )
    assert all(event['chemical_event_type'] != 'mclafferty_rearrangement'
               for event in negative_events)
    mclafferty_record = {
        'smiles': mclafferty_smiles, 'spectrum_index': 8, 'ionization': 'ESI',
        'spectrum_type': 'MS2', 'ion_mode': 'positive',
        'precursor_type': '[M+H]+', 'precursor_mz': 0.0,
        'peaks': [],
    }
    _, _, mclafferty_mass_index = build_msms_mass_index(
        mclafferty_engine, mclafferty_record, settings,
    )
    mclafferty_mass = next(
        item for item in mclafferty_mass_index
        if item['chemical_event_type'] == 'mclafferty_rearrangement'
        and item['frag_hash'] == mclafferty_engine.wl_hash(mclafferty_target_fragment.frag)
    )
    mclafferty_record['peaks'] = [[mclafferty_mass['theoretical_mz'], 100.0]]
    mclafferty_root = next(
        item for item in mclafferty_engine.frag_to_entry.values()
        if item.tree_depth == 0
    )
    precursor_counts = Counter(parse_formula_counts(mclafferty_root.form))
    precursor_counts['H'] += 1
    mclafferty_record['precursor_mz'] = (
        formula_exact_mass(precursor_counts) - ELECTRON_MASS
    )
    mclafferty_graph = export_full_dag(
        mclafferty_engine, mclafferty_key, mclafferty_smiles,
    )
    mclafferty_annotation = analyze_record(
        mclafferty_record, mclafferty_engine, mclafferty_graph, settings, 4,
    )
    assert any(
        candidate['chemical_event_type'] == 'mclafferty_rearrangement'
        for candidate in mclafferty_annotation['peak_annotations'][0]['candidates']
    )
    roundtrip_annotation = unpack(pack(mclafferty_annotation))
    assert roundtrip_annotation['schema'] == 'icicle_msms_fragment_hypothesis_annotation_v7'
    assert any(
        candidate.get('formula_balance_status') == 'balanced_across_cleavage_products'
        for candidate in roundtrip_annotation['peak_annotations'][0]['candidates']
        if candidate['chemical_event_type'] == 'mclafferty_rearrangement'
    )
    assert canonicalize('CCO')[0] == canonicalize('OCC')[0]
    assert canonicalize('C[C@H](O)F')[0] == canonicalize('C[C@@H](O)F')[0]
    print(dumps({'self_test': 'passed', 'examples': tested,
                 'rdkit': rdkit.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}))


def process_output(args, settings, signature, indexer):
    args.output.mkdir(parents=True, exist_ok=True)
    work_dir = getattr(args, 'work_dir', args.output)
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = (work_dir / 'checkpoint.sqlite3').resolve()
    db = connect_database(db_path)
    try:
        old = db.execute("SELECT value FROM metadata WHERE key='signature'").fetchone()
        if old and strict_loads(old[0]) != signature:
            raise ValueError(
                f'输出目录 {args.output} 已绑定到不同的输入/配置/运行时签名；请使用新的 --output。'
            )
        db.execute("INSERT OR REPLACE INTO metadata VALUES ('signature',?)", (dumps(signature),))
        db.commit()
        indexer(db)
        run_enumeration(db, args, settings)
        if args.stage == 'all':
            run_annotations(db, args, settings, db_path)
        if args.input_format == 'splits':
            counts = export_split_annotation(db, args)
        else:
            counts = export_results(db, args, settings, signature)
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        failed = (
            counts.get('molecules', {}).get('error', 0)
            + counts.get('spectra', {}).get('error', 0)
            + counts.get('spectra', {}).get('input_error', 0)
        )
        invalid_aliases = db.execute(
            'SELECT count(*) FROM aliases WHERE error IS NOT NULL'
        ).fetchone()[0]
        return 2 if failed or invalid_aliases else 0
    finally:
        db.commit()
        db.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description='ICICLE/MAGMa fragment enumeration with adduct-aware and rule-derived MS/MS peak hypotheses.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=('Rule-derived local hydrogen-transfer and positive-mode McLafferty '
                'hypotheses are enabled by default; use the corresponding --no-* '
                'option to disable them. Matches remain hypotheses, '
                'not verified product-ion structures.'))
    parser.add_argument('--input-format', choices=['splits', 'flat'], default=None,
                        help='默认直接读取 train/validation split；flat 保留旧的 SMILES 列表 + JSONL 输入')
    parser.add_argument('--train-json', type=Path, default=DEFAULT_SPLIT_DIR / 'train.json')
    parser.add_argument('--validation-json', type=Path, default=DEFAULT_SPLIT_DIR / 'validation.json')
    parser.add_argument('--test-json', type=Path, default=None,
                        help='可选：额外处理测试 split，默认输出 test_annotation.json.gz')
    parser.add_argument('--sdf', type=Path, default=DEFAULT_SDF,
                        help='从 NIST SDF 按 InChIKey 恢复 split JSON 未包含的 SMILES')
    parser.add_argument('--smiles', type=Path, default=None,
                        help='flat 输入模式：SMILES JSON 列表')
    parser.add_argument('--spectra', type=Path, default=None,
                        help='flat 输入模式：每行一条、包含 smiles 的谱图 JSONL')
    parser.add_argument('--output', type=Path, default=None,
                        help='输出目录；默认 data/Processed data/时间戳_数据划分_fragments')
    parser.add_argument('--split-output-compression', choices=['gzip', 'none'], default='gzip',
                        help='split 模式分组 JSON 的输出压缩；gzip 无损且默认生成 *_annotation.json.gz')
    parser.add_argument('--stage', choices=['all', 'enumerate'], default='all',
                        help='enumerate 只枚举结构；all 还会注释谱图')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--timeout', type=float, default=300,
                        help='Linux per-task timeout in seconds; unsupported platforms warn and run without it; 0 disables.')
    parser.add_argument('--max-tree-depth', type=int, default=3)
    parser.add_argument('--max-broken-bonds', type=int, default=6,
                        help='Upstream expansion threshold, not a strict output boundary-bond cap')
    parser.add_argument('--max-peaks', type=int, default=0,
                        help='每条谱图按强度注释前 N 个峰；0 表示全部（默认）')
    parser.add_argument('--mass-tolerance-ppm', type=float, default=10.0)
    parser.add_argument('--rounding-aware', action=argparse.BooleanOptionalAction, default=True,
                        help='Use preserved raw m/z text for rounding tolerance; otherwise use ppm only')
    parser.add_argument('--max-rounding-tolerance-da', type=float, default=0.05)
    parser.add_argument('--max-occurrences', type=int, default=200,
                        help='Maximum parent locations exported for each WL-deduplicated fragment')
    parser.add_argument('--hydrogen-transfer-hypotheses',
                        action=argparse.BooleanOptionalAction, default=True,
                        help='Enumerate valence-checked one-H transfers across a single cut bond')
    parser.add_argument('--mclafferty-rearrangement',
                        action=argparse.BooleanOptionalAction, default=True,
                        help='Enumerate positive-mode carbonyl gamma-H McLafferty candidates')
    parser.add_argument('--include-fragment-smiles', action='store_true',
                        help='Also export subgraph SMILES; atom/bond indices are always exported')
    parser.add_argument('--limit-molecules', type=int, default=None,
                        help='调试限制：每个 split 最多读取前 N 个分子组')
    parser.add_argument('--limit-spectra', type=int, default=None,
                        help='调试限制：每个 split 最多读取 N 条谱图')
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--describe', action='store_true', help='Print effective settings and exit')
    parser.add_argument('--self-test', action='store_true', help='Run built-in checks without input files')
    args = parser.parse_args()
    if (args.workers < 1 or args.timeout < 0 or args.max_tree_depth < 0
            or args.max_broken_bonds < 0 or args.max_peaks < 0
            or args.mass_tolerance_ppm < 0 or args.max_rounding_tolerance_da < 0
            or args.max_occurrences < 1
            or not math.isfinite(args.timeout)
            or not math.isfinite(args.mass_tolerance_ppm)
            or not math.isfinite(args.max_rounding_tolerance_da)):
        parser.error('Invalid worker count, timeout or algorithm limits')
    for value in (args.limit_molecules, args.limit_spectra):
        if value is not None and value < 0:
            parser.error('Limits must be nonnegative')
    if args.input_format is None:
        args.input_format = 'flat' if args.smiles is not None or args.spectra is not None else 'splits'
    if args.input_format == 'flat':
        args.smiles = args.smiles or DEFAULT_DATA_DIR / 'all_smiles.json'
        args.spectra = args.spectra or DEFAULT_DATA_DIR / 'all_spectra.jsonl'
    if args.output is None:
        args.output = (
            default_split_annotation_dir(args.train_json)
            if args.input_format == 'splits'
            else default_split_annotation_dir(DEFAULT_DATA_DIR / 'icicle_msms' / 'train.json')
        )
    return args


def main():
    args = parse_args()
    worker_init()
    if args.self_test:
        self_test()
        return 0
    settings = dict(
        max_tree_depth=args.max_tree_depth, max_broken_bonds=args.max_broken_bonds,
        num_h_shifts=0, detect_isotope_patterns=False,
        max_peaks=args.max_peaks,
        mass_tolerance_ppm=args.mass_tolerance_ppm,
        rounding_aware=args.rounding_aware,
        max_rounding_tolerance_da=args.max_rounding_tolerance_da,
        max_occurrences=args.max_occurrences,
        hydrogen_transfer_hypotheses=args.hydrogen_transfer_hypotheses,
        mclafferty_rearrangement=args.mclafferty_rearrangement,
        cc_bond_weight=2, other_bond_weight=1,
        workers=args.workers,
        timeout_seconds_per_task=args.timeout,
    )
    if args.describe:
        print(json.dumps(dict(settings=settings, notice=ANNOTATION_NOTICE,
                              upstream_commit=UPSTREAM_COMMIT,
                              input_format=args.input_format,
                              output_dir=str(args.output),
                              train_json=str(args.train_json),
                              validation_json=str(args.validation_json),
                              test_json=str(args.test_json) if args.test_json else None), indent=2))
        return 0
    print(ANNOTATION_NOTICE, flush=True)
    print('Settings: ' + dumps(settings), flush=True)
    if args.timeout > 0 and not hasattr(signal, 'SIGALRM'):
        print(
            'WARNING: per-task timeout is unavailable on this platform; tasks will run without interruption limits.',
            flush=True,
        )
    runtime = {
        'settings': settings, 'stage': args.stage,
        'limit_molecules': args.limit_molecules, 'limit_spectra': args.limit_spectra,
        'include_fragment_smiles': args.include_fragment_smiles,
        'input_format': args.input_format,
        'upstream_commit': UPSTREAM_COMMIT, 'adapter_version': ADAPTER_VERSION,
        'python': platform.python_version(), 'rdkit': rdkit.__version__,
        'numpy': np.__version__, 'pandas': pd.__version__,
    }
    if args.input_format == 'flat':
        signature = dict(
            runtime,
            smiles=input_signature(args.smiles),
            spectra=input_signature(args.spectra) if args.stage == 'all' else None,
        )
        return process_output(
            args, settings, signature,
            lambda db: index_inputs(db, args),
        )

    split_paths = {
        'train': args.train_json,
        'validation': args.validation_json,
    }
    if args.test_json is not None:
        split_paths['test'] = args.test_json
    missing = [str(path) for path in split_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError('找不到数据 split 文件：' + ', '.join(missing))
    if not args.sdf.is_file():
        raise FileNotFoundError(f'找不到用于恢复 SMILES 的 NIST SDF：{args.sdf}')

    keys_by_split, split_content_signatures = collect_split_keys(split_paths, args)
    wanted_keys = set().union(*keys_by_split.values()) if keys_by_split else set()
    print(
        'Recovering structures from NIST SDF: '
        f'{len(wanted_keys):,} split molecules', flush=True,
    )
    smiles_by_inchikey, structure_errors = recover_split_smiles(args.sdf, wanted_keys)
    effective_structure_signature = blake2b(
        signature_text({
            'smiles': sorted(smiles_by_inchikey.items()),
            'errors': sorted(structure_errors.items()),
        }).encode('utf-8'),
        digest_size=32,
    ).hexdigest()
    print(
        f'Recovered {len(smiles_by_inchikey):,}/{len(wanted_keys):,} molecule structures',
        flush=True,
    )
    unresolved = len(wanted_keys) - len(smiles_by_inchikey)
    if unresolved:
        reason_counts = Counter(structure_errors.values())
        examples = ', '.join(
            f'{reason} ({count:,})'
            for reason, count in reason_counts.most_common(5)
        )
        print(
            f'Unresolved structures={unresolved:,}; top reasons: {examples}',
            flush=True,
        )

    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    work_root = args.output / '.work'
    for split_name, split_path in split_paths.items():
        split_args = argparse.Namespace(**vars(args))
        split_args.output = args.output
        split_args.work_dir = work_root / split_name
        split_args.split_name = split_name
        split_args.split_path = split_path
        signature = dict(
            runtime,
            split=split_name,
            split_json=input_signature(split_path, include_content_hash=False),
            split_selected_content_blake2b=split_content_signatures[split_name],
            sdf=input_signature(args.sdf, include_content_hash=False),
            sdf_effective_structure_blake2b=effective_structure_signature,
        )
        print(f'Processing {split_name} split -> {split_args.output}', flush=True)
        result = process_output(
            split_args, settings, signature,
            lambda db, name=split_name, path=split_path: index_split_inputs(
                db, split_args, name, path, smiles_by_inchikey, structure_errors
            ),
        )
        results.append(result)
        if result == 0:
            cleanup_split_work(work_root, [split_name])
    return max(results, default=0)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('Interrupted. Completed batches are cached; rerun the same command to resume.', file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        raise SystemExit(1)
