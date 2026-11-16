import pickle
import os
import pathlib
import re

from typing import Any, Sequence
from collections import Counter
from tqdm import tqdm

import os.path as osp
import numpy as np
import pandas as pd

from rdkit.Chem.rdchem import Atom
from rdkit.Chem.Scaffolds.MurckoScaffold import GetScaffoldForMol
from rdkit import Chem, RDLogger
from rdkit.Chem.rdchem import BondType as BT
from rdkit.Chem import rdFMCS

import torch
import torch.nn.functional as F

from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_dense_adj, dense_to_sparse

from src.data import utils
from src.analysis.rdkit_functions import mol2smiles, build_molecule_with_partial_charges
from src.data.abstract_dataset import MolecularDataModule, AbstractDatasetInfos

def to_list(value: Any) -> Sequence:
    if isinstance(value, Sequence) and not isinstance(value, str):
        return value
    else:
        return [value]

atom_decoder = [
    'N', 'P', 'B', 'I', 'As', 'Se', 'Cl', 'C', 'F', 'S', 'Br', 'O', 'Si',
    'Ag', 'Au', 'Co', 'Cu', 'Fe', 'Pt', 'Sn', 'V',
]


def nist20_stats_signature(datamodule):
    pickle_path = os.environ.get("MADGEN_MSGYM_PICKLE")
    if not pickle_path:
        raise RuntimeError("计算 MADGEN NIST20 统计量缺少 MADGEN_MSGYM_PICKLE。")
    pickle_path = os.path.realpath(pickle_path)
    stat = os.stat(pickle_path)
    return {
        "pickle": pickle_path,
        "pickle_size": stat.st_size,
        "pickle_mtime_ns": stat.st_mtime_ns,
        "train_size": len(datamodule.dataloaders["train"].dataset),
        "validation_size": len(datamodule.dataloaders["val"].dataset),
        "atom_decoder": atom_decoder,
    }


def compute_nist20_dataset_statistics(datamodule):
    """Compute all NIST20 graph statistics in one visible pass over train/val."""
    max_nodes_possible = 300
    n_node_counts = torch.zeros(max_nodes_possible, dtype=torch.float32)
    valency_counts = torch.zeros(3 * max_nodes_possible - 2, dtype=torch.float32)
    node_type_counts = None
    edge_type_counts = None
    bond_multipliers = torch.tensor([0, 1, 2, 3, 1.5], dtype=torch.float32)
    rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))

    for split in ("train", "val"):
        loader = datamodule.dataloaders[split]
        total_batches = len(loader)
        total_graphs = len(loader.dataset)
        if rank == 0:
            print(
                f"[MADGEN stats][rank={rank}] 开始统计 {split}: "
                f"{total_graphs:,} 个图，{total_batches:,} 个 batch。",
                flush=True,
            )

        batches = tqdm(
            loader,
            total=total_batches,
            desc=f"统计 {split} 数据",
            unit="batch",
            dynamic_ncols=True,
            disable=rank != 0,
        )
        for batch in batches:
            _, graph_sizes = torch.unique(batch.batch, return_counts=True)
            if graph_sizes.numel() and int(graph_sizes.max()) >= max_nodes_possible:
                raise ValueError(
                    f"MADGEN NIST20 图节点数超过统计上限 {max_nodes_possible - 1}。"
                )
            n_node_counts += torch.bincount(
                graph_sizes, minlength=max_nodes_possible
            ).to(dtype=n_node_counts.dtype)
            if split == "train":
                if node_type_counts is None:
                    node_type_counts = torch.zeros(batch.x.shape[1], dtype=torch.float32)
                    edge_type_counts = torch.zeros(
                        batch.edge_attr.shape[1], dtype=torch.float32
                    )
                node_type_counts += batch.x.sum(dim=0).to(dtype=node_type_counts.dtype)

                all_pairs = int((graph_sizes * (graph_sizes - 1)).sum())
                non_edges = all_pairs - int(batch.edge_index.shape[1])
                if non_edges < 0:
                    raise ValueError("MADGEN NIST20 图的边数超过可能的节点对数。")
                edge_type_counts[0] += non_edges
                edge_type_counts[1:] += batch.edge_attr.sum(dim=0)[1:].to(
                    dtype=edge_type_counts.dtype
                )

            atom_valencies = torch.zeros(batch.x.shape[0], dtype=torch.float32)
            if batch.edge_index.numel():
                edge_orders = batch.edge_attr.to(dtype=torch.float32) @ bond_multipliers
                atom_valencies.index_add_(0, batch.edge_index[0], edge_orders)
            valency_indices = atom_valencies.long()
            batch_valencies = torch.bincount(
                valency_indices, minlength=valency_counts.numel()
            )
            if batch_valencies.numel() > valency_counts.numel():
                raise ValueError("MADGEN NIST20 图的原子价超过统计上限。")
            valency_counts[:batch_valencies.numel()] += batch_valencies.to(
                dtype=valency_counts.dtype
            )

    observed_sizes = torch.nonzero(n_node_counts, as_tuple=False).flatten()
    if observed_sizes.numel() == 0 or node_type_counts is None or edge_type_counts is None:
        raise RuntimeError("MADGEN NIST20 train/validation 数据为空，无法计算统计量。")
    max_n_nodes = int(observed_sizes.max())
    n_nodes = n_node_counts[:max_n_nodes + 1]
    valency_counts = valency_counts[:3 * max_n_nodes - 2]
    if (
        n_nodes.sum() <= 0
        or node_type_counts.sum() <= 0
        or edge_type_counts.sum() <= 0
        or valency_counts.sum() <= 0
    ):
        raise RuntimeError("MADGEN NIST20 数据统计量为空。")

    return {
        "n_nodes": (n_nodes / n_nodes.sum()).tolist(),
        "node_types": (node_type_counts / node_type_counts.sum()).tolist(),
        "edge_types": (edge_type_counts / edge_type_counts.sum()).tolist(),
        "valency_distribution": (valency_counts / valency_counts.sum()).tolist(),
    }


def _load_with_progress(path, loader, description):
    """Load a binary cache with a byte progress bar on the primary rank."""
    path = os.fspath(path)
    try:
        from tqdm import tqdm
    except ImportError:
        with open(path, 'rb') as source:
            return loader(source)

    rank = int(os.environ.get('LOCAL_RANK', os.environ.get('RANK', '0')))
    with open(path, 'rb') as source:
        total = os.path.getsize(path)
        with tqdm(
            total=total,
            desc=description,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
            dynamic_ncols=True,
            disable=rank != 0,
        ) as bar:
            class ProgressReader:
                """Proxy all file operations and count bytes actually returned."""

                def __init__(self, wrapped):
                    self._wrapped = wrapped
                    self._ranges = []

                def _record_range(self, start, amount):
                    if amount <= 0:
                        return
                    end = min(total, start + amount)
                    start = max(0, start)
                    if end <= start:
                        return
                    merged = []
                    for left, right in sorted(self._ranges + [(start, end)]):
                        if merged and left <= merged[-1][1]:
                            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
                        else:
                            merged.append((left, right))
                    covered = sum(right - left for left, right in merged)
                    newly_covered = covered - sum(
                        right - left for left, right in self._ranges
                    )
                    self._ranges = merged
                    if newly_covered:
                        bar.update(newly_covered)

                def _record(self, result):
                    if result is not None:
                        amount = len(result)
                        self._record_range(self._wrapped.tell() - amount, amount)
                    return result

                def read(self, *args, **kwargs):
                    return self._record(self._wrapped.read(*args, **kwargs))

                def readline(self, *args, **kwargs):
                    return self._record(self._wrapped.readline(*args, **kwargs))

                def readinto(self, buffer):
                    start = self._wrapped.tell()
                    amount = self._wrapped.readinto(buffer)
                    if amount:
                        self._record_range(start, amount)
                    return amount

                def readinto1(self, buffer):
                    method = getattr(self._wrapped, 'readinto1', self._wrapped.readinto)
                    start = self._wrapped.tell()
                    amount = method(buffer)
                    if amount:
                        self._record_range(start, amount)
                    return amount

                def __getattr__(self, name):
                    return getattr(self._wrapped, name)

            result = loader(ProgressReader(source))
            # Successful deserialization can skip archive metadata or unused
            # storage ranges, so close the bar at completion after reporting
            # all byte ranges read along the way.
            if bar.n < total:
                bar.update(total - bar.n)
            return result


def load_pickle_with_progress(path, description='读取 MADGEN 数据缓存'):
    return _load_with_progress(path, pickle.load, description)


def load_graph_cache_with_progress(path, description='读取 MADGEN 图缓存'):
    return _load_with_progress(path, torch.load, description)

class MsGymDataset(InMemoryDataset):
    types = {atom: index for index, atom in enumerate(atom_decoder)}

    bonds = {
        Chem.BondType.SINGLE: 0,
        Chem.BondType.DOUBLE: 1,
        Chem.BondType.TRIPLE: 2,
        Chem.BondType.AROMATIC: 3
    }

    def __init__(self, stage, root, transform=None, pre_transform=None, pre_filter=None, preprocess=False):
        self.stage = stage
        self.atom_decoder = atom_decoder
        self.remove_h = True
        if self.stage == 'train':
            self.file_idx = 0
        elif self.stage == 'val':
            self.file_idx = 1
        else:
            self.file_idx = 2
        self.preprocess = preprocess
        super().__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = load_graph_cache_with_progress(
            self.processed_paths[0], f'载入 {self.stage} 图缓存'
        )

    @property
    def raw_file_names(self):
        return ['msgym_full_train.smiles', 'msgym_full_train.smiles', 'msgym_full_val.smiles', 'msgym_full_val.smiles', 'msgym_full_test.smiles', 'msgym_full_test.smiles']

    @property
    def split_file_name(self):
        return ['msgym_full_train.smiles', 'msgym_full_train.smiles', 'msgym_full_val.smiles', 'msgym_full_val.smiles', 'msgym_full_test.smiles', 'msgym_full_test.smiles']

    @property
    def split_paths(self):
        files = to_list(self.split_file_name)
        return [osp.join(self.raw_dir, f) for f in files]

    @property
    def processed_file_names(self):
        # Each split is prepared independently. Requiring all three files here
        # makes DDP workers reprocess train/val whenever test is intentionally
        # skipped during generator training.
        return [[
            'msgym_tr_final.pt',
            'msgym_val_final.pt',
            'msgym_test_final.pt',
        ][self.file_idx]]

    def download(self):
        pass

    def __getitem__(self, idx):
        if self.stage == 'test':
            return super().__getitem__(idx)
        data = self.get(idx)
        num_nodes = data.x.shape[0]

        perm = torch.randperm(num_nodes)

        # Create a mapping from old node indices to new node indices
        mapping = torch.empty_like(perm)
        mapping[perm] = torch.arange(num_nodes)
        assert (data.x == data.p_x).all(), f'before:{idx}: {data.x}, {data.p_x}'
        # Permute node features
        data.x = data.x[perm]
        data.p_x = data.p_x[perm]
        # Update edge indices using the mapping
        data.edge_index = mapping[data.edge_index]
        data.p_edge_index= mapping[data.p_edge_index]
        assert (data.x == data.p_x).all(), f'after: {idx}: {data.x}, {data.p_x}'
        return data

    def process(self):
        preprocess = self.preprocess
        RDLogger.DisableLog('rdApp.*')
        ms_pickle = os.environ.get('MADGEN_MSGYM_PICKLE', './data/msgym/raw/msgym.pkl')
        ms_dict = load_pickle_with_progress(ms_pickle, '载入 MADGEN 样本缓存')
        if self.stage == 'test':
            ranks_pickle = os.environ.get(
                'MADGEN_RETRIEVAL_PICKLE', './data/msgym/raw/ranks_msgym_pred.pkl'
            )
            sca_dict = load_pickle_with_progress(ranks_pickle, '载入 scaffold 检索缓存')
            # sca_dict = {ele[1]: Chem.MolToSmiles(Chem.MolFromSmarts(ele[4][0])) for ele in sca_list}
        else:
            sca_dict = None
        data = pd.DataFrame(ms_dict)

        smiles_list = list(data[data['source'] == self.stage]['smiles'])
        key_list = list(data[data['source'] == self.stage]['identifier'])
        ms_list = list(data[data['source'] == self.stage]['ms'])

        assert len(smiles_list) == len(ms_list)
        data_list = []
        smiles_kept = []

        for i, smiles in enumerate(tqdm(smiles_list)):
            data = create_scaffold_graph(smiles, atom_decoder, i, ms_list[i], sca_dict, key_list, source=self.stage)
            if data is None:
                continue

            if not preprocess:
                if self.pre_filter is not None and not self.pre_filter(data):
                    continue
                if self.pre_transform is not None:
                    data = self.pre_transform(data)
                data_list.append(data)
                continue

            else:
                dense_data, node_mask = utils.to_dense(data.x, data.edge_index, data.edge_attr, data.batch)
                dense_data = dense_data.mask(node_mask, collapse=True)
                X, E = dense_data.X, dense_data.E

                assert X.size(0) == 1
                atom_types = X[0]
                edge_types = E[0]
                mol = build_molecule_with_partial_charges(atom_types, edge_types, self.atom_decoder)
                smiles = mol2smiles(mol)
                if smiles is not None:
                    try:
                        mol_frags = Chem.rdmolops.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
                        largest_mol = max(mol_frags, default=mol, key=lambda m: m.GetNumAtoms())
                        smiles = mol2smiles(largest_mol)
                        smiles_kept.append(smiles)
                    except Chem.rdchem.AtomValenceException:
                        print("Valence error in GetmolFrags")
                    except Chem.rdchem.KekulizeException:
                        print("Can't kekulize molecule")

        if preprocess:
            smiles_save_path = osp.join(pathlib.Path(self.raw_paths[0]).parent, 'new_' + self.stage + '.smiles')
            with open(smiles_save_path, 'w') as f:
                f.writelines('%s\n' % s for s in smiles_kept)
            print(f"Number of molecules kept: {len(smiles_kept)} / {len(smiles_list)}")

        torch.save(self.collate(data_list), self.processed_paths[0])

class MsGymDataModule(MolecularDataModule):
    DATASET_CLASS = MsGymDataset

    def __init__(self, data_root, batch_size, num_workers, shuffle, extra_nodes=False, evaluation=False, swap=False):
        super().__init__(batch_size, num_workers, shuffle)
        self.extra_nodes = extra_nodes
        self.evaluation = evaluation
        self.swap = swap
        self.data_root = data_root
        self.train_smiles = []
        self.prepare_data()
        self.preprocess = False

    def validation_step(self, loss):
         self.validation_step_outputs.append(loss)
         return loss

    def prepare_data(self):
        base_path = pathlib.Path(os.path.realpath(__file__)).parents[2]
        root_path = os.path.join(base_path, self.data_root)

        stages = ['train', 'val']
        # The NIST20 adapter runs held-out inference separately from the
        # upstream Lightning DataModule. Its test inputs deliberately have no
        # target SMILES, so do not ask this label-based dataset to build a test
        # graph during training.
        if os.environ.get('MADGEN_SKIP_TEST_DATASET') != '1':
            stages.append('test')
        datasets = {
            split: MsGymDataset(stage=split, root=root_path, preprocess=False)
            for split in stages
        }
        self.dataloaders = {}
        for split, dataset in datasets.items():
            self.dataloaders[split] = DataLoader(
                dataset=dataset,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                shuffle=(self.shuffle and split == 'train'),
                pin_memory=torch.cuda.is_available(),
                persistent_workers=self.num_workers > 0,
            )
        if 'test' in datasets:
            print(len(datasets['test']))
        self.train_smiles = datasets['train'].r_smiles

class MsGyminfos(AbstractDatasetInfos):
    max_n_dummy_nodes = 10

    def __init__(self, datamodule, recompute_statistics=False, meta=None):
        self.name = 'MsGym'
        self.input_dims = None
        self.output_dims = None
        self.remove_h = True

        self.atom_decoder = atom_decoder
        self.atom_encoder = {atom: i for i, atom in enumerate(self.atom_decoder)}
        self.atom_weights = {i: Atom(atom).GetMass() for i, atom in enumerate(self.atom_decoder)}
        # Typical valencies in the same order as atom_decoder.
        self.valencies = [
            3, 3, 3, 1, 3, 2, 1, 4, 1, 2, 1, 2, 4, 1, 3, 2, 2, 3, 4, 4, 5,
        ]
        self.num_atom_types = len(self.atom_decoder)
        self.max_weight = 663.0910000000002
        self.max_n_dummy_nodes = 10

        meta_files = dict(n_nodes=f'{self.name}_n_counts.txt',
                          node_types=f'{self.name}_atom_types.txt',
                          edge_types=f'{self.name}_edge_types.txt',
                          valency_distribution=f'{self.name}_valencies.txt')

        self.n_nodes = torch.tensor([0.0000e+00, 0.0000e+00, 0.0000e+00, 0.0000e+00, 1.8820e-04, 8.4241e-04,
        1.8372e-03, 4.2658e-03, 7.4115e-03, 1.5477e-02, 2.1616e-02, 2.5550e-02,
        2.8759e-02, 2.8642e-02, 3.8500e-02, 3.6009e-02, 3.8411e-02, 3.9611e-02,
        4.1296e-02, 3.9853e-02, 5.6460e-02, 5.0482e-02, 5.3735e-02, 4.9174e-02,
        4.5150e-02, 4.2703e-02, 4.5625e-02, 3.5704e-02, 2.8785e-02, 2.8158e-02,
        2.7997e-02, 2.3014e-02, 2.1786e-02, 1.5621e-02, 1.4375e-02, 9.5444e-03,
        8.2180e-03, 5.7087e-03, 4.3107e-03, 6.6676e-03, 5.0634e-03, 6.2912e-03,
        9.4010e-03, 6.1030e-03, 4.5526e-03, 2.2942e-03, 1.7834e-03, 1.3353e-03,
        1.8282e-03, 9.5892e-04, 1.6400e-03, 9.7684e-04, 1.7028e-03, 2.0343e-03,
        1.6131e-03, 1.1650e-03, 5.5564e-04, 9.7684e-04, 1.0665e-03, 7.8864e-04,
        4.3017e-04, 4.9290e-04, 5.6460e-04, 4.3017e-04, 1.3084e-03, 7.5280e-04,
        7.0799e-04, 8.6034e-04, 4.0328e-04, 1.7924e-05, 5.3771e-05, 3.5847e-04])
        self.max_n_nodes = len(self.n_nodes) - 1 if self.n_nodes is not None else None
        self.node_types = torch.tensor([8.4720e-02, 1.5525e-03, 8.8791e-06, 6.6860e-04, 6.6594e-06, 3.9956e-06,
        8.1284e-03, 7.2950e-01, 6.3996e-03, 8.7686e-03, 5.4118e-04, 1.5967e-01,
        3.2409e-05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.edge_types = torch.tensor([9.1330e-01, 6.5862e-02, 2.0747e-02, 9.1781e-05, 0.0000e+00])
        self.valency_distribution = None
        self.valency_distribution = torch.zeros(3 * self.max_n_nodes - 2)
        self.valency_distribution[:7] = torch.tensor([0.0000, 0.1556, 0.2751, 0.3304, 0.2343, 0.0014, 0.0032])

        # if meta is None:
        #     meta = dict(n_nodes=None, node_types=None, edge_types=None, valency_distribution=None)
        # assert set(meta.keys()) == set(meta_files.keys())
        # for k, v in meta_files.items():
        #     if (k not in meta or meta[k] is None) and os.path.exists(v):
        #         meta[k] = np.loadtxt(v)
        #         setattr(self, k, meta[k])
        if meta is not None:
            required_statistics = {
                "n_nodes", "node_types", "edge_types", "valency_distribution"
            }
            missing_statistics = required_statistics.difference(meta)
            if missing_statistics:
                raise ValueError(
                    "MADGEN 数据集统计缓存缺少："
                    + ", ".join(sorted(missing_statistics))
                )
            for name in required_statistics:
                setattr(self, name, torch.as_tensor(meta[name], dtype=torch.float32))
            if self.node_types.numel() != self.num_atom_types:
                raise ValueError(
                    "MADGEN 数据集 node_types 长度与 atom_decoder 不一致。"
                )
            self.max_n_nodes = len(self.n_nodes) - 1
        if recompute_statistics or self.n_nodes is None:
            self.n_nodes = datamodule.node_counts()
            np.savetxt(meta_files["n_nodes"], self.n_nodes.numpy())
            self.max_n_nodes = len(self.n_nodes) - 1
        if recompute_statistics or self.node_types is None:
            self.node_types = datamodule.node_types()
            np.savetxt(meta_files["node_types"], self.node_types.numpy())

        if recompute_statistics or self.edge_types is None:
            self.edge_types = datamodule.edge_counts()
            np.savetxt(meta_files["edge_types"], self.edge_types.numpy())
        if recompute_statistics or self.valency_distribution is None:
            valencies = datamodule.valency_count(self.max_n_nodes)
            np.savetxt(meta_files["valency_distribution"], valencies.numpy())
            self.valency_distribution = valencies
        self.complete_infos(n_nodes=self.n_nodes, node_types=self.node_types)

def align_molecular_node_features(pyg1, pyg2, atom_decoder):
    """
    Make pyg2 have the same node features as pyg1 and adjust its edge_index accordingly
    Handles repeated atoms correctly
    Args:
        pyg1: First molecular PyG graph (reference)
        pyg2: Second molecular PyG graph (to be aligned)
        atom_decoder: List mapping indices to atom symbols, e.g. ['C', 'N', 'O', ...]
    Returns:
        Modified pyg2 with pyg1's node features and reorder_idx for edge updates
    """
    # Get atom types for both graphs
    atoms1 = [atom_decoder[idx] for idx in pyg1.x.argmax(dim=1)]
    atoms2 = [atom_decoder[idx] for idx in pyg2.x.argmax(dim=1)]

    # Verify same atom set
    assert sorted(atoms1) == sorted(atoms2), "Molecules must have same atom set"

    # Handle repeated atoms by tracking counts
    atom_counts = {}
    reorder_idx = []

    # Create mapping considering repeated atoms
    for i, atom2 in enumerate(atoms2):
        # Count occurrences in atoms1 up to this point
        target_idx = [j for j, atom1 in enumerate(atoms1) if atom1 == atom2][atom_counts.get(atom2, 0)]

        reorder_idx.append(target_idx)
        # Update count for this atom
        atom_counts[atom2] = atom_counts.get(atom2, 0) + 1
    # {i:pi(i)}

    # Simply copy pyg1's node features
    pyg2.x = pyg1.x.clone()

    # Update edge_index to match the new node ordering
    edge_index = pyg2.edge_index.clone()
    for i in range(edge_index.size(1)):
        edge_index[0, i] = reorder_idx[edge_index[0, i]]
        edge_index[1, i] = reorder_idx[edge_index[1, i]]
    pyg2.edge_index = edge_index

    return pyg2, reorder_idx

def create_scaffold_graph(smiles, atom_decoder, i, ms, sca_dict=None, key_list=[], use_scaffold=True, source='train'):
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.RemoveAllHs(mol)
    atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]
    pyg_graph = molecule_to_pyg_graph(mol, atom_decoder, smiles, ms)
    if sca_dict != None or source == 'test':
        if sca_dict != None:
            try:
                p_mol = Chem.MolFromSmiles(sca_dict[key_list[i]])
            except:
                return None
        else:
            p_mol = mol
        # pyg_graph = molecule_to_pyg_graph(p_mol, atom_decoder, smiles, ms, key_list[i])
        scaffold = GetScaffoldForMol(p_mol)
        scaffold = add_missing_atoms(scaffold, atoms)
        scaffold_g = molecule_to_pyg_graph(scaffold, atom_decoder, smiles, ms)
        if scaffold_g == None:
            return None
        scaffold_g = sort_nodes_by_feature(scaffold_g)
        pyg_graph = sort_nodes_by_feature(pyg_graph)
        assert (scaffold_g.x == pyg_graph.x).all()
        scaffold_edge_index = scaffold_g.edge_index
        scaffold_edge_attr = scaffold_g.edge_attr
        scaffold_x = scaffold_g.x
    else:
        scaffold = GetScaffoldForMol(mol)
        if scaffold == None:
            return None
        scaffold_nodes = align_scaffold_to_molecule(mol, scaffold)
        # Create a mask for edges that only connect nodes within the scaffold
        edge_start, edge_end = pyg_graph.edge_index
        edge_mask = torch.tensor([start.item() in scaffold_nodes and end.item() in scaffold_nodes for start, end in zip(edge_start, edge_end)])

        # Apply mask to edge_index to keep only edges in the scaffold
        scaffold_edge_index = pyg_graph.edge_index[:, edge_mask]
        scaffold_edge_attr = pyg_graph.edge_attr[edge_mask]
        scaffold_x = pyg_graph.x
        # if use_scaffold:
        #     scaffold_edge_index = pyg_graph.edge_index[:, edge_mask]
        #     scaffold_edge_attr = pyg_graph.edge_attr[edge_mask]
        # else:
        #     scaffold_edge_index = torch.zeros_like(pyg_graph.edge_index[:, edge_mask])
        #     scaffold_edge_attr = torch.zeros_like(pyg_graph.edge_attr[edge_mask])

    new2old_idx = torch.randperm(pyg_graph.x.shape[0]).long()
    old2new_idx = torch.empty_like(new2old_idx)
    old2new_idx[new2old_idx] = torch.arange(pyg_graph.x.shape[0])

    pyg_graph.x = pyg_graph.x[new2old_idx]
    pyg_graph.edge_index = torch.stack([old2new_idx[pyg_graph.edge_index[0]], old2new_idx[pyg_graph.edge_index[1]]], dim=0)
    pyg_graph.edge_index, pyg_graph.edge_attr = sort_edges(pyg_graph.edge_index, pyg_graph.edge_attr, pyg_graph.x.shape[0])
    if scaffold_edge_index.shape[1] == 0:
        return None
    scaffold_x = scaffold_x[new2old_idx]
    scaffold_edge_index = torch.stack([old2new_idx[scaffold_edge_index[0]], old2new_idx[scaffold_edge_index[1]]], dim=0)
    scaffold_edge_index, scaffold_edge_attr = sort_edges(scaffold_edge_index, scaffold_edge_attr, scaffold_x.shape[0])

    assert (pyg_graph.x == scaffold_x).all()
    y = torch.zeros(size=(1, 0), dtype=torch.float)
    data = Data(
        x=pyg_graph.x, edge_index=pyg_graph.edge_index, edge_attr=pyg_graph.edge_attr, y=pyg_graph.y, s=pyg_graph.s, idx=i,
        p_x=scaffold_x, p_edge_index=scaffold_edge_index, p_edge_attr=scaffold_edge_attr,
        r_smiles=Chem.MolToSmiles(mol), p_smiles=Chem.MolToSmiles(scaffold), s_mask=pyg_graph.s_mask,
    )
    return data

def sort_edges(edge_index, edge_attr, max_num_nodes):
        if len(edge_attr) != 0:
            perm = (edge_index[0] * max_num_nodes + edge_index[1]).argsort()
            edge_index = edge_index[:, perm]
            edge_attr = edge_attr[perm]

        return edge_index, edge_attr

def sort_nodes_by_feature(graph):
    """Sorts PyG graph nodes by their one-hot encoding index."""
    class_indices = torch.argmax(graph.x, dim=1)  # Convert one-hot to class index
    perm = torch.argsort(class_indices)  # Get sorted order

    # Reorder node features
    graph.x = graph.x[perm]

    # Reorder edge indices
    edge_map = {old_idx: new_idx for new_idx, old_idx in enumerate(perm.tolist())}
    graph.edge_index = torch.tensor([
        [edge_map[i] for i in graph.edge_index[0].tolist()],
        [edge_map[i] for i in graph.edge_index[1].tolist()]
    ])

    return graph

bonds = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2, BT.AROMATIC: 3}

def molecule_to_pyg_graph(mol, atom_decoder, smiles, ms=[], energy=0, formula='', key=None, molatom=None):
    atom_encoder = {atom: i for i, atom in enumerate(atom_decoder)}
    Chem.Kekulize(mol, clearAromaticFlags=True)
    N = mol.GetNumAtoms()    # try:
    arr = ms[:50]
    rows_to_add = 50 - arr.shape[0]
    padding = ((0, rows_to_add), (0, 0))
    ms = np.pad(arr, pad_width=padding, mode='constant', constant_values=-1000)
    # except:
    #     return None
    ms_mask = ms!= -1000

    type_idx = []
    if molatom != None:
        atoms = molatom.GetAtoms()
    else:
        atoms = mol.GetAtoms()

    explicit_valence = torch.zeros(N, dtype=torch.long)
    for aid, atom in enumerate(atoms):
        if atom.GetSymbol() == '*' or atom.GetSymbol() == 'H':
            continue
        type_idx.append(atom_encoder[atom.GetSymbol()])
        explicit_valence[aid] = atom.GetExplicitValence()

    row, col, edge_type = [], [], []
    if molatom != None:
        molatom_symbols = [atom.GetSymbol() for atom in molatom.GetAtoms()]
        mol_symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
        # Step 2: Create a mapping from mol's atom indices to molatom's atom indices based on the atom symbols
        atom_map = {}
        for i, symbol in enumerate(mol_symbols):
            # Find the index of the same atom in molatom
            try:
                if symbol not in molatom_symbols or symbol == '*':
                    continue
                j = molatom_symbols.index(symbol)
                molatom_symbols[j] = '_'
                atom_map[i] = j
            except ValueError:
                print(Chem.MolToSmiles(mol), Chem.MolToSmiles(molatom))
                raise Exception(f"Atom {symbol} in mol not found in molatom")
    else:
        atom_map = {atom.GetIdx(): atom.GetIdx() for i, atom in enumerate(mol.GetAtoms())}

    # Loop through each bond in mol
    for bond in mol.GetBonds():
        # Reorder the bond indices according to the atom_map from molatom
        start = atom_map[bond.GetBeginAtomIdx()]
        end = atom_map[bond.GetEndAtomIdx()]

        # Add both directions of the bond (undirected graph)
        row += [start, end]
        col += [end, start]

        # Bond types: encoded as edge attributes
        edge_type += 2 * [bonds[bond.GetBondType()] + 1]


    edge_index = torch.tensor([row, col], dtype=torch.long)
    edge_type = torch.tensor(edge_type, dtype=torch.long)
    edge_attr = F.one_hot(edge_type, num_classes=len(bonds) + 1).to(torch.float)

    perm = (edge_index[0] * N + edge_index[1]).argsort()
    edge_index = edge_index[:, perm]
    edge_attr = edge_attr[perm]

    x = F.one_hot(torch.tensor(type_idx), num_classes=len(atom_encoder)).float()
    y = torch.zeros(size=(1, 0), dtype=torch.float)

    s = torch.tensor(ms, dtype=torch.float)
    s = s.reshape(-1, 100)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, s=s, explicit_valence=explicit_valence, s_mask = ms_mask)

def align_scaffold_to_molecule(mol, scaffold):
    mcs = rdFMCS.FindMCS([mol, scaffold])
    smarts = mcs.smartsString
    subgraph = mol.GetSubstructMatch(Chem.MolFromSmarts(smarts))
    return set(subgraph)

def add_missing_atoms(scaffold, atoms_list):
    mol_atoms = [atom.GetSymbol() for atom in scaffold.GetAtoms()]
    scaffold_counter = Counter(mol_atoms)
    mol_counter = Counter(atoms_list)
    extra_atoms = []
    for atom, count in mol_counter.items():
        if count > scaffold_counter[atom]:
            extra_atoms.extend([atom] * (count - scaffold_counter[atom]))
    editable_scaffold = Chem.EditableMol(scaffold)
    for atom_symbol in extra_atoms:
        new_atom = Chem.Atom(atom_symbol)
        editable_scaffold.AddAtom(new_atom)
    new_scaffold = editable_scaffold.GetMol()
    return new_scaffold

def get_fully_connect(edge_index, edge_attr):
    num_nodes = edge_index.max().item() + 1

    adj = to_dense_adj(edge_index, max_num_nodes=num_nodes).squeeze(0)

    fully_connected_adj = torch.ones((num_nodes, num_nodes)) - torch.eye(num_nodes)

    fully_connected_edge_index = dense_to_sparse(fully_connected_adj)[0]

    existing_edges_set = set(map(tuple, edge_index.t().tolist()))
    edge_attr_dict = {tuple(edge): attr for edge, attr in zip(edge_index.t().tolist(), edge_attr)}

    new_edge_attr = []
    attr_dim = edge_attr.size(1)
    for edge in fully_connected_edge_index.t().tolist():
        edge_tuple = tuple(edge)
        new_edge_attr.append(torch.ones(attr_dim))

    new_edge_attr = torch.stack(new_edge_attr)

    new_edge_attr = new_edge_attr.float()

    return fully_connected_edge_index, new_edge_attr

def remove_wildcard_hydrogens(mol):
    editable_mol = Chem.EditableMol(mol)
    atoms_to_remove = []

    for atom in mol.GetAtoms():
        if atom.GetSymbol() == '*' or (atom.GetSymbol() == 'H'):
            atoms_to_remove.append(atom.GetIdx())

    for atom_idx in sorted(atoms_to_remove, reverse=True):
        editable_mol.RemoveAtom(atom_idx)

    return editable_mol.GetMol()

def expand_formula(formula):
    element_pattern = r"([A-Z][a-z]*)(\d*)"

    expanded_elements = []
    elements_pos = []
    matches = re.findall(element_pattern, formula)

    for (element, count) in matches:
        if element == 'H':
            continue
        count = int(count) if count else 1
        for i in range(count):
            elements_pos.append(i)
            expanded_elements.append(element)

    return expanded_elements, elements_pos
