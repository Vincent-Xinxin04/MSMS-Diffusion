"""Small CPU regression checks for information boundaries and ranked evaluation."""
import copy
import unittest
import numpy as np
import torch
from src.utils import load_config
from src.datasets.fegdif_dataset import collate_fegdif_batch
from src.analysis.rdkit_functions import smiles_to_mol, mol_to_graph
from src.models.diffusion_model import FEGDiffModel
from src.train import compute_losses, apply_permutation, random_atom_permutation, pair_mask
from src.metrics.molecular_metrics import ranked_metrics

class StructuredDiffusionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg=load_config(overrides=[
            'model.hidden_dim=32','model.num_layers=1','model.num_heads=4',
            'model.global_spectrum_layers=1','model.global_spectrum_num_heads=4',
            'model.timesteps=3','model.spectrum_peak_cross_attention=false',
        ])
        x,a=mol_to_graph(smiles_to_mol('CCO'),list(self.cfg.dataset.atom_types),5)
        self.sample={'X':x.numpy(),'A':a.numpy(),'S':np.array([[31.,1.],[45.,.3]],dtype=np.float32),'candidate_mappings':[[[[0],[1]],[[2]]],[]],'formula':'C2H6O'}
        self.model=FEGDiffModel(self.cfg,torch.ones(5)/5,torch.device('cpu'))
    def forward(self,b,supervise=True):
        t=torch.full((b['X'].shape[0],),.5)
        return self.model(b['X'],b['A'],b['S'],b['peak_mask'],b['node_mask'],t,conditions=b['conditions'],supervision=b if supervise else None)
    def test_no_annotations_still_train_and_not_negative(self):
        s=copy.deepcopy(self.sample); s['candidate_mappings']=[[],[]]
        self.cfg.model.fragment_peak_presence_loss_weight=0.2
        self.model.ablation='cascade_supervised'
        b=collate_fegdif_batch([s]); o=self.forward(b)
        loss,values=compute_losses(o,b,self.cfg,training=True); loss.backward()
        self.assertTrue(torch.isfinite(loss)); self.assertEqual(values['L_relation'],0)
        self.assertGreater(float(values['L_fragment_peak_presence']),0)
        self.assertEqual(float(values['true_bonds_per_molecule']), 2.0)
        self.assertTrue(torch.isfinite(values['L_diff_bond']))
        self.assertTrue(torch.isfinite(values['L_diff_none']))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in self.model.global_spectrum_encoder.parameters()))
    def test_unused_fragment_branches_do_not_change_training_outputs(self):
        b=collate_fegdif_batch([self.sample])
        self.model.eval()
        self.model.ablation='global_only'
        with torch.no_grad():
            baseline=self.forward(b,False)
        self.assertEqual(baseline['fragment_graph']['relations'].shape[1],b['S'].shape[1])
        self.assertTrue(torch.isfinite(baseline['guided_probs']).all())
        self.model.ablation='cascade_unsupervised'
        encoded=self.model.encode_condition(b['X'],b['S'],b['peak_mask'],b['node_mask'],b['conditions'])
        with torch.no_grad():
            parent,_,_=self.model.backbone(b['X'],b['A'],b['node_mask'],torch.tensor([.5]),global_cond=encoded['g_S'])
            full=self.model.fragment_relation_encoder.map_to_parent(encoded['fragment_local'],parent,b['X'],b['node_mask'])
            skipped=self.model.fragment_relation_encoder.map_to_parent(encoded['fragment_local'],parent,b['X'],b['node_mask'],project_edges=False)
        for key in ('mapping_indices','mapping_weights','membership','boundary'):
            self.assertTrue(torch.equal(full[key],skipped[key]),key)

    def test_annotation_pair_coverage_excludes_cross_fragment_pairs(self):
        from src.models.fragment_relation_encoder import (
            _mapping_pair_coverage,
            _stack_pair_coverage,
        )
        coverage = _mapping_pair_coverage([[0, 2], [1, 3, 4]], 5, torch.device('cpu'))
        expected = torch.zeros(5, 5, dtype=torch.bool)
        expected[0, 2] = expected[2, 0] = True
        for left, right in ((1, 3), (1, 4), (3, 4)):
            expected[left, right] = expected[right, left] = True
        self.assertTrue(torch.equal(coverage, expected))
        smaller = torch.zeros(2, 2, dtype=torch.bool)
        smaller[0, 1] = smaller[1, 0] = True
        stacked = _stack_pair_coverage([smaller, expected])
        self.assertEqual(tuple(stacked.shape), (2, 5, 5))
        self.assertTrue(torch.equal(stacked[0, :2, :2], smaller))
        self.assertTrue(torch.equal(stacked[1], expected))
        self.assertFalse(stacked[0, 2:, :].any())
        self.assertFalse(stacked[0, :, 2:].any())

    def test_annotation_scope_supervises_mapped_fragment_pairs(self):
        sample = copy.deepcopy(self.sample)
        sample['candidate_mappings'] = [[[[0, 1, 2]], [[0]]], []]
        self.cfg.model.projected_edge_presence_loss_weight = 0.5
        self.cfg.model.projected_edge_type_loss_weight = 0.5
        self.cfg.model.projected_edge_ranking_loss_weight = 0.5
        self.cfg.model.projected_edge_presence_loss_scope = 'annotation_pairs'
        self.model = FEGDiffModel(self.cfg, torch.ones(5) / 5, torch.device('cpu'))
        self.model.ablation = 'cascade_supervised'
        batch = collate_fegdif_batch([sample])
        output = self.forward(batch)
        self.assertGreater(float(output['projection_annotation_coverage']), 0.0)
        loss, values = compute_losses(output, batch, self.cfg, training=True)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(values['L_projection_presence']))
        self.assertTrue(torch.isfinite(values['L_projection_type']))
        self.assertTrue(torch.isfinite(values['L_projection_ranking']))

    def test_annotation_scope_supports_mixed_graph_sizes(self):
        first = copy.deepcopy(self.sample)
        first['candidate_mappings'] = [[[[0, 1, 2]]], []]
        x, a = mol_to_graph(smiles_to_mol('CCCC'), list(self.cfg.dataset.atom_types), 5)
        second = {
            'X': x.numpy(), 'A': a.numpy(),
            'S': np.array([[29., 1.], [43., .5]], dtype=np.float32),
            'candidate_mappings': [[[[0, 1, 2, 3]]], []],
            'formula': 'C4H10',
        }
        self.cfg.model.projected_edge_presence_loss_weight = 0.5
        self.cfg.model.projected_edge_type_loss_weight = 0.5
        self.cfg.model.projected_edge_ranking_loss_weight = 0.5
        self.cfg.model.projected_edge_presence_loss_scope = 'annotation_pairs'
        self.model = FEGDiffModel(self.cfg, torch.ones(5) / 5, torch.device('cpu'))
        self.model.ablation = 'cascade_supervised'
        batch = collate_fegdif_batch([first, second])
        output = self.forward(batch)
        self.assertEqual(
            tuple(output['projection_annotation_coverage'].shape), ()
        )
        loss, _ = compute_losses(output, batch, self.cfg, training=True)
        self.assertTrue(torch.isfinite(loss))

    def test_local_bond_loss_cannot_escape_by_predicting_no_bond(self):
        from src.models.fragment_relation_encoder import _candidate_local_bond_loss
        logits=torch.zeros(1,1,1,3,3,5,requires_grad=True)
        with torch.no_grad():
            logits[...,0]=20.0
            logits[...,1:]=-20.0
        parent=torch.zeros(2,2,5)
        parent[...,0]=1
        parent[0,1]=parent[1,0]=torch.tensor([0.,1.,0.,0.,0.])
        scores=np.array([[[[[10.,0.],[0.,10.],[0.,0.]]]]],dtype=np.float32)
        activity=np.ones((1,1,1,3),dtype=np.float32)
        prediction={
            'local_bond_logits':logits,
            'mapping_logits':torch.zeros(1,1,1,3,2),
        }
        loss,_,_,_=_candidate_local_bond_loss(prediction,parent,torch.tensor([0,1]),0,0,
                                          0.5,scores,activity,[0,1])
        loss=loss.mean()
        self.assertGreater(float(loss),20.0)
        loss.backward()
        self.assertLess(float(logits.grad[0,0,0,0,1,1]),-0.5)

    def test_single_atom_fragment_node_targets_and_slot_permutation(self):
        from src.models.fragment_relation_encoder import _candidate_local_bond_loss
        atom_logits = torch.tensor([[[[[4., 0.], [4., 0.], [4., 0.]]]]], requires_grad=True)
        active_logits = torch.tensor([[[[2., -2., 2.]]]], requires_grad=True)
        scores = np.array([[[[[0.], [10.], [0.]]]]], dtype=np.float32)
        pred = {
            'local_bond_logits': torch.zeros(1, 1, 1, 3, 3, 5, requires_grad=True),
            'mapping_logits': torch.tensor(scores),
            'local_atom_logits': atom_logits,
            'local_active': active_logits.sigmoid(),
        }
        parent = torch.tensor([[[1., 0., 0., 0., 0.]]])
        args = (parent, torch.tensor([0]), 0, 0, .5)
        def losses(prediction, matching):
            return _candidate_local_bond_loss(
                prediction, *args, matching,
                prediction['local_active'].detach().numpy(), [0],
                parent_atom_types=torch.tensor([[0., 1.]]),
            )
        bond, mapping, atom, activity = losses(pred, scores)
        self.assertEqual(float(bond), 0.)
        self.assertTrue(torch.isfinite(mapping).all())
        permutation = torch.tensor([2, 0, 1])
        permuted = {
            'local_bond_logits': pred['local_bond_logits'].index_select(3, permutation).index_select(4, permutation),
            'mapping_logits': pred['mapping_logits'].index_select(3, permutation),
            'local_atom_logits': atom_logits.index_select(3, permutation),
            'local_active': pred['local_active'].index_select(3, permutation),
        }
        reordered = losses(permuted, scores[:, :, :, permutation.numpy()])
        for original, other in zip((bond, mapping, atom, activity), reordered):
            self.assertTrue(torch.allclose(original, other))
        (atom + activity).sum().backward()
        self.assertLess(float(atom_logits.grad[0, 0, 0, 1, 1]), 0.)
        self.assertEqual(float(atom_logits.grad[0, 0, 0, 0].abs().sum()), 0.)
        self.assertLess(float(active_logits.grad[0, 0, 0, 1]), 0.)
        self.assertGreater(float(active_logits.grad[0, 0, 0, 0]), 0.)
        self.assertGreater(float(active_logits.grad[0, 0, 0, 2]), 0.)

    def test_local_node_supervision_stays_inside_training_boundary(self):
        self.cfg.model.ablation = 'cascade_supervised'
        self.cfg.model.fragment_local_atom_loss_weight = .25
        self.cfg.model.fragment_local_activity_loss_weight = .25
        self.model = FEGDiffModel(self.cfg, torch.ones(5) / 5, torch.device('cpu')).eval()
        batch = collate_fegdif_batch([self.sample])
        annotated = self.forward(batch)
        unlabeled = copy.deepcopy(batch)
        unlabeled['candidate_mappings'] = [[[], []]]
        absent = self.forward(unlabeled)
        for key in ('guided_probs', 'base_probs'):
            self.assertTrue(torch.equal(annotated[key], absent[key]))
        self.assertEqual(float(absent['fragment_local_atom_loss']), 0.)
        self.assertEqual(float(absent['fragment_local_activity_loss']), 0.)
        self.assertGreater(float(annotated['fragment_local_atom_loss']), 0.)
        self.assertGreater(float(annotated['fragment_local_activity_loss']), 0.)
        annotated['fragment_relation_loss'].backward()
        for name in ('local_atom_head', 'local_active_head'):
            head = getattr(self.model.fragment_relation_encoder, name)
            self.assertGreater(float(head.weight.grad.abs().sum()), 0.)
            self.assertTrue(torch.isfinite(head.weight.grad).all())

    def test_projected_edge_mass_matches_both_endpoint_assignments(self):
        from src.models.fragment_relation_encoder import FragmentRelationEncoder
        from src.datasets.condition_vocab import FORMULA_ATOM_TYPES
        atom_dim = len(FORMULA_ATOM_TYPES)
        module = FragmentRelationEncoder(2, atom_dim, 5, slots=1,
                                         local_nodes=2, mapping_topk=2)
        module.local_query = torch.nn.Identity()
        module.parent_key = torch.nn.Identity()
        module.mapping_norm = 1.
        parent = torch.tensor([[[.8, .1], [.2, .6], [.01, .3]]]).log()
        atoms = torch.zeros(1, 3, atom_dim)
        atoms[..., 0] = 1.
        local_atoms = torch.zeros(1, 1, 1, 2, atom_dim)
        local_atoms[..., 0] = 1.
        fragment = {
            'local_nodes': torch.eye(2).reshape(1, 1, 1, 2, 2),
            'local_atom_probs': local_atoms,
            'local_active': torch.ones(1, 1, 1, 2),
            'local_boundary': torch.zeros(1, 1, 1, 2),
            'choice': torch.zeros(1, 1, 1),
            'confidence': torch.ones(1, 1, 1),
            'evidence': torch.zeros(1, 1, 2),
            'local_edge_index': torch.tensor([[[[[0, 1]]]]]),
            'local_edge_prob': torch.tensor([[[[[0., 1., 0., 0., 0.]]]]]),
        }
        mask = torch.ones(1, 3, dtype=torch.bool)
        output = module.map_to_parent(fragment, parent, atoms, mask)
        # Endpoint 0 maps to (0,1) with (0.8,0.2); endpoint 1 maps
        # to (1,2) with (2/3,1/3). Reject the collision at parent (1,1).
        expected = torch.tensor([[0., .8*2/3, .8/3],
                                 [.8*2/3, 0., .2/3],
                                 [.8/3, .2/3, 0.]])
        support = output['edge_support'][0, ..., 0]
        self.assertTrue(torch.allclose(support, expected, atol=1e-6), (support, expected))
        self.assertTrue(torch.equal(support.diag(), torch.zeros(3)))
        evidence = output['edge_evidence'][0]
        self.assertTrue(torch.allclose(evidence[..., 1][expected > 0], torch.ones(6)))
        reversed_fragment = {**fragment, 'local_edge_index': fragment['local_edge_index'].flip(-1)}
        reverse = module.map_to_parent(reversed_fragment, parent, atoms, mask)
        for key in ('edge_support', 'edge_evidence'):
            self.assertTrue(torch.allclose(output[key], reverse[key], atol=1e-6))

    def test_padded_peak_has_no_parent_projection(self):
        b=collate_fegdif_batch([self.sample]); self.model.eval()
        self.model.ablation='cascade_supervised'
        with torch.no_grad():
            encoded=self.model.encode_condition(b['X'],b['S'],b['peak_mask'],
                                                b['node_mask'],b['conditions'])
            parent,_,_=self.model.backbone(b['X'],b['A'],b['node_mask'],
                                           torch.tensor([.5]),global_cond=encoded['g_S'])
            local=encoded['fragment_local']
            base=self.model.fragment_relation_encoder.map_to_parent(
                local,parent,b['X'],b['node_mask'])
            fields=('local_nodes','local_atom_probs','local_active','local_boundary',
                    'choice','confidence','local_edge_index','local_edge_prob','evidence')
            padded={**local,**{key:torch.cat([local[key],local[key][:,:1]],dim=1)
                               for key in fields}}
            padded['peak_mask']=torch.cat([local['peak_mask'],
                                           torch.zeros_like(local['peak_mask'][:,:1])],dim=1)
            expanded=self.model.fragment_relation_encoder.map_to_parent(
                padded,parent,b['X'],b['node_mask'])
        for key in ('edge_support','edge_evidence','node_evidence'):
            self.assertTrue(torch.allclose(base[key],expanded[key],atol=1e-6),key)
        self.assertEqual(int(torch.count_nonzero(expanded['membership'][:,-1])),0)
        self.assertEqual(int(torch.count_nonzero(expanded['boundary'][:,-1])),0)

    def test_fragment_hypothesis_topk_sparsifies_parent_projection(self):
        batch = collate_fegdif_batch([self.sample])
        self.cfg.model.ablation = 'cascade_supervised'
        self.model = FEGDiffModel(
            self.cfg, torch.ones(5) / 5, torch.device('cpu')
        )
        self.model.eval()
        with torch.no_grad():
            encoded = self.model.encode_condition(
                batch['X'], batch['S'], batch['peak_mask'],
                batch['node_mask'], batch['conditions'],
            )
            parent, _, _ = self.model.backbone(
                batch['X'], batch['A'], batch['node_mask'], torch.tensor([.5]),
                global_cond=encoded['g_S'],
            )
            full = self.model.fragment_relation_encoder.map_to_parent(
                encoded['fragment_local'], parent, batch['X'], batch['node_mask']
            )
            self.model.fragment_relation_encoder.hypothesis_topk = 1
            sparse = self.model.fragment_relation_encoder.map_to_parent(
                encoded['fragment_local'], parent, batch['X'], batch['node_mask']
            )
        self.assertLessEqual(
            float(sparse['edge_support'].sum()),
            float(full['edge_support'].sum()) + 1e-6,
        )

    def test_lower_mapping_temperature_sharpens_parent_assignment(self):
        batch = collate_fegdif_batch([self.sample])
        self.cfg.model.ablation = 'cascade_supervised'
        self.cfg.model.fragment_mapping_temperature = 0.5
        sharp = FEGDiffModel(
            self.cfg, torch.ones(5) / 5, torch.device('cpu')
        ).eval()
        self.cfg.model.fragment_mapping_temperature = 1.0
        flat = FEGDiffModel(
            self.cfg, torch.ones(5) / 5, torch.device('cpu')
        ).eval()
        sharp.load_state_dict(flat.state_dict())
        with torch.no_grad():
            sharp_encoded = sharp.encode_condition(
                batch['X'], batch['S'], batch['peak_mask'],
                batch['node_mask'], batch['conditions'],
            )
            flat_encoded = flat.encode_condition(
                batch['X'], batch['S'], batch['peak_mask'],
                batch['node_mask'], batch['conditions'],
            )
            sharp_parent, _, _ = sharp.backbone(
                batch['X'], batch['A'], batch['node_mask'],
                torch.tensor([.5]), global_cond=sharp_encoded['g_S'],
            )
            flat_parent, _, _ = flat.backbone(
                batch['X'], batch['A'], batch['node_mask'],
                torch.tensor([.5]), global_cond=flat_encoded['g_S'],
            )
            sharp_map = sharp.fragment_relation_encoder.map_to_parent(
                sharp_encoded['fragment_local'], sharp_parent,
                batch['X'], batch['node_mask'],
            )
            flat_map = flat.fragment_relation_encoder.map_to_parent(
                flat_encoded['fragment_local'], flat_parent,
                batch['X'], batch['node_mask'],
            )
        sharp_entropy = -(
            sharp_map['mapping_weights']
            * sharp_map['mapping_weights'].clamp_min(1e-8).log()
        ).sum(-1)
        flat_entropy = -(
            flat_map['mapping_weights']
            * flat_map['mapping_weights'].clamp_min(1e-8).log()
        ).sum(-1)
        self.assertLessEqual(float(sharp_entropy.mean()), float(flat_entropy.mean()) + 1e-6)

    def test_sinkhorn_mapping_competes_for_parent_atoms(self):
        batch = collate_fegdif_batch([self.sample])
        self.cfg.model.ablation = 'cascade_supervised'
        self.cfg.model.fragment_mapping_assignment = 'sinkhorn'
        self.cfg.model.fragment_mapping_sinkhorn_iterations = 8
        model = FEGDiffModel(
            self.cfg, torch.ones(5) / 5, torch.device('cpu')
        ).eval()
        with torch.no_grad():
            encoded = model.encode_condition(
                batch['X'], batch['S'], batch['peak_mask'],
                batch['node_mask'], batch['conditions'],
            )
            parent, _, _ = model.backbone(
                batch['X'], batch['A'], batch['node_mask'],
                torch.tensor([.5]), global_cond=encoded['g_S'],
            )
            mapped = model.fragment_relation_encoder.map_to_parent(
                encoded['fragment_local'], parent,
                batch['X'], batch['node_mask'],
            )
        self.assertTrue(torch.isfinite(mapped['mapping_weights']).all())
        self.assertLessEqual(
            float(mapped['mapping_weights'].sum(-1).max()),
            1.0 + 1e-5,
        )

    def test_local_message_passes_reuse_parameters(self):
        self.cfg.model.fragment_message_passes = 3
        self.cfg.model.ablation = 'cascade_supervised'
        model = FEGDiffModel(
            self.cfg, torch.ones(5) / 5, torch.device('cpu')
        ).eval()
        one_pass = copy.deepcopy(model)
        one_pass.fragment_relation_encoder.message_passes = 1
        self.assertEqual(
            {k: tuple(v.shape) for k, v in model.state_dict().items()},
            {k: tuple(v.shape) for k, v in one_pass.state_dict().items()},
        )
        batch = collate_fegdif_batch([self.sample])
        with torch.no_grad():
            encoded = model.encode_condition(
                batch['X'], batch['S'], batch['peak_mask'],
                batch['node_mask'], batch['conditions'],
            )
        self.assertTrue(torch.isfinite(encoded['fragment_local']['local_bond']).all())

    def test_sinkhorn_mapping_is_invariant_to_parent_padding(self):
        torch.manual_seed(17)
        self.cfg.model.fragment_mapping_assignment = 'sinkhorn'
        self.cfg.model.fragment_local_nodes = 8
        model = FEGDiffModel(self.cfg, torch.ones(5)/5, torch.device('cpu')).eval()
        encoder = model.fragment_relation_encoder
        atoms = torch.zeros(1, 3, len(self.cfg.dataset.atom_types))
        atoms[..., 0] = 1
        mask = torch.ones(1, 3, dtype=torch.bool)
        with torch.no_grad():
            local = encoder(torch.randn(1, 2, 32), atoms, mask)
            parent = torch.randn(1, 3, 32) * 10
            original = encoder.map_to_parent(local, parent, atoms, mask)
            padded_atoms = torch.cat([atoms, torch.zeros(1, 7, atoms.shape[-1])], 1)
            padded_mask = torch.cat([mask, torch.zeros(1, 7, dtype=torch.bool)], 1)
            padded_parent = torch.cat([parent, torch.randn(1, 7, 32)], 1)
            padded = encoder.map_to_parent(local, padded_parent, padded_atoms, padded_mask)
        torch.testing.assert_close(padded['membership'][..., :3], original['membership'])
        torch.testing.assert_close(padded['edge_support'][:, :3, :3], original['edge_support'])
        self.assertEqual(float(padded['membership'][..., 3:].sum()), 0.0)
        torch.testing.assert_close(padded['mapping_weights'].sum(-1), torch.ones_like(padded['mapping_weights'][..., 0]))

    def test_supervised_bond_labels_follow_atom_permutation(self):
        sample=copy.deepcopy(self.sample)
        sample['candidate_mappings']=[[[[0,1,2]]],[]]
        batch=collate_fegdif_batch([sample])
        self.model.eval(); self.model.ablation='cascade_supervised'
        original=self.forward(batch)
        permutation,new_to_old=random_atom_permutation(batch['node_mask'])
        permuted=apply_permutation(batch,permutation,new_to_old)
        reordered=self.forward(permuted)
        self.assertTrue(torch.allclose(original['fragment_relation_loss'],
                                       reordered['fragment_relation_loss'],atol=1e-4))

    def test_fragment_evidence_controls_keep_base_and_rng_fixed(self):
        b=collate_fegdif_batch([self.sample]); self.model.eval()
        self.model.ablation='cascade_supervised'
        with torch.no_grad():
            encoded=self.model.encode_condition(b['X'],b['S'],b['peak_mask'],b['node_mask'],b['conditions'])
            outputs={}
            for mode in ('normal','zero','rotate'):
                self.model.cfg.fragment_evidence_control=mode
                before=torch.get_rng_state().clone()
                outputs[mode]=self.model.denoise(
                    b['X'],b['A'],b['node_mask'],torch.tensor([.5]),encoded)
                self.assertTrue(torch.equal(before,torch.get_rng_state()))
        for mode in ('zero','rotate'):
            self.assertTrue(torch.equal(outputs['normal']['base_logits'],outputs[mode]['base_logits']))
        for key in ('edge_evidence','edge_support','node_evidence',
                    'parent_membership','parent_boundary'):
            self.assertEqual(int(torch.count_nonzero(outputs['zero']['fragment_graph'][key])),0)
        self.model.cfg.fragment_evidence_control='normal'
        with torch.no_grad():
            for mode in ('support','support_valence'):
                self.model.cfg.selective_fragment_guidance=mode
                before=torch.get_rng_state().clone()
                gated=self.model.denoise(
                    b['X'],b['A'],b['node_mask'],torch.tensor([.5]),encoded)
                self.assertTrue(torch.equal(before,torch.get_rng_state()))
                self.assertTrue(torch.equal(outputs['normal']['base_logits'],gated['base_logits']))
                self.assertTrue(torch.isfinite(gated['guided_probs']).all())
                unsupported=gated['fragment_graph']['edge_support'].squeeze(-1)==0
                self.assertEqual(int(torch.count_nonzero(gated['edge_correction'][unsupported])),0)

    def test_mapping_marginal_permutation_and_no_label_leakage(self):
        self.model.eval(); b=collate_fegdif_batch([self.sample]); o=self.forward(b)
        self.assertLessEqual(float(o['fragment_graph']['membership'].max()), 1.0)
        self.assertLessEqual(float(o['fragment_graph']['boundary'].max()), 1.0)
        permutation,new_to_old=random_atom_permutation(b['node_mask'])
        perm=apply_permutation(b,permutation,new_to_old); other=self.forward(perm)
        self.assertTrue(torch.allclose(o['fragment_relation_loss'],other['fragment_relation_loss'],atol=1e-5))
        bare=self.forward(b,False)
        self.assertTrue(torch.equal(o['guided_probs'],bare['guided_probs']))
        self.assertTrue(torch.equal(o['fragment_graph']['membership'],bare['fragment_graph']['membership']))
        loss,_=compute_losses(o,b,self.cfg,True); loss.backward()
        self.assertTrue(torch.isfinite(loss))
    def test_joint_energy_and_sampler(self):
        from src.diffusion.noise_schedule import build_edge_transition
        from src.sample import sample_molecules
        self.model.eval(); b=collate_fegdif_batch([self.sample]); o=self.forward(b,False)
        self.assertTrue(torch.isfinite(o['guided_probs']).all())
        schedule,transition=build_edge_transition('cosine',3,torch.ones(5)/5)
        with torch.no_grad():
            torch.manual_seed(123)
            edges=sample_molecules(self.model,schedule,transition,b['X'],b['S'],b['peak_mask'],b['node_mask'],self.cfg,b['conditions'])
            steps=[]
            torch.manual_seed(123)
            traced=sample_molecules(self.model,schedule,transition,b['X'],b['S'],b['peak_mask'],b['node_mask'],self.cfg,b['conditions'],trace_callback=lambda step,before,heads,after: steps.append(step))
        self.assertTrue(torch.equal(edges,edges.transpose(1,2)))
        self.assertTrue(torch.equal(edges,traced))
        self.assertEqual(steps,[3,2,1])

    def test_inference_handles_grouped_gzip_and_different_graph_sizes(self):
        import gzip, json, sys, tempfile
        from pathlib import Path
        from unittest.mock import patch
        from src.sample import load_inference_samples, main as sample_main
        from src.utils import save_checkpoint
        records = {
            'first': {'formula': 'C2H6O', 'spectra': [{'peaks': [[31, 100], [45, 30]]}]},
            'second': {'formula': 'CH4O', 'spectra': [{'peaks': [[15, 100], [31, 20]]}]},
        }
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'input.json.gz'
            checkpoint = Path(directory) / 'model.pt'
            output = Path(directory) / 'samples.json'
            with gzip.open(source, 'wt', encoding='utf-8') as stream:
                json.dump(records, stream)
            self.assertEqual(len(load_inference_samples(str(source), max_samples=1)), 1)
            save_checkpoint(self.model, str(checkpoint))
            arguments = [
                'sample', '--samples', str(source), '--checkpoint', str(checkpoint),
                '--output', str(output), '--device', 'cpu', '--samples-per-input', '2',
                '--set', 'model.hidden_dim=32', 'model.num_layers=1', 'model.num_heads=4',
                'model.global_spectrum_layers=1', 'model.global_spectrum_num_heads=4',
                'model.timesteps=3', 'model.spectrum_peak_cross_attention=false',
                '--final-step-attempts', '8',
            ]
            with patch.object(sys, 'argv', arguments):
                sample_main()
            result = json.loads(output.read_text(encoding='utf-8'))
            self.assertEqual(len(result['results']), 4)
            self.assertEqual([row['input_index'] for row in result['results']], [0, 0, 1, 1])
            self.assertIn('initial_validity', result['metrics'])
            self.assertEqual(result['metrics']['final_step_attempts_per_candidate'], 8)
    def test_metrics_best_of_k_and_missing_failures(self):
        group=['CO',None,None,None,'CCO']+[None]*5
        r=ranked_metrics([group],['CCO'],['C2H6O'],.5)
        self.assertEqual(r['Accuracy@1'],0); self.assertEqual(r['Accuracy@5'],1)
        self.assertEqual(r['MCES@5'],0); self.assertEqual(r['Morgan Tanimoto@5'],1)
        self.assertAlmostEqual(r['MRR@10'],.2); self.assertAlmostEqual(r['Formula Consistency'],.1)

    def test_deuterium_formula_matches_explicit_graph_atom(self):
        from src.analysis.rdkit_functions import formula_to_X, matches_formula, molecule_formula
        mol = smiles_to_mol('[2H]OC')
        formula = molecule_formula(mol)
        self.assertEqual(formula, 'CH3DO')
        self.assertEqual(formula_to_X(formula).shape[0], mol_to_graph(mol)[0].shape[0])
        self.assertTrue(matches_formula(mol, formula))
    def test_aromatic_nh_reference_roundtrip(self):
        from src.analysis.rdkit_functions import audit_smiles_graph_roundtrip
        smiles = 'O=C(O)C1C(O)CC[C@H]2CN3CCc4c([nH]c5ccccc45)C3CC12'
        audit = audit_smiles_graph_roundtrip(smiles)
        self.assertTrue(audit['ok'], audit['error'])
        self.assertEqual(audit['input_formula'], audit['roundtrip_formula'])
        self.assertTrue(audit['decode']['inferred_aromatic_nh_indices'])
    def test_aromatic_n_without_h_roundtrip(self):
        from src.analysis.rdkit_functions import audit_smiles_graph_roundtrip
        audit = audit_smiles_graph_roundtrip('c1ccncc1')
        self.assertTrue(audit['ok'], audit['error'])
        self.assertEqual(audit['decode']['inferred_aromatic_nh_indices'], [])
    def test_validity_not_annotation_status(self):
        import tempfile,json
        from pathlib import Path
        from src.datasets.fegdif_dataset import FEGDiffAnnotationDataset
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'sample.json'
            path.write_text(json.dumps({'mol':{'smiles':'CCO','formula':'C2H6O','spectra':[
                {'peaks':[[31,100]],'annotation':{'status':'timeout'}},
                {'peaks':[[31,'NaN']],'annotation':{'status':'ok'}}]}},allow_nan=False))
            data=FEGDiffAnnotationDataset(str(path),list(self.cfg.dataset.atom_types))
            rows=list(data.iter_all())
            self.assertEqual(len(rows),1); self.assertEqual(rows[0]['candidate_mappings'],[[]])
            edge_ids=rows[0]['A'].argmax(axis=-1)
            upper=edge_ids[np.triu_indices(edge_ids.shape[0],k=1)]
            expected=np.maximum(np.bincount(upper,minlength=5)/len(upper),1e-6)
            expected=expected/expected.sum()
            np.testing.assert_allclose(data.compute_edge_marginals().numpy(),expected,rtol=1e-6)
            control=FEGDiffAnnotationDataset(str(path),list(self.cfg.dataset.atom_types),retain_unannotated=False)
            self.assertEqual(list(control.iter_all()),[])

    def test_condition_controls(self):
        b=collate_fegdif_batch([self.sample])
        for ablation in ('cascade_masked','cascade_unsupervised'):
            self.cfg.model.ablation=ablation
            self.model=FEGDiffModel(self.cfg,torch.ones(5)/5,torch.device('cpu'))
            o=self.forward(b); self.assertTrue(torch.isfinite(o['guided_probs']).all())
        self.cfg.model.ablation='cascade_supervised'
        self.model=FEGDiffModel(self.cfg,torch.ones(5)/5,torch.device('cpu'))
        o=self.forward(b); loss,_=compute_losses(o,b,self.cfg,True); loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_evidence_fusion_preserves_zero_initialized_base(self):
        self.cfg.model.correction_fusion = 'evidence'
        self.cfg.model.ablation = 'cascade_supervised'
        cascade = FEGDiffModel(
            self.cfg, torch.ones(5) / 5, torch.device('cpu')
        )
        cascade.load_state_dict(self.model.state_dict())
        torch.nn.init.zeros_(cascade.edge_corrector[-1].weight)
        torch.nn.init.zeros_(cascade.edge_corrector[-1].bias)
        batch = collate_fegdif_batch([self.sample])
        output = cascade(
            batch['X'], batch['A'], batch['S'], batch['peak_mask'],
            batch['node_mask'], torch.tensor([.5]), conditions=batch['conditions'],
        )
        valid = torch.triu(
            batch['node_mask'][:, :, None] & batch['node_mask'][:, None, :],
            diagonal=1,
        )
        self.assertTrue(torch.allclose(
            output['guided_probs'][valid], output['base_probs'][valid],
            atol=1e-6,
        ))

    def test_evidence_fusion_gate_has_nonzero_initial_gradient(self):
        self.cfg.model.correction_fusion = 'evidence'
        self.cfg.model.ablation = 'cascade_supervised'
        cascade = FEGDiffModel(
            self.cfg, torch.ones(5) / 5, torch.device('cpu')
        )
        cascade.load_state_dict(self.model.state_dict())
        output_layer = cascade.edge_corrector[-1]
        torch.nn.init.zeros_(output_layer.weight)
        torch.nn.init.zeros_(output_layer.bias)
        batch = collate_fegdif_batch([self.sample])
        output = cascade(
            batch['X'], batch['A'], batch['S'], batch['peak_mask'],
            batch['node_mask'], torch.tensor([.5]), conditions=batch['conditions'],
        )
        with torch.no_grad():
            output_layer.weight[0, 0] = 0.01
        changed = cascade(
            batch['X'], batch['A'], batch['S'], batch['peak_mask'],
            batch['node_mask'], torch.tensor([.5]), conditions=batch['conditions'],
        )
        self.assertGreater(
            float((changed['guided_probs'] - output['guided_probs']).abs().max()),
            0.0,
        )

    def test_cascade_starts_at_base_and_keeps_base_frozen(self):
        self.cfg.model.ablation = 'cascade_unsupervised'
        cascade = FEGDiffModel(self.cfg, torch.ones(5) / 5, torch.device('cpu'))
        cascade.load_state_dict(self.model.state_dict())
        torch.nn.init.zeros_(cascade.edge_corrector[-1].weight)
        torch.nn.init.zeros_(cascade.edge_corrector[-1].bias)
        cascade.global_spectrum_encoder.requires_grad_(False)
        cascade.backbone.requires_grad_(False)
        batch = collate_fegdif_batch([self.sample])
        t = torch.tensor([.5])
        out = cascade(batch['X'], batch['A'], batch['S'], batch['peak_mask'],
                      batch['node_mask'], t, conditions=batch['conditions'], supervision=batch)
        valid = torch.triu(batch['node_mask'][:, :, None] &
                           batch['node_mask'][:, None, :], diagonal=1)
        self.assertTrue(torch.allclose(out['guided_probs'][valid], out['base_probs'][valid], atol=1e-6))
        with torch.no_grad():
            cascade.edge_corrector[-1].weight.normal_(std=0.01)
        out = cascade(batch['X'], batch['A'], batch['S'], batch['peak_mask'],
                      batch['node_mask'], t, conditions=batch['conditions'], supervision=batch)
        loss, _ = compute_losses(out, batch, self.cfg, training=True)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(parameter.grad is None for parameter in cascade.backbone.parameters()))
        self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                            for parameter in cascade.fragment_relation_encoder.parameters()))

    def test_cascade_inherits_base_valence_prior(self):
        self.cfg.model.base_valence_projection = True
        self.cfg.model.cascade_valence_projection = False
        self.cfg.model.ablation = 'global_only'
        base = FEGDiffModel(
            self.cfg, torch.ones(5) / 5, torch.device('cpu')
        ).eval()
        self.cfg.model.ablation = 'cascade_unsupervised'
        cascade = FEGDiffModel(
            self.cfg, torch.ones(5) / 5, torch.device('cpu')
        ).eval()
        cascade.load_state_dict(base.state_dict())
        torch.nn.init.zeros_(cascade.edge_corrector[-1].weight)
        torch.nn.init.zeros_(cascade.edge_corrector[-1].bias)
        batch = collate_fegdif_batch([self.sample])
        with torch.no_grad():
            base_out = base(
                batch['X'], batch['A'], batch['S'], batch['peak_mask'],
                batch['node_mask'], torch.tensor([.5]),
                conditions=batch['conditions'],
            )
            cascade_out = cascade(
                batch['X'], batch['A'], batch['S'], batch['peak_mask'],
                batch['node_mask'], torch.tensor([.5]),
                conditions=batch['conditions'],
            )
        valid = torch.triu(
            batch['node_mask'][:, :, None]
            & batch['node_mask'][:, None, :],
            diagonal=1,
        )
        self.assertTrue(torch.allclose(
            base_out['guided_probs'][valid],
            cascade_out['guided_probs'][valid],
            atol=1e-6,
        ))
        self.assertTrue(torch.allclose(
            cascade_out['base_probs'][valid],
            cascade_out['guided_probs'][valid],
            atol=1e-6,
        ))

    def test_raw_generation_metrics_keep_invalid_and_formula_mismatch(self):
        from src.metrics.molecular_metrics import raw_generation_metrics
        groups = [
            [{"raw_smiles": "CCO"}, {"raw_smiles": "CC.O"}, {"raw_smiles": None}],
            [{"raw_smiles": "CCO"}],
        ]
        metrics = raw_generation_metrics(groups, ["CCO", "CCO"], ["C2H6O", "C3H8O"])
        self.assertAlmostEqual(metrics["raw_morgan_top1"], 1.0)
        self.assertAlmostEqual(metrics["raw_morgan_top5"], 1.0)
        self.assertAlmostEqual(metrics["raw_connected_validity"], (1 / 3 + 1) / 2)
        self.assertAlmostEqual(metrics["raw_connected_formula_at5"], 0.5)

    def test_training_artifact_names(self):
        from src.utils import training_run_name
        name=training_run_name(self.cfg,'20261102_120000')
        self.assertTrue(name.startswith('20261102_120000_fegdif_'))
        self.assertIn('formula0p25_localbond0p5_boundary0p5_relation0p2_confidence0p2',name)
        self.assertIn('localgraph',training_run_name(self.cfg,'20261102_120000'))
        self.assertNotIn('/',name)

    def test_experimental_metadata_masks_match_prediction_dimensions(self):
        from src.datasets.condition_vocab import NUM_ADDUCT_CLASSES
        from src.datasets.spectra_dataset import parse_energy, parse_precursor
        from src.train_global_spectrum_encoder import tensor_batch, metadata_auxiliary_loss
        rows = [
            {'instrument': 1, 'instrument_type': 'HCD', 'ion_mode': 1,
             'precursor_type': '[M+H]+', 'energy': parse_energy('NCE=20% 9eV'),
             'precursor': parse_precursor({'precursor_type': '[M+H]+', 'precursor_mz': 246.9})},
            {'instrument': 0, 'instrument_type': '', 'ion_mode': 0,
             'precursor_type': '', 'energy': parse_energy(''), 'precursor': parse_precursor({})},
        ]
        raw = {
            'peaks': np.zeros((2, 1, 2), dtype=np.float32),
            'peak_mask': np.ones((2, 1), dtype=bool),
            'peak_index': np.zeros((2, 1), dtype=np.int32),
            'formula': np.zeros((2, 120), dtype=np.float32),
            'precursor': np.stack([row['precursor'] for row in rows]),
            'energy': np.stack([row['energy'] for row in rows]),
            'instrument': np.array([row['instrument'] for row in rows]),
            'ion_mode': np.array([row['ion_mode'] for row in rows]),
            'metadata': rows, 'formula_strings': ['C', 'C'],
            'inchikeys': ['a', 'b'], 'duplicated': np.zeros(2, dtype=bool),
        }
        targets = tensor_batch(raw, torch.device('cpu'))['metadata_targets']
        self.assertEqual(tuple(targets['energy_mask'].shape), (2, 6))
        self.assertEqual(tuple(targets['precursor_mask'].shape), (2, 5))
        predictions = {
            'instrument_logits': torch.zeros(2, 4),
            'ion_mode_logits': torch.zeros(2, 3),
            'adduct_logits': torch.zeros(2, NUM_ADDUCT_CLASSES),
            'energy': torch.zeros(2, 6), 'precursor': torch.zeros(2, 5),
        }
        self.assertTrue(torch.isfinite(metadata_auxiliary_loss(predictions, targets)))

    def test_backbones(self):
        b=collate_fegdif_batch([self.sample])
        for mode in ('transformer','mpnn','hybrid'):
            self.cfg.model.backbone=mode
            self.model=FEGDiffModel(self.cfg,torch.ones(5)/5,torch.device('cpu'))
            o=self.forward(b); loss,_=compute_losses(o,b,self.cfg,True); loss.backward()
            self.assertTrue(torch.isfinite(loss))

    def test_hypothesis_trust_warm_start_is_neutral_and_base_is_required(self):
        from src.train import _load_initial_model_state
        self.cfg.model.ablation = 'cascade_supervised'
        original = FEGDiffModel(self.cfg, torch.ones(5)/5, torch.device('cpu')).eval()
        # Use a nonzero pretrained correction head, rather than a trivial zero
        # head that would hide changed projected evidence.
        torch.nn.init.normal_(original.edge_corrector[-1].weight, std=0.02)
        self.cfg.model.fragment_graph_conditioned_trust = True
        adapted = FEGDiffModel(self.cfg, torch.ones(5)/5, torch.device('cpu')).eval()
        _load_initial_model_state(adapted, original.state_dict())
        batch = collate_fegdif_batch([self.sample])
        args = (batch['X'], batch['A'], batch['S'], batch['peak_mask'],
                batch['node_mask'], torch.tensor([0.5]))
        with torch.no_grad():
            before = original(*args, conditions=batch['conditions'])
            after = adapted(*args, conditions=batch['conditions'])
        for key in ('base_logits', 'guided_probs'):
            self.assertTrue(torch.equal(before[key], after[key]), key)
        for key in ('node_evidence', 'edge_support', 'edge_evidence', 'parent_membership'):
            self.assertTrue(torch.equal(before['fragment_graph'][key], after['fragment_graph'][key]), key)
        state = dict(original.state_dict())
        del state[next(name for name in state if name.startswith('backbone.'))]
        with self.assertRaises(ValueError):
            _load_initial_model_state(adapted, state)
        partial = dict(adapted.state_dict())
        del partial['fragment_relation_encoder.hypothesis_trust.0.weight']
        with self.assertRaises(ValueError):
            _load_initial_model_state(adapted, partial)

    def test_optional_trust_does_not_shift_shared_weights_or_training_rng(self):
        self.cfg.model.ablation = 'cascade_supervised'
        torch.manual_seed(51)
        original = FEGDiffModel(self.cfg, torch.ones(5)/5, torch.device('cpu'))
        expected_rng = torch.get_rng_state().clone()
        self.cfg.model.fragment_graph_conditioned_trust = True
        torch.manual_seed(51)
        adapted = FEGDiffModel(self.cfg, torch.ones(5)/5, torch.device('cpu'))
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
        for key, tensor in original.state_dict().items():
            self.assertTrue(torch.equal(tensor, adapted.state_dict()[key]), key)

    def test_hypothesis_trust_gradients_and_parent_permutation(self):
        self.cfg.model.ablation = 'cascade_supervised'
        self.cfg.model.fragment_graph_conditioned_trust = True
        self.model = FEGDiffModel(self.cfg, torch.ones(5)/5, torch.device('cpu')).eval()
        encoder = self.model.fragment_relation_encoder
        batch = collate_fegdif_batch([self.sample])
        encoded = self.model.encode_condition(batch['X'], batch['S'], batch['peak_mask'],
                                              batch['node_mask'], batch['conditions'])
        parent = torch.randn(1, 3, 32, requires_grad=True)
        time = torch.tensor([0.4], requires_grad=True)
        out = encoder.map_to_parent(encoded['fragment_local'], parent, batch['X'], batch['node_mask'], t=time)
        out['edge_support'].sum().backward(retain_graph=True)
        self.assertGreater(float(encoder.hypothesis_trust[-1].weight.grad.abs().sum()), 0)
        # After the neutral head moves, both current graph states and time must
        # influence the gate. Source annotations are never passed here.
        torch.nn.init.normal_(encoder.hypothesis_trust[-1].weight, std=0.1)
        parent.grad = None
        time.grad = None
        out = encoder.map_to_parent(encoded['fragment_local'], parent, batch['X'], batch['node_mask'], t=time)
        out['hypothesis_trust'].sum().backward()
        self.assertGreater(float(parent.grad.abs().sum()), 0)
        self.assertGreater(float(time.grad.abs().sum()), 0)
        perm = torch.tensor([2, 0, 1])
        with torch.no_grad():
            moved = encoder.map_to_parent(encoded['fragment_local'], parent[:, perm],
                                         batch['X'][:, perm], batch['node_mask'][:, perm], t=time)
        torch.testing.assert_close(moved['hypothesis_trust'], out['hypothesis_trust'])
        torch.testing.assert_close(moved['edge_support'], out['edge_support'][:, perm][:, :, perm])

    def test_hypothesis_trust_padding_cannot_create_evidence(self):
        self.cfg.model.fragment_graph_conditioned_trust = True
        self.model = FEGDiffModel(self.cfg, torch.ones(5)/5, torch.device('cpu'))
        encoder = self.model.fragment_relation_encoder
        peaks = torch.randn(1, 2, 32)
        atom = torch.zeros(1, 4, len(self.cfg.dataset.atom_types))
        atom[..., 0] = 1
        mask = torch.tensor([[True, True, True, False]])
        peak_mask = torch.tensor([[True, False]])
        local = encoder(peaks, atom, mask, peak_mask=peak_mask)
        parent = torch.randn(1, 4, 32)
        out = encoder.map_to_parent(local, parent, atom, mask, t=torch.tensor([0.4]))
        self.assertEqual(float(out['projection_slot_weight'][:, 1].sum()), 0)
        self.assertEqual(float(out['edge_support'][:, 3].sum()), 0)
        self.assertEqual(float(out['edge_support'][:, :, 3].sum()), 0)
        self.assertTrue(torch.isfinite(out['hypothesis_trust']).all())

    def test_graph_correction_warm_start_is_neutral_and_learns(self):
        from src.train import _load_initial_model_state
        self.cfg.model.ablation = 'cascade_supervised'
        torch.manual_seed(81)
        original = FEGDiffModel(self.cfg, torch.ones(5)/5, torch.device('cpu')).eval()
        rng = torch.get_rng_state().clone()
        torch.nn.init.normal_(original.edge_corrector[-1].weight, std=0.02)
        state = original.state_dict()
        self.cfg.model.fragment_graph_correction = True
        torch.manual_seed(81)
        adapted = FEGDiffModel(self.cfg, torch.ones(5)/5, torch.device('cpu')).eval()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        _load_initial_model_state(adapted, state)
        batch = collate_fegdif_batch([self.sample])
        args = (batch['X'], batch['A'], batch['S'], batch['peak_mask'],
                batch['node_mask'], torch.tensor([0.5]))
        with torch.no_grad():
            before = original(*args, conditions=batch['conditions'])
            after = adapted(*args, conditions=batch['conditions'])
        torch.testing.assert_close(before['guided_probs'], after['guided_probs'], rtol=0, atol=0)
        loss, _ = compute_losses(adapted(*args, conditions=batch['conditions'], supervision=batch),
                                 batch, self.cfg, training=True)
        loss.backward()
        self.assertGreater(float(adapted.fragment_graph_adapter.edge_head[-1].weight.grad.abs().sum()), 0)
        partial = dict(adapted.state_dict())
        del partial['fragment_graph_adapter.node_input.0.weight']
        with self.assertRaises(ValueError):
            _load_initial_model_state(adapted, partial)

    def test_graph_correction_respects_atom_permutation_and_padding(self):
        from src.models.diffusion_model import FragmentGraphAdapter
        torch.manual_seed(13)
        adapter = FragmentGraphAdapter(8, 5)
        torch.nn.init.normal_(adapter.edge_head[-1].weight, std=0.02)
        nodes = torch.randn(1, 4, 8)
        mask = torch.tensor([[True, True, True, False]])
        logits = torch.randn(1, 4, 4, 5)
        probs = logits.softmax(-1)
        fragment = {
            'edge_support': torch.rand(1, 4, 4, 1),
            'edge_evidence': torch.rand(1, 4, 4, 5),
            'node_evidence': torch.randn(1, 4, 8),
            'parent_membership': torch.rand(1, 4),
            'parent_boundary': torch.rand(1, 4),
        }
        fragment['edge_support'] = (fragment['edge_support'] + fragment['edge_support'].transpose(1, 2))/2
        fragment['edge_evidence'] = (fragment['edge_evidence'] + fragment['edge_evidence'].transpose(1, 2))/2
        probs = (probs + probs.transpose(1, 2))/2
        result = adapter(nodes, mask, probs, fragment, torch.tensor([0.4]))
        self.assertEqual(float(result[:, 3].abs().sum()), 0)
        self.assertEqual(float(result[:, :, 3].abs().sum()), 0)
        torch.testing.assert_close(result, result.transpose(1, 2))
        perm = torch.tensor([2, 0, 1, 3])
        moved = {k: (v[:, perm][:, :, perm] if v.ndim == 4 else v[:, perm])
                 for k, v in fragment.items()}
        reordered = adapter(nodes[:, perm], mask[:, perm], probs[:, perm][:, :, perm], moved,
                            torch.tensor([0.4]))
        torch.testing.assert_close(reordered, result[:, perm][:, :, perm])
        # The direct features for (0,1) stay fixed. Changing a neighboring
        # edge (1,2) must still change its correction through node messages.
        changed = probs.clone()
        changed[:, 1, 2] = torch.tensor([0.01, 0.96, 0.01, 0.01, 0.01])
        changed[:, 2, 1] = changed[:, 1, 2]
        neighbor_result = adapter(nodes, mask, changed, fragment, torch.tensor([0.4]))
        self.assertGreater(float((result[:, 0, 1] - neighbor_result[:, 0, 1]).abs().max()), 1e-7)

if __name__=='__main__': unittest.main()
