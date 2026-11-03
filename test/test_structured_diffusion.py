"""Small CPU regression checks for information boundaries and ranked evaluation."""
import copy
import unittest
import numpy as np
import torch
from src.utils import load_config
from src.datasets.fegdif_dataset import collate_fegdif_batch
from src.analysis.rdkit_functions import smiles_to_mol, mol_to_graph
from src.models.diffusion_model import FEGDiffModel
from src.train import compute_losses, apply_permutation, random_permutation_matrix
from src.metrics.molecular_metrics import ranked_metrics

class StructuredDiffusionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg=load_config(overrides=['model.hidden_dim=32','model.num_layers=1','model.num_heads=4','model.global_spectrum_layers=1','model.global_spectrum_num_heads=4','model.timesteps=3'])
        x,a=mol_to_graph(smiles_to_mol('CCO'),list(self.cfg.dataset.atom_types),5)
        self.sample={'X':x.numpy(),'A':a.numpy(),'S':np.array([[31.,1.],[45.,.3]],dtype=np.float32),'candidate_mappings':[[[[0],[1]],[[2]]],[]],'formula':'C2H6O'}
        self.model=FEGDiffModel(self.cfg,torch.ones(5)/5,torch.device('cpu'))
    def forward(self,b,supervise=True):
        return self.model(b['X'],b['A'],b['S'],b['peak_mask'],b['node_mask'],torch.tensor([.5]),conditions=b['conditions'],supervision=b if supervise else None)
    def test_no_annotations_still_train_and_not_negative(self):
        s=copy.deepcopy(self.sample); s['candidate_mappings']=[[],[]]
        b=collate_fegdif_batch([s]); o=self.forward(b)
        loss,values=compute_losses(o,b,self.cfg,training=True); loss.backward()
        self.assertTrue(torch.isfinite(loss)); self.assertEqual(values['L_relation'],0)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in self.model.global_spectrum_encoder.parameters()))
    def test_mapping_marginal_permutation_and_no_label_leakage(self):
        self.model.eval(); b=collate_fegdif_batch([self.sample]); o=self.forward(b)
        perm=apply_permutation(b,random_permutation_matrix(b['node_mask'])); other=self.forward(perm)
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
            edges=sample_molecules(self.model,schedule,transition,b['X'],b['S'],b['peak_mask'],b['node_mask'],self.cfg,b['conditions'])
        self.assertTrue(torch.equal(edges,edges.transpose(1,2)))
    def test_metrics_best_of_k_and_missing_failures(self):
        group=['CO',None,None,None,'CCO']+[None]*5
        r=ranked_metrics([group],['CCO'],['C2H6O'],.5)
        self.assertEqual(r['Accuracy@1'],0); self.assertEqual(r['Accuracy@5'],1)
        self.assertEqual(r['MCES@5'],0); self.assertEqual(r['Morgan Tanimoto@5'],1)
        self.assertAlmostEqual(r['MRR@10'],.2); self.assertAlmostEqual(r['Formula Consistency'],.1)
    def test_validity_not_annotation_status(self):
        import tempfile,json
        from pathlib import Path
        from src.datasets.fegdif_dataset import FEGDiffAnnotationDataset
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'sample.json'
            path.write_text(json.dumps({'mol':{'smiles':'CCO','formula':'C2H6O','spectra':[
                {'peaks':[[31,100]],'annotation':{'status':'timeout'}},
                {'peaks':[[31,float('nan')]],'annotation':{'status':'ok'}}]}}))
            data=FEGDiffAnnotationDataset(str(path),list(self.cfg.dataset.atom_types))
            rows=list(data.iter_all())
            self.assertEqual(len(rows),1); self.assertEqual(rows[0]['candidate_mappings'],[[]])
            control=FEGDiffAnnotationDataset(str(path),list(self.cfg.dataset.atom_types),retain_unannotated=False)
            self.assertEqual(list(control.iter_all()),[])

    def test_calibration_and_condition_controls(self):
        from src.analysis.calibrate_confidence import fit_temperature
        calibrated=fit_temperature([-4,-2,2,4],[0,0,1,1])
        self.assertGreater(calibrated['temperature'],0)
        self.assertLessEqual(calibrated['after']['brier'],calibrated['before']['brier'])
        b=collate_fegdif_batch([self.sample])
        for ablation in ('full','no_peak_relations'):
            self.cfg.model.ablation=ablation
            self.model=FEGDiffModel(self.cfg,torch.ones(5)/5,torch.device('cpu'))
            o=self.forward(b); self.assertTrue(torch.isfinite(o['guided_probs']).all())
        self.cfg.model.ablation='full'
        self.model=FEGDiffModel(self.cfg,torch.ones(5)/5,torch.device('cpu'))
        o=self.forward(b); loss,_=compute_losses(o,b,self.cfg,True); loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_training_artifact_names(self):
        from src.utils import training_run_name
        name=training_run_name(self.cfg,'20261102_120000')
        self.assertTrue(name.startswith('20261102_120000_fegdif_'))
        self.assertIn('formula0p25_boundary0p5_relation0p2_confidence0p2',name)
        self.assertIn('localgraph',training_run_name(self.cfg,'20261102_120000'))
        self.assertNotIn('/',name)

    def test_backbones(self):
        b=collate_fegdif_batch([self.sample])
        for mode in ('transformer','mpnn','hybrid'):
            self.cfg.model.backbone=mode
            self.model=FEGDiffModel(self.cfg,torch.ones(5)/5,torch.device('cpu'))
            o=self.forward(b); loss,_=compute_losses(o,b,self.cfg,True); loss.backward()
            self.assertTrue(torch.isfinite(loss))

if __name__=='__main__': unittest.main()
