from __future__ import annotations
import inspect, json, subprocess, sys, tempfile, unittest
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from local_support_clip.checkpoint import atomic_torch_save, load_checkpoint
from local_support_clip.config import DATASETS, ExperimentConfig, load_config
from local_support_clip.method import adapt_projector, build_fixed_anchors, build_support_geometry, cyclic_view_indices, sc_logits, sg_prox_penalty
from local_support_clip.evaluation import evaluate_projector

def synthetic(views=3,shots=1,classes=3,din=5,dout=4):
    torch.manual_seed(7); n=shots*classes
    features=torch.randn(views,n,din); labels=torch.arange(classes).repeat_interleave(shots)
    w0=torch.randn(dout,din)*.1; bias=torch.randn(dout)*.01; text=F.normalize(torch.randn(dout,classes),dim=0)
    return features,labels,w0,bias,text

class CoreTests(unittest.TestCase):
    def test_import_and_registry(self): self.assertEqual(len(DATASETS),11); self.assertIn("ImageNet",DATASETS)
    def test_configs(self):
        self.assertEqual(load_config(ROOT/"configs/rn50.yaml").backbone,"RN50")
        self.assertEqual(load_config(ROOT/"configs/vit_b16.yaml").backbone,"ViT-B/16")
    def test_schedule_300(self): self.assertEqual(cyclic_view_indices(300,300),list(range(300)))
    def test_sc_shapes_normalization_and_fixed_anchor(self):
        x,y,w,b,t=synthetic(); visual,anchors=build_fixed_anchors(x,y,w,b,t,1)
        self.assertEqual(anchors.shape,t.shape); self.assertTrue(torch.allclose(anchors.norm(dim=0),torch.ones(3),atol=1e-6))
        self.assertFalse(anchors.requires_grad); self.assertTrue(torch.isfinite(sc_logits(F.normalize(F.linear(x[0],w,b),dim=-1),t,anchors,100,.1)).all())
    def test_geometry_trace_normalization(self):
        x,*_=synthetic(); g=build_support_geometry(x); e=(x-g.identity_mean.unsqueeze(0))/g.identity_rms[None,:,None]
        self.assertTrue(torch.allclose(e.square().mean(dim=(0,2)),torch.ones(x.shape[1]),atol=1e-5))
    def test_sg_finite_and_iso_boundary(self):
        x,y,w,b,t=synthetic(); g=build_support_geometry(x); current=w+.01; residual=(x[0]-g.identity_mean)/g.identity_rms[:,None]
        p,parts=sg_prox_penalty(current,w,residual,.5,1,y.numel()); self.assertTrue(torch.isfinite(p))
        iso,_=sg_prox_penalty(current,w,residual,0,1,y.numel())
        self.assertTrue(torch.allclose(iso,(current-w).square().sum()/y.numel()))
    def test_backward_projector_only_and_frozen_state(self):
        x,y,w,b,t=synthetic(views=2); cfg=ExperimentConfig("RN50",num_views=2,adaptation_epochs=2)
        original_bias=b.clone(); out,bias,anchors,metrics=adapt_projector(x,y,w,b,t,1,cfg)
        self.assertFalse(out.requires_grad); self.assertTrue(torch.equal(bias,original_bias)); self.assertFalse(anchors.requires_grad)
        self.assertTrue(metrics["anchors_fixed"]); self.assertFalse(metrics["query_accessed"])
        self.assertEqual(metrics["trainable_parameter_names"],["visual_projection_matrix"])
        self.assertNotEqual(float((out-w).norm()),0.0)
    def test_query_not_in_adaptation_api(self):
        names=set(inspect.signature(adapt_projector).parameters); self.assertFalse(names & {"query","query_features","query_labels","test_features","test_labels"})
    def test_checkpoint_roundtrip_and_eval(self):
        x,y,w,b,t=synthetic(views=2); cfg=ExperimentConfig("RN50",num_views=2,adaptation_epochs=1)
        out,bias,anchors,_=adapt_projector(x,y,w,b,t,1,cfg)
        payload={"visual_projection":out,"projection_bias":bias,"fixed_anchors":anchors,"text_prototypes":t,"backbone":"RN50","dataset":"ImageNet","shots":1,"support_seed":1,"epoch":1,"num_views":2,"class_names":["a","b","c"],"sc_classifier":{},"sg_prox":{},"optimizer":{},"resolved_config":{},"support_cache_metadata":{}}
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"c.pt"; atomic_torch_save(path,payload); loaded=load_checkpoint(path,backbone="RN50",dataset="ImageNet",class_names=["a","b","c"])
            result=evaluate_projector(torch.randn(5,5),torch.tensor([0,1,2,0,1]),loaded["visual_projection"],loaded["projection_bias"],t,anchors,100,.1)
            self.assertEqual(result["count"],5)
    def test_cli_help(self):
        for script in ["train.py","evaluate.py","run_grid.py","aggregate_results.py"]:
            result=subprocess.run([sys.executable,str(ROOT/"scripts"/script),"--help"],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)

if __name__=="__main__": unittest.main()
