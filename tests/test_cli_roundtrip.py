from __future__ import annotations
import json, subprocess, sys, tempfile, unittest
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]

def run_roundtrip(backbone: str):
    temporary=tempfile.TemporaryDirectory(); root=Path(temporary.name); config=root/"tiny.yaml"
    config.write_text(f"""backbone: {backbone}
num_views: 2
adaptation_epochs: 1
optimizer: Adam
learning_rate: 0.0001
adam_epsilon: 0.0001
scheduler: CosineAnnealingLR
tau: 100.0
gamma: 0.1
alpha_geo: 0.5
c_prox: 1.0
geometry_epsilon: 1.0e-12
augmentation: synthetic
checkpoint_name: checkpoint_final.pt
""")
    tag=backbone.replace("/","-"); cache=root/f"feature_cache/{tag}/ImageNet"; (cache/"1shot/seed1").mkdir(parents=True)
    names=["a","b","c"]; w=torch.randn(4,5)*.1; bias=torch.zeros(4) if backbone=="RN50" else None; text=F.normalize(torch.randn(4,3),dim=0)
    metadata={"backbone":backbone,"dataset":"ImageNet","manifest_checksum":"fixture"}
    torch.save({"w0":w,"bias":bias,"text_prototypes":text,"class_names":names,"metadata":metadata},cache/"constants.pt")
    torch.save({"features":torch.randn(2,3,5),"labels":torch.arange(3),"metadata":{**metadata,"shots":1,"support_seed":1}},cache/"1shot/seed1/support.pt")
    torch.save({"features":torch.randn(6,5),"labels":torch.tensor([0,1,2,0,1,2]),"metadata":{**metadata,"split":"test"}},cache/"test.pt")
    out=root/"out"
    train=[sys.executable,str(ROOT/"scripts/train.py"),"--config",str(config),"--dataset","ImageNet","--data-root",str(root),"--shots","1","--seed","1","--output-dir",str(out),"--device","cpu"]
    result=subprocess.run(train,capture_output=True,text=True)
    if result.returncode: raise AssertionError(result.stderr)
    evaluate=[sys.executable,str(ROOT/"scripts/evaluate.py"),"--config",str(config),"--checkpoint",str(out/"checkpoint_final.pt"),"--dataset","ImageNet","--data-root",str(root),"--shots","1","--seed","1","--output-dir",str(out),"--device","cpu"]
    result=subprocess.run(evaluate,capture_output=True,text=True)
    if result.returncode: raise AssertionError(result.stderr)
    payload=json.loads((out/"evaluation.json").read_text()); temporary.cleanup(); return payload

class CLIRoundTrip(unittest.TestCase):
    def test_imagenet_rn50_train_and_independent_evaluate_cpu(self):
        result=run_roundtrip("RN50"); self.assertEqual(result["split"],"test"); self.assertEqual(result["backbone"],"RN50")
    def test_imagenet_vit_train_and_independent_evaluate_cpu(self):
        result=run_roundtrip("ViT-B/16"); self.assertEqual(result["split"],"test"); self.assertEqual(result["backbone"],"ViT-B/16")
    def test_aggregator_rejects_missing_grid(self):
        with tempfile.TemporaryDirectory() as td:
            cmd=[sys.executable,str(ROOT/"scripts/aggregate_results.py"),"--input-root",td,"--output-dir",str(Path(td)/"o"),"--backbones","RN50","--datasets","ImageNet","--shots","1","--seeds","1"]
            result=subprocess.run(cmd,capture_output=True,text=True); self.assertNotEqual(result.returncode,0); self.assertIn("incomplete result grid",result.stderr)

if __name__=="__main__": unittest.main()
