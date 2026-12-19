from __future__ import annotations
import importlib.util, json, subprocess, sys, tempfile, unittest
from pathlib import Path
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from local_support_clip.config import DATASETS, SHOTS, SUPPORT_SEEDS
from local_support_clip.manifests import COOP_LAYOUTS, build_dataset_manifest, sample_support_rows
from local_support_clip.projector import extract_native_projector, rn50_attention_pool_preprojection

class RNVisual(nn.Module):
    def __init__(self):
        super().__init__(); self.stem=nn.Linear(2,2); self.attnpool=nn.Module(); self.attnpool.c_proj=nn.Linear(2048,1024)
class RNModel(nn.Module):
    def __init__(self):
        super().__init__(); self.visual=RNVisual(); self.text=nn.Linear(2,2)
class ViTVisual(nn.Module):
    def __init__(self):
        super().__init__(); self.stem=nn.Linear(2,2); self.proj=nn.Parameter(torch.randn(768,512))
class ViTModel(nn.Module):
    def __init__(self):
        super().__init__(); self.visual=ViTVisual(); self.text=nn.Linear(2,2)

def touch(path):
    path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(b"fixture")

def make_dataset_fixtures(root: Path):
    for dataset,layout in COOP_LAYOUTS.items():
        base=root/layout.directory; payload={"train":[],"val":[],"test":[]}
        for label,name in enumerate(("class zero","class one")):
            for split,count in (("train",2),("val",1),("test",1)):
                for index in range(count):
                    rel=f"c{label}/{split}_{index}.jpg"
                    touch(base/layout.image_directory/rel)
                    payload[split].append([rel,label,name])
        (base/layout.split_file).write_text(json.dumps(payload),encoding="utf-8")
    fg=root/"fgvc_aircraft"; (fg/"images").mkdir(parents=True)
    (fg/"variants.txt").write_text("alpha plane\nbeta plane\n",encoding="utf-8")
    for split,count in (("train",2),("val",1),("test",1)):
        lines=[]
        for label,name in enumerate(("alpha plane","beta plane")):
            for index in range(count):
                image_id=f"{split}_{label}_{index}"; touch(fg/"images"/f"{image_id}.jpg"); lines.append(f"{image_id} {name}")
        (fg/f"images_variant_{split}.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    image_root=root/"imagenet"/"images"
    for folder in ("n00000001","n00000002"):
        for split,count in (("train",2),("val",1)):
            for index in range(count): touch(image_root/split/folder/f"{index}.JPEG")
    (image_root.parent / "classnames.txt").write_text("n00000002 goldfish\nn00000001 great white shark\n")

class AcceptanceTests(unittest.TestCase):
    def test_all_eleven_dataset_adapters_and_reproducible_support(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); make_dataset_fixtures(root)
            for dataset in DATASETS:
                rows=build_dataset_manifest(dataset,root)
                self.assertTrue(any(r["split"]=="train" for r in rows),dataset)
                self.assertTrue(any(r["split"]=="test" for r in rows),dataset)
                self.assertEqual(sample_support_rows(rows,1,1),sample_support_rows(rows,1,1))
                self.assertEqual({r["label"] for r in sample_support_rows(rows,1,1)},{0,1})
                train={r["path"] for r in rows if r["split"]=="train"}; test={r["path"] for r in rows if r["split"]=="test"}
                self.assertFalse(train & test,dataset)
    def test_imagenet_coop_names_follow_folders_on_both_splits(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_dataset_fixtures(root)
            rows = build_dataset_manifest("ImageNet", root)
            for split in ("train", "test"):
                self.assertEqual({r["label"]: r["class_name"] for r in rows if r["split"] == split},
                                 {0: "great white shark", 1: "goldfish"})

    def test_imagenet_explicit_names_override_coop(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); make_dataset_fixtures(root); names=root/"names.json"
            names.write_text(json.dumps({"n00000001":"alpha","n00000002":"beta"}))
            rows=build_dataset_manifest("ImageNet",root,class_names=names)
            self.assertEqual(sorted({r["class_name"] for r in rows}),["alpha","beta"])
            csv_path = root / "names.csv"
            csv_path.write_text("folder,class_name\nn00000001,alpha\nn00000002,beta\n")
            self.assertEqual(build_dataset_manifest("ImageNet", root, class_names=csv_path), rows)

    def test_imagenet_missing_names_and_torchvision_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_dataset_fixtures(root)
            (root / "imagenet/classnames.txt").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "classnames.txt"):
                build_dataset_manifest("ImageNet", root)
            torch.save(({"n00000001": ("tench",), "n00000002": ("goldfish",)}, []),
                       root / "imagenet/images/meta.bin")
            rows = build_dataset_manifest("ImageNet", root)
            self.assertEqual({r["class_name"] for r in rows}, {"tench", "goldfish"})

    def test_imagenet_invalid_mappings_fail_before_prompting(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_dataset_fixtures(root)
            path = root / "imagenet/classnames.txt"
            for entry in ("", "n00000002   ", "n00000002 n00000002",
                          "n00000002 fish\nn00000002 bird", "n00000002 fish\nn00000003 dog"):
                with self.subTest(entry=entry):
                    path.write_text("n00000001 shark\n" + entry)
                    with self.assertRaises(ValueError):
                        build_dataset_manifest("ImageNet", root)

    def test_imagenet_legacy_manifest_rejected_before_clip_load(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "legacy.csv"
            path.write_text("split,path,label,class_name\ntrain,a.jpg,0,n01443537\ntest,b.jpg,0,n01443537\n")
            result = subprocess.run(
                [sys.executable, str(ROOT / "tools/prepare_features.py"),
                 "--config", str(ROOT / "configs/rn50.yaml"), "--dataset", "ImageNet",
                 "--manifest", str(path), "--data-root", td, "--output-root", td,
                 "--shots", "1", "--seed", "1", "--device", "cpu"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Rebuild the manifest", result.stderr)

    def test_projector_location_and_full_clip_freeze(self):
        rn=RNModel(); w,b,name=extract_native_projector(rn,"RN50")
        self.assertEqual(name,"visual.attnpool.c_proj.weight"); self.assertEqual(tuple(w.shape),(1024,2048)); self.assertEqual(tuple(b.shape),(1024,))
        self.assertEqual([n for n,p in rn.named_parameters() if p.requires_grad],[])
        vit=ViTModel(); w,b,name=extract_native_projector(vit,"ViT-B/16")
        self.assertEqual(name,"visual.proj"); self.assertEqual(tuple(w.shape),(512,768)); self.assertIsNone(b)
        self.assertEqual([n for n,p in vit.named_parameters() if p.requires_grad],[])
    def test_rn50_preprojector_reconstructs_native_output(self):
        import torch.nn.functional as F
        class Pool(nn.Module):
            def __init__(self):
                super().__init__(); d=8; self.num_heads=2; self.positional_embedding=nn.Parameter(torch.randn(5,d)); self.q_proj=nn.Linear(d,d); self.k_proj=nn.Linear(d,d); self.v_proj=nn.Linear(d,d); self.c_proj=nn.Linear(d,4)
        torch.manual_seed(11); pool=Pool().eval(); spatial=torch.randn(3,8,2,2)
        pre=rn50_attention_pool_preprojection(pool,spatial)
        x=spatial.reshape(3,8,-1).permute(2,0,1); x=torch.cat([x.mean(0,keepdim=True),x])+pool.positional_embedding[:,None,:]
        native,_=F.multi_head_attention_forward(query=x,key=x,value=x,embed_dim_to_check=8,num_heads=2,q_proj_weight=pool.q_proj.weight,k_proj_weight=pool.k_proj.weight,v_proj_weight=pool.v_proj.weight,in_proj_weight=None,in_proj_bias=torch.cat([pool.q_proj.bias,pool.k_proj.bias,pool.v_proj.bias]),bias_k=None,bias_v=None,add_zero_attn=False,dropout_p=0.0,out_proj_weight=pool.c_proj.weight,out_proj_bias=pool.c_proj.bias,use_separate_proj_weight=True,training=False,need_weights=False)
        self.assertTrue(torch.allclose(torch.nn.functional.linear(pre,pool.c_proj.weight,pool.c_proj.bias),native[0],atol=1e-6))
    def test_grid_is_complete_and_has_train_then_evaluate(self):
        spec=importlib.util.spec_from_file_location("run_grid",ROOT/"scripts/run_grid.py"); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        cells=module.enumerate_cells(["configs/rn50.yaml","configs/vit_b16.yaml"],DATASETS,SHOTS,SUPPORT_SEEDS)
        self.assertEqual(len(cells),330); self.assertIn(("configs/rn50.yaml","ImageNet",1,1),cells)
        commands=module.commands_for_cell(*cells[0],"data","out","cpu",0,"both")
        self.assertEqual(len(commands),2); self.assertTrue(commands[0][1].endswith("train.py")); self.assertTrue(commands[1][1].endswith("evaluate.py"))
    def test_all_public_cli_help(self):
        paths=[ROOT/"scripts"/x for x in ("train.py","evaluate.py","run_grid.py","aggregate_results.py")]
        paths += [ROOT/"tools"/x for x in ("build_manifest.py","prepare_features.py","audit_release.py")]
        for path in paths:
            result=subprocess.run([sys.executable,str(path),"--help"],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,f"{path}: {result.stderr}")
    def test_no_empty_formal_entrypoints(self):
        for directory in (ROOT/"scripts",ROOT/"tools",ROOT/"src"):
            for path in directory.rglob("*.py"):
                text=path.read_text(encoding="utf-8")
                self.assertNotIn("NotImplementedError",text,path)
                self.assertNotIn("TODO",text,path); self.assertNotIn("TBD",text,path)

if __name__=="__main__": unittest.main()
