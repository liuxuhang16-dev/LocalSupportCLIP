#!/usr/bin/env python3
from __future__ import annotations
import argparse, itertools, shlex, subprocess, sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))
from local_support_clip.config import DATASETS, SHOTS, SUPPORT_SEEDS

def csv_values(value: str, cast=str):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]

def enumerate_cells(configs, datasets, shots, seeds):
    return list(itertools.product(configs, datasets, shots, seeds))

def commands_for_cell(config, dataset, shot, seed, data_root, output_root, device, num_workers, stage):
    tag=Path(config).stem
    output=Path(output_root)/tag/dataset/f"{shot}shot"/f"seed{seed}"
    common=["--config",config,"--dataset",dataset,"--data-root",data_root,"--shots",str(shot),
            "--seed",str(seed),"--output-dir",str(output),"--device",device,"--num-workers",str(num_workers)]
    commands=[]
    if stage in {"train","both"}:
        commands.append([sys.executable,str(PACKAGE_ROOT/"scripts"/"train.py"),*common])
    if stage in {"evaluate","both"}:
        commands.append([sys.executable,str(PACKAGE_ROOT/"scripts"/"evaluate.py"),
                         "--checkpoint",str(output/"checkpoint_final.pt"),*common])
    return commands

def main() -> int:
    p=argparse.ArgumentParser(description="Run a selectable train/evaluate experiment grid.")
    p.add_argument("--configs",default="configs/rn50.yaml,configs/vit_b16.yaml")
    p.add_argument("--datasets",default=",".join(DATASETS)); p.add_argument("--shots",default=",".join(map(str,SHOTS)))
    p.add_argument("--seeds",default=",".join(map(str,SUPPORT_SEEDS))); p.add_argument("--stage",choices=["train","evaluate","both"],default="both")
    p.add_argument("--data-root",required=True); p.add_argument("--output-root",required=True)
    p.add_argument("--device",default="cuda:0"); p.add_argument("--num-workers",default=4,type=int); p.add_argument("--dry-run",action="store_true")
    a=p.parse_args(); configs=csv_values(a.configs); datasets=csv_values(a.datasets); shots=csv_values(a.shots,int); seeds=csv_values(a.seeds,int)
    failures=[]
    for cell in enumerate_cells(configs,datasets,shots,seeds):
        for command in commands_for_cell(*cell,a.data_root,a.output_root,a.device,a.num_workers,a.stage):
            print(shlex.join(command),flush=True)
            if a.dry_run: continue
            result=subprocess.run(command,cwd=PACKAGE_ROOT)
            if result.returncode:
                failures.append({"cell":cell,"command":command,"returncode":result.returncode})
    if failures:
        print(f"failed grid commands: {len(failures)}",file=sys.stderr)
        return 1
    return 0
if __name__=="__main__": raise SystemExit(main())
