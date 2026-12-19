#!/usr/bin/env python3
from __future__ import annotations
import argparse, sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))
from local_support_clip.config import DATASETS
from local_support_clip.manifests import build_dataset_manifest, write_manifest

def main() -> int:
    p=argparse.ArgumentParser(description="Build a portable manifest from a standard dataset directory.")
    p.add_argument("--dataset",required=True,choices=DATASETS)
    p.add_argument("--data-root",required=True); p.add_argument("--output",required=True)
    p.add_argument("--split-file",help="Optional CoOp split JSON override")
    p.add_argument("--class-names",help="Override ImageNet names with CoOp TXT, JSON, or CSV (folder,class_name)")
    p.add_argument("--skip-file-check",action="store_true")
    a=p.parse_args()
    rows=build_dataset_manifest(a.dataset,a.data_root,split_file=a.split_file,
                                class_names=a.class_names,check_files=not a.skip_file_check)
    write_manifest(rows,a.output)
    print(f"{a.output}: {len(rows)} rows")
    return 0
if __name__=="__main__": raise SystemExit(main())
