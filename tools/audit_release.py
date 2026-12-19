#!/usr/bin/env python3
from __future__ import annotations
import argparse, os, re, sys
from pathlib import Path

TEXT_SUFFIXES={".py",".sh",".yaml",".yml",".json",".toml",".md",".txt",".csv",".ini",".cfg"}
EXCLUDED={"__pycache__",".pytest_cache",".mypy_cache",".git",".DS_Store"}
ABSOLUTE=[re.compile(x) for x in [r"/home/",r"/Users/",r"/mnt/",r"(?<![A-Za-z0-9_])/data/"]]
SECRET=[re.compile(x,re.I) for x in [r"api[_-]?key\s*[:=]\s*['\"][^'\"]+",r"secret\s*[:=]\s*['\"][^'\"]+",r"password\s*[:=]\s*['\"][^'\"]+",r"private[_-]?key\s*[:=]"]]
IDENTITY=[re.compile(x,re.I) for x in [r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",r"https?://[^\s)]+/(?:users?|people|~)[^\s)]*"]]

def scan(root: Path, max_bytes: int):
    issues=[]; count=0
    for path in sorted(root.rglob("*")):
        rel=path.relative_to(root)
        if rel.parts[0] == ".git": continue
        if any(part in EXCLUDED for part in rel.parts): issues.append((str(rel),"excluded artifact")); continue
        if path.is_symlink(): issues.append((str(rel),"symlink")); continue
        if not path.is_file(): continue
        count+=1
        if path.stat().st_size>max_bytes: issues.append((str(rel),f"large file {path.stat().st_size} bytes"))
        if path.suffix.lower() not in TEXT_SUFFIXES: continue
        text=path.read_text(encoding="utf-8",errors="replace")
        if path.name != "audit_release.py":
            for pattern in ABSOLUTE:
                if pattern.search(text): issues.append((str(rel),f"absolute path: {pattern.pattern}"))
            for pattern in SECRET:
                if pattern.search(text): issues.append((str(rel),"possible secret assignment"))
            for pattern in IDENTITY:
                if pattern.search(text): issues.append((str(rel),"possible identity information"))
    return count,issues

def main():
    p=argparse.ArgumentParser(description="Scan release files for personal identifiers, paths, secrets, symlinks, and size.")
    p.add_argument("--root",default=str(Path(__file__).resolve().parents[1])); p.add_argument("--max-bytes",type=int,default=5_000_000)
    a=p.parse_args(); count,issues=scan(Path(a.root),a.max_bytes)
    print(f"scanned_files={count}")
    for path,reason in issues: print(f"FAIL {path}: {reason}")
    return 1 if issues else 0
if __name__=="__main__": raise SystemExit(main())
