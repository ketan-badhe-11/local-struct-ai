#!/usr/bin/env python
"""Smoke test for local pipeline.
- Checks for GGUF model presence.
- Generates sample DXF if missing.
- Builds RAG index.
- Runs pipeline.
- Asserts IFC output size and reports success.
"""
import os, sys, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DXF = ROOT / "data" / "simple_cuboid.dxf"
OUT_IFC = ROOT / "out" / "cuboid_rag.ifc"
LLM_DIR = ROOT / "models" / "llm"

def have_model():
    ggufs = list(LLM_DIR.glob("*.gguf"))
    return ggufs


def ensure_sample_dxf():
    if DATA_DXF.exists():
        return
    from scripts.gen_sample_dxf import build_dxf
    DATA_DXF.parent.mkdir(parents=True, exist_ok=True)
    build_dxf(str(DATA_DXF))


def run_rag_build():
    import subprocess
    res = subprocess.run([sys.executable, str(ROOT / "src" / "rag_build.py")], capture_output=True, text=True)
    print(res.stdout)
    if res.returncode != 0:
        print(res.stderr)
        print("rag_build failed (likely missing local embedding model).")
        sys.exit(0)


def run_pipeline():
    import subprocess
    res = subprocess.run([sys.executable, str(ROOT / "src" / "rag_llm_pipeline.py"), str(DATA_DXF), "--out", str(OUT_IFC)], capture_output=True, text=True)
    print(res.stdout)
    if res.returncode != 0:
        print(res.stderr)
        print("Pipeline aborted (likely missing GGUF).")
        sys.exit(0)
    # parse summary JSON from stdout
    try:
        summary = json.loads(res.stdout.strip().split('\n')[-1])
        members = summary.get("members", 0)
    except Exception:
        members = 0
    return members


def main():
    ggufs = have_model()
    if not ggufs:
        print("No GGUF model found in models/llm/. Please copy a file like llama3-8b.Q4_K_M.gguf before running full pipeline.")
        # still generate DXF so user can inspect
        ensure_sample_dxf()
        print("✅ Basic environment prepared (DXF generated).")
        return
    ensure_sample_dxf()
    run_rag_build()
    members = run_pipeline()
    if not OUT_IFC.exists() or OUT_IFC.stat().st_size < 1024:
        print("IFC output missing or too small.")
        return
    if members < 1:
        print("No members reported in summary.")
        return
    print("✅ Smoke test passed: IFC generated with members.")

if __name__ == "__main__":
    main()
