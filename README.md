# local-struct-ai

Offline, local-only DXF → IFC conversion augmented by a tiny RAG + local LLM pipeline.
No Docker. No YAML. No cloud calls. Pure Python 3.10+ virtualenv.

## Overview
1. Generate a sample structural DXF (simple frame: 4 columns, 2 beams).
2. Deterministic parser normalizes LINE entities; snaps endpoints (≤5 mm) to nodes; classifies beams vs columns using verticality/planarity + spans.
3. RAG layer: FAISS index over small KB (layer rules, examples, negatives) with local sentence-transformers embeddings (must be pre-downloaded offline into `models/embeddings/all-MiniLM-L6-v2`).
4. Local LLM (`llama-cpp-python`) loads a GGUF model from `./models/llm/` and produces a JSON structural model proposal.
5. Deterministic guardrails override node geometry, recompute lengths, enforce span/height thresholds, then write IFC via `ifcopenshell`.

You must supply a GGUF file manually (offline) e.g.:
```
models/llm/llama3-8b.Q4_K_M.gguf
```
You must also place the sentence-transformers model directory offline at:
```
models/embeddings/all-MiniLM-L6-v2/
```
(Exact files from the original HF model, copied locally without network usage.)

## Quickstart
Linux/macOS:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/gen_sample_dxf.py --out data/simple_cuboid.dxf
python src/rag_build.py
python src/rag_llm_pipeline.py data/simple_cuboid.dxf --out out/cuboid_rag.ifc
python src/test_local.py
```
Windows PowerShell:
```powershell
python -m venv .venv ; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/gen_sample_dxf.py --out data\simple_cuboid.dxf
python src\rag_build.py
python src\rag_llm_pipeline.py data\simple_cuboid.dxf --out out\cuboid_rag.ifc
python src\test_local.py
```

## Files
- `scripts/gen_sample_dxf.py` – creates a minimal DXF sample.
- `kb/` – tiny knowledge base (rules, examples, negatives).
- `src/dxf_to_ifc.py` – deterministic geometry + IFC writer.
- `src/rag_build.py` – builds FAISS index from KB docs.
- `src/rag_llm_pipeline.py` – orchestrates DXF → IFC using RAG + LLM.
- `src/test_local.py` – smoke test (graceful if model missing).

## Deterministic Rules
- Node snapping tolerance: 5 mm.
- Beam: planar (|dz|≈0) and span ≥ 500 mm.
- Column: vertical (|dz| dominant) and height ≥ 500 mm.
- Layer hints override geometry (`S-COL` → column, `S-BEAM` → beam).
- Ignore negative patterns (e.g. DIM, HATCH) conceptually.

## Offline Requirement
No internet calls are made; ensure both the GGUF LLM and sentence-transformers embedding model are locally present. If missing, scripts exit with helpful messages.

## Output
Pipeline prints a JSON summary with counts (nodes, members, beams, columns) and IFC path.

## RUN ME (Minimal Expected Output)
Commands (Linux/macOS):
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/gen_sample_dxf.py --out data/simple_cuboid.dxf
python src/rag_build.py  # prints: Indexed X KB documents → kb.index & kb_text.json
python src/rag_llm_pipeline.py data/simple_cuboid.dxf --out out/cuboid_rag.ifc
```
Example tail output:
```json
{
  "nodes": 8,
  "members": 6,
  "beams": 2,
  "columns": 4,

## Step-by-Step (Ultra Detailed, Line by Line)
Follow EVERY step exactly. All actions are offline.

### 1. Check Python Version
```bash
python --version
```
Expected: Python 3.10+.

### 2. Create & Enter Project (if you cloned already, skip)
```bash
mkdir local-struct-ai
cd local-struct-ai
```
On Windows PowerShell same commands work.

### 3. Create Virtual Environment
Linux/macOS:
```bash
python -m venv .venv
```
Windows PowerShell:
```powershell
python -m venv .venv
```

### 4. Activate Virtual Environment
Linux/macOS:
```bash
source .venv/bin/activate
```
Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```
Prompt should now show `(venv)` or similar.

### 5. (Optional) Upgrade pip
```bash
python -m pip install --upgrade pip
```

### 6. Install Dependencies (Offline)
Ensure `requirements.txt` exists (it does in repo root) then:
```bash
pip install -r requirements.txt
```
If a package tries to download model weights (e.g. sentence-transformers), CANCEL and make sure you have the model folder locally (next steps).

### 7. Place Embedding Model Offline
You need local directory: `models/embeddings/all-MiniLM-L6-v2/` containing files like `config.json`, `modules.json`, `pytorch_model.bin`, `tokenizer.json`, etc.
Copy it manually (USB / internal share) – DO NOT run any download scripts.
Verify:
```bash
ls models/embeddings/all-MiniLM-L6-v2
```
Windows:
```powershell
Get-ChildItem models/embeddings/all-MiniLM-L6-v2
```
If listing shows multiple files (≥5), you're good.

### 8. Place LLM GGUF Model
Copy a GGUF file (e.g. `llama3-8b.Q4_K_M.gguf`) into `models/llm/`.
Verify:
```bash
ls models/llm/*.gguf
```
PowerShell:
```powershell
Get-ChildItem models/llm/*.gguf
```
You should see exactly one (or more) `.gguf` file.

### 9. Generate Sample DXF
```bash
python scripts/gen_sample_dxf.py --out data/simple_cuboid.dxf
```
Expected output line: `Generated sample DXF at data/simple_cuboid.dxf`
Verify file size (> 1 KB):
```bash
ls -l data/simple_cuboid.dxf
```
PowerShell:
```powershell
Get-Item data\simple_cuboid.dxf | Format-List Length,FullName
```

### 10. Build RAG Index
```bash
python src/rag_build.py
```
Expected: `Indexed X KB documents → kb.index & kb_text.json` (X ~ 13)
Verify artifacts:
```bash
ls kb.index kb_text.json
```
PowerShell:
```powershell
Get-Item kb.index, kb_text.json
```

### 11. Run End-to-End Pipeline
```bash
python src/rag_llm_pipeline.py data/simple_cuboid.dxf --out out/cuboid_rag.ifc
```
Tail expected JSON:
```json
{
  "nodes": 8,
  "members": 6,
  "beams": 2,
  "columns": 4,
  "out_ifc": "out/cuboid_rag.ifc"
}
```
Verify IFC file:
```bash
ls -l out/cuboid_rag.ifc
```
PowerShell:
```powershell
Get-Item out\cuboid_rag.ifc | Format-List Length,FullName
```

### 12. Run Smoke Test
```bash
python src/test_local.py
```
Expected success: `✅ Smoke test passed: IFC generated with members.`
If missing GGUF you'll instead see guidance plus `✅ Basic environment prepared (DXF generated).`

### 13. Change LLM File (Optional)
```bash
python src/rag_llm_pipeline.py data/simple_cuboid.dxf --llm_file your_model.gguf --out out/your_model.ifc
```

### 14. Troubleshooting Quick Reference
- Missing embedding model: `rag_build.py` exits with message → ensure folder exists.
- Missing GGUF: pipeline exits early; copy file then retry.
- Zero members: ensure layers are exactly `S-COL` / `S-BEAM` in generated DXF.
- IFC too small (<1 KB): rerun pipeline; ensure write permissions to `out/`.
- Unexpected downloads: abort process; confirm all models copied manually.

### 15. Clean & Re-run (Idempotent)
You can delete generated artifacts and re-run safely:
```bash
rm -f kb.index kb_text.json out/cuboid_rag.ifc data/simple_cuboid.dxf
python scripts/gen_sample_dxf.py --out data/simple_cuboid.dxf
python src/rag_build.py
python src/rag_llm_pipeline.py data/simple_cuboid.dxf --out out/cuboid_rag.ifc
```
PowerShell:
```powershell
Remove-Item kb.index,kb_text.json,out\cuboid_rag.ifc,data\simple_cuboid.dxf -ErrorAction SilentlyContinue
python scripts/gen_sample_dxf.py --out data\simple_cuboid.dxf
python src\rag_build.py
python src\rag_llm_pipeline.py data\simple_cuboid.dxf --out out\cuboid_rag.ifc
```

  "out_ifc": "out/cuboid_rag.ifc"
}
```
Then smoke test:
```bash
python src/test_local.py
```
Expected: `✅ Smoke test passed: IFC generated with members.`

If GGUF missing: test prints guidance and still creates DXF.

## Changing LLM File
Provide different filename using `--llm_file`:
```bash
python src/rag_llm_pipeline.py data/simple_cuboid.dxf --llm_file custom.gguf --out out/custom.ifc
```

## License
Intended for local experimentation. Ensure compliance with model licenses when adding GGUF.
