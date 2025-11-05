#!/usr/bin/env python
"""End-to-end DXF → RAG → LLM(JSON) → Guardrails → IFC pipeline.
Offline only. Local model required at ./models/llm/.
"""
import argparse, json, os, re, sys, math
from pathlib import Path
import faiss
import numpy as np
from typing import List, Dict
from dxf_to_ifc import parse_dxf_to_lines, build_nodes, build_members, validate_model, write_ifc, Model, Node, Member, SNAP_TOL_MM, MIN_BEAM_SPAN_MM, MIN_COLUMN_HEIGHT_MM

# Embedding model path (must match rag_build)
MODEL_NAME = "all-MiniLM-L6-v2"
LOCAL_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "embeddings" / MODEL_NAME
KB_INDEX = Path(__file__).resolve().parent.parent / "kb.index"
KB_TEXT = Path(__file__).resolve().parent.parent / "kb_text.json"
LLM_DIR = Path(__file__).resolve().parent.parent / "models" / "llm"
DEFAULT_LLM_FILE = "llama3-8b.Q4_K_M.gguf"  # user can change

QUERY = "classify beams/columns; apply layer rules; ignore negatives; return JSON model with nodes and members"

SCHEMA_HINT = {
    "project": {"id": "string", "units": "mm"},
    "nodes": [{"id": "N0", "x": 0.0, "y": 0.0, "z": 0.0}],
    "members": [{"id": "L0", "role": "beam", "start_node": "N0", "end_node": "N1", "length_mm": 6000.0, "orientation": "horizontal", "level": "Ground", "material": "steel", "confidence": 1.0, "rationale": "geometry+layer"}]
}

SYSTEM_RULES = (
    "Return ONLY JSON. Schema keys: project,nodes,members. "
    "Column: vertical |dz| dominant AND height>=500mm. Beam: planar |dz|≈0 AND span>=500mm. "
    f"Merge endpoints within {SNAP_TOL_MM}mm tolerance. Ignore hatch/dimension patterns. "
    "Do not invent extra keys."
)


def ensure_local_embedding():
    if not LOCAL_MODEL_DIR.exists():
        print(f"ERROR: Missing local embedding model directory {LOCAL_MODEL_DIR}. Preload sentence-transformers/{MODEL_NAME} offline.")
        sys.exit(1)


def load_embeddings_model():
    ensure_local_embedding()
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(LOCAL_MODEL_DIR))


def embed_texts(model, texts: List[str]):
    return model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)


def retrieve_context(model, query: str, top_k: int = 8) -> List[str]:
    if not KB_INDEX.exists() or not KB_TEXT.exists():
        print("ERROR: KB index or text missing. Run rag_build.py first.")
        sys.exit(1)
    docs = json.load(open(KB_TEXT, "r", encoding="utf-8"))
    index = faiss.read_index(str(KB_INDEX))
    q_emb = embed_texts(model, [query])
    D, I = index.search(q_emb, top_k)
    chosen = [docs[i] for i in I[0] if i < len(docs)]
    return chosen


def load_llm(model_path: Path):
    if not model_path.exists():
        print(f"ERROR: LLM model file not found: {model_path}. Place a GGUF (e.g. llama3-8b.Q4_K_M.gguf) under models/llm/.")
        sys.exit(0)  # graceful exit
    from llama_cpp import Llama
    llm = Llama(model_path=str(model_path), n_ctx=4096, logits_all=False, embedding=False)
    return llm


def call_llm(llm, context: str, schema_hint: Dict, lines: List[Dict]) -> str:
    # Provide minimal geometry summary as part of prompt for model to classify
    geom_lines = []
    for ln in lines:
        sx, sy, sz = ln['start']['x'], ln['start']['y'], ln['start']['z']
        ex, ey, ez = ln['end']['x'], ln['end']['y'], ln['end']['z']
        dx, dy, dz = ex - sx, ey - sy, ez - sz
        span = math.sqrt(dx*dx+dy*dy+dz*dz)
        geom_lines.append(f"{ln['id']}: layer={ln['layer']} start=({sx},{sy},{sz}) end=({ex},{ey},{ez}) span_mm={span:.1f} dz={dz:.1f}")
    geom_block = "\n".join(geom_lines)
    prompt = (
        f"SYSTEM:\n{SYSTEM_RULES}\nCONTEXT:\n{context}\nSCHEMA_HINT:\n{json.dumps(schema_hint)}\nLINES:\n{geom_block}\n"\
        "Return JSON ONLY."
    )
    out = llm.create_completion(prompt=prompt, max_tokens=512, temperature=0.2)
    text = out["choices"][0]["text"]
    return text


def extract_json(text: str) -> Dict:
    # Find first balanced {...}
    match = re.search(r"{.*}", text, re.DOTALL)
    if not match:
        return {}
    blob = match.group(0)
    # Truncate after last closing brace to avoid trailing tokens
    # Simple balance check
    depth = 0
    end_idx = 0
    for i,ch in enumerate(blob):
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                end_idx = i+1
                break
    blob = blob[:end_idx]
    try:
        return json.loads(blob)
    except Exception:
        return {}


def merge_deterministic(nodes: List[Node], members: List[Member]) -> Model:
    # Already deterministic; just package
    project = {"id": "deterministic", "units": "mm"}
    return Model(project=project, nodes=nodes, members=members)


def apply_guardrails(model: Model) -> Model:
    filtered = []
    for m in model.members:
        if m.role == 'beam' and m.length_mm < MIN_BEAM_SPAN_MM:
            continue
        if m.role == 'column':
            # find height via length_mm or orientation
            if m.length_mm < MIN_COLUMN_HEIGHT_MM:
                continue
        filtered.append(m)
    model.members = filtered
    return model


def reconstruct_model_with_deterministic_nodes(json_model: Dict, det_nodes: List[Node]) -> Model:
    # Map existing nodes by id for positions if present; else fallback to deterministic
    node_map = {n.id: n for n in det_nodes}
    members = []
    j_members = json_model.get('members', [])
    for jm in j_members:
        sid = jm.get('start_node')
        eid = jm.get('end_node')
        if sid not in node_map or eid not in node_map:
            continue
        length_mm = jm.get('length_mm', 0.0)
        role = jm.get('role', 'beam')
        orientation = jm.get('orientation', 'horizontal')
        rationale = jm.get('rationale', 'llm')
        members.append(Member(id=jm.get('id','M?'), role=role, start_node=sid, end_node=eid,
                              length_mm=length_mm, orientation=orientation, rationale=rationale))
    model = Model(project=json_model.get('project', {'id':'llm','units':'mm'}), nodes=det_nodes, members=members)
    return model


def pipeline(dxf_path: Path, units: str, out_path: Path, llm_file: str):
    # Deterministic base
    lines, project = parse_dxf_to_lines(str(dxf_path), units=units)
    det_nodes = build_nodes(lines)
    det_members = build_members(lines, det_nodes)

    # RAG retrieval
    embed_model = load_embeddings_model()
    ctx_docs = retrieve_context(embed_model, QUERY, top_k=8)
    context = "\n".join(ctx_docs)

    # LLM classification suggestion (will be guarded)
    llm_path = LLM_DIR / llm_file
    llm = load_llm(llm_path)
    raw = call_llm(llm, context, SCHEMA_HINT, lines)
    j = extract_json(raw)

    # Rebuild using deterministic nodes and LLM roles/ids if plausible
    model = reconstruct_model_with_deterministic_nodes(j if j else {}, det_nodes)
    # If LLM gave no members, fallback deterministic
    if not model.members:
        model = Model(project=project, nodes=det_nodes, members=det_members)

    # Recompute lengths deterministically
    node_lookup = {n.id: n for n in model.nodes}
    for m in model.members:
        a = node_lookup[m.start_node]
        b = node_lookup[m.end_node]
        m.length_mm = math.dist((a.x,a.y,a.z),(b.x,b.y,b.z))
        if abs(b.z - a.z) >= max(abs(b.x - a.x), abs(b.y - a.y)):
            m.orientation = 'vertical'
            m.role = 'column' if m.length_mm >= MIN_COLUMN_HEIGHT_MM else m.role
        elif abs(b.z - a.z) < 1e-6:
            m.orientation = 'horizontal'
            m.role = 'beam' if m.length_mm >= MIN_BEAM_SPAN_MM else m.role
        else:
            m.orientation = 'other'

    model = apply_guardrails(model)
    validate_model(model)

    # Write IFC
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    write_ifc(model, str(out_path))

    # Summary
    beam_count = sum(1 for m in model.members if m.role=='beam')
    col_count = sum(1 for m in model.members if m.role=='column')
    print(json.dumps({
        "nodes": len(model.nodes),
        "members": len(model.members),
        "beams": beam_count,
        "columns": col_count,
        "out_ifc": str(out_path)
    }, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dxf_path", help="Input DXF path")
    ap.add_argument("--units", default="mm")
    ap.add_argument("--out", default="out/model.ifc")
    ap.add_argument("--llm_file", default=DEFAULT_LLM_FILE, help="Filename inside models/llm/")
    args = ap.parse_args()
    pipeline(Path(args.dxf_path), args.units, Path(args.out), args.llm_file)

if __name__ == "__main__":
    main()
