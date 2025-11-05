"""Core deterministic DXF -> IFC conversion utilities.

Responsibilities:
- Parse DXF to normalized line records.
- Snap endpoints within tolerance to create nodes.
- Classify members (beam vs column) via geometry + layer hints.
- Provide dataclasses: Node, Member, Model.
- Validate model structure.
- Write IFC file using ifcopenshell.

No network calls; pure local logic.
"""
from __future__ import annotations
import math
import os
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
import ezdxf
import ifcopenshell
import ifcopenshell.util.element

SNAP_TOL_MM = 5.0
MIN_BEAM_SPAN_MM = 500.0
MIN_COLUMN_HEIGHT_MM = 500.0

@dataclass
class Node:
    id: str
    x: float
    y: float
    z: float

@dataclass
class Member:
    id: str
    role: str  # 'beam' or 'column'
    start_node: str
    end_node: str
    length_mm: float
    orientation: str  # 'vertical' or 'horizontal' or 'other'
    level: str = "Ground"
    profile: Dict = field(default_factory=lambda: {"type": "IfcRectangleProfileDef", "width_mm": 200, "depth_mm": 200})
    material: str = "steel"
    confidence: float = 1.0
    rationale: str = "geometry+layer"

@dataclass
class Model:
    project: Dict
    nodes: List[Node]
    members: List[Member]

# ---------------- Parsing -----------------

def parse_dxf_to_lines(dxf_path: str, units: str = "mm") -> Tuple[List[Dict], Dict]:
    doc = ezdxf.readfile(dxf_path)
    msp = doc.modelspace()
    lines = []
    i = 0
    for e in msp:
        if e.dxftype() == "LINE":
            start = e.dxf.start
            end = e.dxf.end
            layer = e.dxf.layer
            lines.append({
                "id": f"L{i}",
                "layer": layer,
                "start": {"x": start[0], "y": start[1], "z": start[2]},
                "end": {"x": end[0], "y": end[1], "z": end[2]},
            })
            i += 1
    project_meta = {"id": os.path.splitext(os.path.basename(dxf_path))[0], "units": units}
    return lines, project_meta

# ------------- Node snapping ----------------

def _snap_key(pt: Tuple[float, float, float]) -> Tuple[float, float, float]:
    # Quantize by tolerance to merge nearby points
    return (round(pt[0] / SNAP_TOL_MM), round(pt[1] / SNAP_TOL_MM), round(pt[2] / SNAP_TOL_MM))


def build_nodes(lines: List[Dict]) -> List[Node]:
    buckets = {}
    for ln in lines:
        for tag in ("start", "end"):
            p = ln[tag]
            key = _snap_key((p["x"], p["y"], p["z"]))
            if key not in buckets:
                buckets[key] = []
            buckets[key].append(p)
    nodes = []
    idx = 0
    for key, pts in buckets.items():
        # Average coordinates for merged node
        x = sum(p["x"] for p in pts) / len(pts)
        y = sum(p["y"] for p in pts) / len(pts)
        z = sum(p["z"] for p in pts) / len(pts)
        nodes.append(Node(id=f"N{idx}", x=x, y=y, z=z))
        idx += 1
    return nodes


def _find_node_id(nodes: List[Node], pt: Dict) -> str:
    # Find snapped node by nearest within tolerance
    best = None
    best_d = 1e9
    for n in nodes:
        d = math.dist((n.x, n.y, n.z), (pt["x"], pt["y"], pt["z"]))
        if d < best_d and d <= SNAP_TOL_MM:
            best_d = d
            best = n
    if not best:
        raise ValueError("Point not snapped to any node")
    return best.id

# ------------- Classification ----------------

def classify_member(line: Dict) -> Tuple[str, str, float, str]:
    sx, sy, sz = line["start"]["x"], line["start"]["y"], line["start"]["z"]
    ex, ey, ez = line["end"]["x"], line["end"]["y"], line["end"]["z"]
    dx, dy, dz = ex - sx, ey - sy, ez - sz
    span = math.sqrt(dx*dx + dy*dy + dz*dz)
    vertical = abs(dz) >= max(abs(dx), abs(dy))
    planar = abs(dz) < 1e-6
    role = "beam"
    orientation = "horizontal"
    if vertical and abs(dz) >= MIN_COLUMN_HEIGHT_MM:
        role = "column"
        orientation = "vertical"
    elif planar and span >= MIN_BEAM_SPAN_MM:
        role = "beam"
        orientation = "horizontal"
    else:
        orientation = "other"
    # Layer reinforcement
    layer = line["layer"].upper()
    if "COL" in layer:
        role = "column"
        orientation = "vertical"
    if "BEAM" in layer:
        role = "beam"
        orientation = "horizontal"
    return role, orientation, span, f"layer={layer};vertical={vertical};planar={planar};span={span:.1f}";


def build_members(lines: List[Dict], nodes: List[Node]) -> List[Member]:
    members = []
    for ln in lines:
        role, orientation, span, rationale = classify_member(ln)
        start_id = _find_node_id(nodes, ln["start"])
        end_id = _find_node_id(nodes, ln["end"])
        members.append(Member(id=ln["id"], role=role, start_node=start_id, end_node=end_id,
                              length_mm=span, orientation=orientation, rationale=rationale))
    return members

# ------------- Validation ----------------

def validate_model(model: Model) -> None:
    node_ids = {n.id for n in model.nodes}
    for m in model.members:
        assert m.start_node in node_ids, f"Missing start_node {m.start_node}"
        assert m.end_node in node_ids, f"Missing end_node {m.end_node}"
        assert m.length_mm > 0.0, "Non-positive length"
        assert m.role in {"beam", "column"}, f"Unknown role {m.role}"

# ------------- IFC Writing ----------------

def write_ifc(model: Model, ifc_path: str) -> None:
    ifc = ifcopenshell.file(schema="IFC4")
    # Units context
    project = ifc.create_entity("IfcProject", GlobalId=ifcopenshell.guid.new(), Name=model.project["id"])
    context = ifc.create_entity("IfcGeometricRepresentationContext", ContextType="Model", CoordinateSpaceDimension=3, Precision=1e-5, WorldCoordinateSystem=ifc.create_entity("IfcAxis2Placement3D"))
    owner_history = None
    site = ifc.create_entity("IfcSite", GlobalId=ifcopenshell.guid.new(), Name="Site")
    building = ifc.create_entity("IfcBuilding", GlobalId=ifcopenshell.guid.new(), Name="Building")
    storey = ifc.create_entity("IfcBuildingStorey", GlobalId=ifcopenshell.guid.new(), Name="Ground", Elevation=0.0)

    ifc.create_entity("IfcRelAggregates", GlobalId=ifcopenshell.guid.new(), RelatingObject=project, RelatedObjects=[site])
    ifc.create_entity("IfcRelAggregates", GlobalId=ifcopenshell.guid.new(), RelatingObject=site, RelatedObjects=[building])
    ifc.create_entity("IfcRelAggregates", GlobalId=ifcopenshell.guid.new(), RelatingObject=building, RelatedObjects=[storey])

    # Material
    mat = ifc.create_entity("IfcMaterial", Name="Steel")

    # Create beams/columns
    for m in model.members:
        profile = ifc.create_entity("IfcRectangleProfileDef", ProfileType="AREA", XDim=m.profile["width_mm"], YDim=m.profile["depth_mm"], Position=ifc.create_entity("IfcAxis2Placement2D"))
        axis_plc = ifc.create_entity("IfcAxis2Placement3D", Location=ifc.create_entity("IfcCartesianPoint", Coordinates=[0.0,0.0,0.0]))
        dir_z = ifc.create_entity("IfcDirection", DirectionRatios=[0.0,0.0,1.0])
        body_dir = ifc.create_entity("IfcDirection", DirectionRatios=[1.0,0.0,0.0])
        if m.orientation == "vertical":
            extrude_dir = dir_z
            depth = m.length_mm
        else:
            # horizontal: extrude along X for simplicity
            extrude_dir = body_dir
            depth = m.length_mm
        solid = ifc.create_entity("IfcExtrudedAreaSolid", SweptArea=profile, Position=axis_plc, ExtrudedDirection=extrude_dir, Depth=depth)
        shape = ifc.create_entity("IfcShapeRepresentation", ContextOfItems=context, RepresentationIdentifier="Body", RepresentationType="SweptSolid", Items=[solid])
        prod_shape = ifc.create_entity("IfcProductDefinitionShape", Representations=[shape])
        cls = "IfcBeam" if m.role == "beam" else "IfcColumn"
        elem = ifc.create_entity(cls, GlobalId=ifcopenshell.guid.new(), Name=m.id, ObjectPlacement=ifc.create_entity("IfcLocalPlacement", RelativePlacement=axis_plc), Representation=prod_shape)
        ifc.create_entity("IfcRelContainedInSpatialStructure", GlobalId=ifcopenshell.guid.new(), RelatingStructure=storey, RelatedElements=[elem])
        ifc.create_entity("IfcRelAssociatesMaterial", GlobalId=ifcopenshell.guid.new(), RelatingMaterial=mat, RelatedObjects=[elem])

    ifc.write(ifc_path)

# ------------- Convenience end-to-end -------------

def build_model_from_dxf(dxf_path: str) -> Model:
    lines, project = parse_dxf_to_lines(dxf_path)
    nodes = build_nodes(lines)
    members = build_members(lines, nodes)
    model = Model(project=project, nodes=nodes, members=members)
    validate_model(model)
    return model

__all__ = [
    "parse_dxf_to_lines",
    "build_nodes",
    "build_members",
    "build_model_from_dxf",
    "validate_model",
    "write_ifc",
    "Node",
    "Member",
    "Model",
]
