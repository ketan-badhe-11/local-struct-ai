#!/usr/bin/env python
"""Generate a tiny structural frame DXF: 4 columns and 2 beams.
Columns: height 3000 mm, on layer S-COL
Beams: span 6000 mm, on layer S-BEAM connecting column tops.
Units: millimeters.
"""
import argparse
import os
import ezdxf

COL_LAYER = "S-COL"
BEAM_LAYER = "S-BEAM"

# Column base coordinates (rectangle 6000 x 3000 footprint)
# We'll place columns at (0,0), (6000,0), (0,3000), (6000,3000)
COL_POS = [(0,0),(6000,0),(0,3000),(6000,3000)]
HEIGHT = 3000  # mm

# Beams: two beams along X direction at Y=0 and Y=3000 connecting top of columns
# From (0,0,HEIGHT) to (6000,0,HEIGHT) and (0,3000,HEIGHT) to (6000,3000,HEIGHT)

def build_dxf(path: str):
    doc = ezdxf.new(dxfversion="R2010")
    msp = doc.modelspace()
    # Ensure layers exist
    if COL_LAYER not in doc.layers:
        doc.layers.new(name=COL_LAYER)
    if BEAM_LAYER not in doc.layers:
        doc.layers.new(name=BEAM_LAYER)

    # Columns as vertical LINE entities
    col_id = 0
    for (x,y) in COL_POS:
        msp.add_line((x, y, 0), (x, y, HEIGHT), dxfattribs={"layer": COL_LAYER})
        col_id += 1

    # Beams as horizontal LINE entities
    msp.add_line((0, 0, HEIGHT), (6000, 0, HEIGHT), dxfattribs={"layer": BEAM_LAYER})
    msp.add_line((0, 3000, HEIGHT), (6000, 3000, HEIGHT), dxfattribs={"layer": BEAM_LAYER})

    doc.saveas(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output DXF path e.g. data/simple_cuboid.dxf")
    args = ap.parse_args()
    out_dir = os.path.dirname(args.out)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    build_dxf(args.out)
    print(f"Generated sample DXF at {args.out}")

if __name__ == "__main__":
    main()
