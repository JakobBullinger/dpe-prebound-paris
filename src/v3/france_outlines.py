"""V7 (app): small department outlines for the app's France page.

The app reads only committed files, and data/raw is git-ignored, so the app cannot use the 2.7 MB Etalab outlines
that `python -m src.v3.france_download geo` downloads. This step writes a simplified copy to results/:
- metropolitan France without Corsica (no Enedis data there), the 94 departments of `france_model`;
- `shapely.coverage_simplify` (tolerance 0.01°, about 1 km), which simplifies each shared border once, so neighbouring
  departments keep a common edge (no gaps or overlaps);
- coordinates rounded to 3 decimals (about 100 m); properties `code`, `nom` and a point inside the department
  (`lon`, `lat`, from `shapely.point_on_surface`).

Run:  python -m src.v3.france_outlines [path/to/departements-100m.geojson]
Output: results/france_departments.geojson (about 0.3 MB). Deterministic: same input, same bytes.
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import shapely

from src.config import RAW, RESULTS

SRC = RAW / "france" / "departements-100m.geojson"
OUT = RESULTS / "france_departments.geojson"
TOLERANCE = 0.01  # degrees
DIGITS = 3


def _round(coords):
    if isinstance(coords[0], (int, float)):
        return [round(c, DIGITS) for c in coords]
    return [_round(c) for c in coords]


def build(src: Path = SRC) -> dict:
    g = gpd.read_file(src).to_crs(4326)
    g = g[(g.code.str.len() == 2) & ~g.code.isin(["2A", "2B"])].sort_values("code").reset_index(drop=True)
    assert len(g) == 94, len(g)
    geom = shapely.coverage_simplify(g.geometry.values, TOLERANCE)
    assert shapely.is_valid(geom).all()
    # a point inside each department (not the centroid, which can fall outside), for the app's uncertainty markers
    pts = shapely.point_on_surface(geom)
    feats = [{"type": "Feature",
              "properties": {"code": c, "nom": n, "lon": round(p.x, DIGITS), "lat": round(p.y, DIGITS)},
              "geometry": {**(m := shapely.geometry.mapping(x)), "coordinates": _round(m["coordinates"])}}
             for c, n, x, p in zip(g.code, g.nom, geom, pts)]
    return {"type": "FeatureCollection", "features": feats}


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC
    fc = build(src)
    OUT.write_text(json.dumps(fc, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"france_outlines: {len(fc['features'])} departments -> {OUT.name} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
