"""Extract transparent horizontal KCT marks from the local 2020 guide using PyMuPDF."""
import re
from pathlib import Path

import pymupdf

root = Path(__file__).resolve().parents[1]
with pymupdf.open(root / "data/samples/brand_guidelines/KCT.pdf") as guide:
    paths = re.findall('<path transform=.*?/>', guide[5].get_svg_image())
    mark, = [p for p in paths if '1078.0454,348.057' in p and 'fill="#ffffff"' in p]
for name, color in [("navy", "#1e2842"), ("white", "#ffffff")]:
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="232" height="61" viewBox="847 327 232 61">'
           + mark.replace("#ffffff", color) + "</svg>")
    with pymupdf.open(stream=svg.encode(), filetype="svg") as doc:
        pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(6, 6), alpha=True)
        pix.save(root / f"brands/kct/logos/horizontal_{name}.png")
