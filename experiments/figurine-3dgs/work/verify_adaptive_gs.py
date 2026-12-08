import argparse
import re, json, base64, io
from pathlib import Path
from PIL import Image
parser = argparse.ArgumentParser()
parser.add_argument("--min-gaussians", type=int, default=20001)
minimum = parser.parse_args().min_gaussians
if minimum < 1:
    parser.error("--min-gaussians must be positive")
out=Path('outputs')
html=(out/'figurine-3dgs-adaptive-viewer.html').read_text(encoding='utf-8')
frames=json.loads(re.search(r'<script type="application/json" id="frames">(.*?)</script>',html,re.S)[1])
assert [len(f) for f in frames]==[96,96]
for row in frames:
    for i in range(96):
        with Image.open(io.BytesIO(base64.b64decode(row[i],validate=True))) as image:
            assert image.size==(800,800)
            image.verify()
js=re.search(r'<script>(.*?)</script>',html,re.S)[1]
Path('work/gs_adaptive_view.js').write_text(js,encoding='utf-8')
with (out/'figurine-3dgs-adaptive.ply').open('rb') as f:
    headers=[]
    while len(headers)<60:
        line=f.readline()
        if line.strip()==b'end_header':break
        headers.append(line)
    count=int(next(line.split()[2] for line in headers if line.startswith(b'element vertex')))
    assert len(f.read())==count*41*4
    assert count >= minimum, f'Expected at least {minimum} Gaussians, found {count}'
print('verified',count,'Gaussians;',sum(map(len,frames)),'valid frames')



