import sys, json, base64, io, hashlib
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / 'scripts'))
import app as a
from PIL import Image, ImageDraw
import numpy as np
a.MODEL, a.I2C = a.load_model(root / 'models/final.pt', 'cuda')
ds = root / 'data/synthetic_val'
rows = []

def uri(im):
    b = io.BytesIO()
    im.save(b, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()
for i, line in enumerate((ds / 'labels.jsonl').read_text(encoding='utf8').splitlines()[60:120]):
    rec = json.loads(line)
    im = Image.open(ds / 'images' / rec['image']).convert('L')
    for k in range(3):
        photo = im.copy()
        if k:
            dx, dy = (70 + i % 31, 45 + i % 23)
            photo = Image.new('L', (im.width + 2 * dx, 64 + 2 * dy), 255)
            photo.paste(im, (dx, dy))
        if k == 2:
            x = 10 if i % 2 else photo.width - 16
            ImageDraw.Draw(photo).ellipse((x, 12, x + 4, 16), fill=20)
        old, new = [f(photo) for f in [a.preprocess_photo_legacy, a.preprocess_photo]]
        p, q = [a.predict_from_array(z)[0] for z in (old, new)]
        rows.append(dict(i=i, k=k, image=rec['image'], truth=rec['text'], old=p, new=q, photo=uri(photo), before=uri(Image.fromarray(old)), after=uri(Image.fromarray(new))))
    if i % 10 == 9:
        print(i + 1, flush=True)
for k in range(3):
    g = [r for r in rows if r['k'] == k]
    print(k, [(t, sum((r[t] == r['truth'] for r in g))) for t in ['old', 'new']])
Path('pairs.json').write_text(json.dumps(rows, ensure_ascii=False), encoding='utf8')
with a.app.test_client() as c:
    for im in [Image.new('L', (300, 100), 255), photo]:
        d = c.post('/api/predict', json=dict(image=uri(im), mode='photo')).json
        print(d['ok'], d.get('width'), bool(d.get('input_png')))
