import tarfile, sys, hashlib, json, random, re, io, collections, gzip
from pathlib import Path
from PIL import Image
R = Path(sys.argv[1])
base = Path('ChiSig_data')
base.mkdir(exist_ok=True)
ims = base / 'images'
ims.mkdir(exist_ok=True)
archive = Path(sys.argv[2])
if hashlib.sha256(archive.read_bytes()).hexdigest() != 'a2a095bcefb47ff29c652ddcb57b701a2e1ff2ebeaef4c8fe43c763b167a599d':
    raise ValueError('请核对 ChiSig.tar.gz 的来源和版本')
with gzip.open(archive) as f:
    while f.read(1 << 20):
        pass
allrows = []
seen = {}
with tarfile.open(archive, 'r|gz') as t:
    for x in t:
        if not x.isfile():
            continue
        fn = Path(x.name).name
        m = re.fullmatch('([一-鿿]+)-(\\d+)-(\\d+)\\.jpg', fn, re.I)
        if not m:
            print('skip', ascii(fn))
            continue
        name, w, num = m.groups()
        raw = t.extractfile(x).read()
        im = Image.open(io.BytesIO(raw)).convert('L')
        digest = hashlib.sha256(im.tobytes()).hexdigest()
        if digest in seen:
            print('duplicate', ascii(fn))
            continue
        seen[digest] = fn
        (ims / fn).write_bytes(raw)
        allrows.append(dict(image=fn, text=name, file_id=int(w), sha256=digest, width=im.width, height=im.height))
names = sorted(set((r['text'] for r in allrows)))
used = {json.loads(l)['text'] for ds in ['synthetic', 'synthetic_val'] for l in (R / 'data' / ds / 'labels.jsonl').read_text(encoding='utf8').splitlines()}
free = sorted(set(names) - used)
random.Random(42).shuffle(free)
print(len(allrows), len(names), 'overlap', len(names) - len(free), collections.Counter(map(len, names)))
splits = {'test': set(free[:100]), 'val': set(free[100:150]), 'train': set(names) - set(free[:150])}
for k, g in splits.items():
    rr = sorted([r for r in allrows if r['text'] in g], key=lambda r: r['image'])
    print(k, len(g), len(rr))
    (base / (k + '.jsonl')).write_text(''.join((json.dumps(r, ensure_ascii=False) + '\n' for r in rr)), encoding='utf8')
print(hashlib.sha256(archive.read_bytes()).hexdigest())
