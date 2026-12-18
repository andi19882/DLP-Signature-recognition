import sys, random, json, io, math
from pathlib import Path
R = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(R / 'scripts'))
import model as M, data_utils as du, torch, numpy as np
from PIL import Image
from train import compute_metrics
from torch.nn import functional as F
base = Path('ChiSig_data')
ck = torch.load(R / 'models/final.pt', map_location='cpu', weights_only=True)
v = ck['vocab']
inv = {i: c for c, i in v.items()}
torch.manual_seed(42)
torch.set_num_threads(3)
model = M.CNNTransformer(len(v)).cuda()

def item(im, t, key):
    a = du.normalize_image(du.preprocess_image(im))
    return (a, du.encode_text(t, v), t, key)

def load(split):
    rs = [json.loads(l) for l in (base / (split + '.jsonl')).read_text(encoding='utf8').splitlines()]
    print(split, len(rs), 'OOV samples', sum((bool(set(r['text']) - v.keys()) for r in rs)))
    return sorted([item(Image.open(base / 'images' / r['image']), r['text'], r['image']) for r in rs], key=lambda z: z[0].shape[1])

def batches(rs, n):
    return [rs[i:i + n] for i in range(0, len(rs), n)]

def batch(g):
    x, y, t = du.collate_ocr([r[:3] for r in g])
    return (x.cuda(), y.cuda())

@torch.inference_mode()
def evaluate(rs, label):
    model.eval()
    o = []
    for g in batches(rs, 32):
        ids = model.greedy_decode(batch(g)[0], max_len=8).tolist()
        for r, seq in zip(g, ids):
            p = ''.join((inv[i] if i != 3 else '□' for i in seq if i not in (0, 1, 2)))
            o.append(dict(image=r[3], text=r[2], pred=p))
    cer, acc = compute_metrics([x['pred'] for x in o], [x['text'] for x in o])
    score = dict(n=len(o), hits=sum((x['text'] == x['pred'] for x in o)), cer=cer, acc=acc)
    print(label, score, flush=True)
    (base / (label + '.json')).write_text(json.dumps(dict(metrics=score, rows=o), ensure_ascii=False), encoding='utf8')
    return score
val = load('val')
test = load('test')
model.load_state_dict(ck['model'])
evaluate(val, 'E5_val')
evaluate(test, 'E5_test')
tr = load('train')
for tag in ['E6', 'E7']:
    torch.manual_seed(42)
    rng = random.Random(42)
    model.load_state_dict(ck['model'])
    opt = torch.optim.AdamW(model.parameters(), lr=5e-05, weight_decay=0.0001)
    data = tr.copy()
    if tag == 'E7':
        import pyarrow.parquet as pq
        ds = R / 'data/synthetic'
        names = {r[2] for r in test + val}
        records = [json.loads(l) for l in (ds / 'labels.jsonl').read_text(encoding='utf8').splitlines()]
        for rec in rng.sample(records, 1200):
            assert rec['text'] not in names
            data.append(item(Image.open(ds / 'images' / rec['image']), rec['text'], 'syn'))
        pf = pq.ParquetFile(R / 'data/hwdb/data/train.parquet')
        take = set(rng.sample(range(pf.metadata.num_rows), 1200))
        i = 0
        for chunk in pf.iter_batches(batch_size=512, columns=['image', 'text']):
            for j in range(len(chunk)):
                if i in take:
                    t = chunk['text'][j].as_py().strip()
                    if t and len(t) <= 64 and (t not in names):
                        data.append(item(Image.open(io.BytesIO(chunk['image'][j].as_py()['bytes'])), t, 'hw'))
                i += 1
    print(tag, 'training', len(data), flush=True)
    best = 1000000000.0
    for epoch in range(1, 4):
        model.train()
        losses = []
        data.sort(key=lambda r: r[0].shape[1] * rng.uniform(0.9, 1.1))
        gs = batches(data, 32)
        rng.shuffle(gs)
        for g in gs:
            x, y = batch(g)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = model(x, y)
                loss = F.cross_entropy(pred.flatten(0, 1), y[:, 1:].flatten(), ignore_index=0, label_smoothing=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        print(tag, epoch, np.mean(losses), flush=True)
        s = evaluate(val, f'{tag}_val{epoch}')
        if s['cer'] < best:
            best = s['cer']
            torch.save(dict(model=model.state_dict(), vocab=v, epoch=epoch), base / (tag + '.pt'))
    model.load_state_dict(torch.load(base / (tag + '.pt'), map_location='cpu', weights_only=True)['model'])
    evaluate(test, tag + '_test')
