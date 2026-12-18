import json, sys, csv
from pathlib import Path
D = Path('ChiSig_data')
v = json.loads((Path(sys.argv[1]) / 'data/vocab.json').read_text(encoding='utf8'))['c2i']

def read(k):
    return json.loads((D / f'E{k}_test.json').read_text(encoding='utf8'))
a, b, c = [read(i)['rows'] for i in range(5, 8)]
rows = []
for x, y, z in zip(a, b, c):
    assert x['image'] == y['image'] == z['image']
    rows.append([x['image'], x['text'], int(not set(x['text']) - v.keys()), x['pred'], y['pred'], z['pred']])
with (D / 'predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['文件', '标注', '词表覆盖', 'E5', 'E6', 'E7'])
    w.writerows(rows)
for i in [3, 4, 5]:
    print(i, sum((r[1] == r[i] for r in rows)), sum((r[2] and r[1] == r[i] for r in rows)), sum((r[2] for r in rows)))
print('corrected', sum((r[3] != r[1] == r[5] for r in rows)), 'lost', sum((r[3] == r[1] != r[5] for r in rows)))
