import json, re, yaml, copy
from pathlib import Path
R = Path('/root/mlb/matrices')
C = {'base': 14.0, 'merged-n1': 14.0, 'native-n1': 10.8, 'native-n2': 10.9, 'native-n128-z0.8-ml16': 4.05,
     'native-n128-z0.8-ml32': 5.3, 'native-n128-z0.8-ml64': 4.85, 'merged-n2-k2': 8.2}
m = yaml.safe_load((R / 'b2-main.yaml').read_text())
evs = [json.loads(l) for l in (R / 'b2-main.events.jsonl').read_text().splitlines()]
done = {e['cell'] for e in evs if e['event'] == 'cell_done'}
kind = lambda cid: re.sub(r'-r\d+b?(-rep)?$', '', cid)
rnd = lambda cid: int(re.search(r'-r(\d+)', cid).group(1))
out = []; by_id = {c['id']: c for c in m['cells']}
for c in m['cells']:
    k = kind(c['id'])
    if c['id'] in done:
        out.append(c); continue
    if rnd(c['id']) >= 4 and k in ('native-n128-z0.8-ml64', 'merged-n2-k2'):
        continue
    c['dense']['grid_centre'] = C[k]; out.append(c)
redo = ['native-n128-z0.8-ml16-r1', 'native-n128-z0.8-ml16-r2', 'native-n128-z0.8-ml16-r3', 'native-n1-r2', 'merged-n1-r2', 'base-r2', 'native-n2-r2']
ids = {c['id'] for c in out}
for cid in redo:
    if cid in done and cid + 'b' not in ids:
        c = copy.deepcopy(by_id[cid]); c['id'] = cid + 'b'; c['dense']['grid_centre'] = C[kind(cid)]; out.append(c)
m['cells'] = out
m['description'] += ' Edited 2026-12-05 06:55 UTC: grid centres lowered for cells not yet run (many crossings fell below the grid), ml64 and merged-n2-k2 dropped from rounds 4-5, cells with suffix b repeat a below-grid cell with the same seed and a lower grid.'
(R / 'b2-main.yaml.orig').write_text((R / 'b2-main.yaml').read_text())
(R / 'b2-main.yaml').write_text(yaml.safe_dump(m, sort_keys=False, width=200))
p = yaml.safe_load((R / 'b2-main-mps.yaml').read_text())
for c in p['cells']:
    c['dense']['grid_centre'] = 10.9 if c['id'].startswith('native-n2') else 13.0
(R / 'b2-main-mps.yaml').write_text(yaml.safe_dump(p, sort_keys=False, width=200))
todo = [c['id'] for c in out if c['id'] not in done]
print('EDIT_OK total', len(out), 'done', len(done), 'todo', len(todo), ' '.join(todo))
