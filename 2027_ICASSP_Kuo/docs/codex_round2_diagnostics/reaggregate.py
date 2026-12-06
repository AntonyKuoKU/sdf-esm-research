from pathlib import Path
import collections, hashlib, json, re
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
def stats(v):
    a = np.asarray(v, dtype=float)
    assert np.isfinite(a).all()
    return dict(n=len(a), median=float(np.median(a)), min=float(a.min()), max=float(a.max()))
def numeric_leaves(v):
    if isinstance(v, dict):
        return sum(numeric_leaves(x) for x in v.values())
    if isinstance(v, list):
        return sum(numeric_leaves(x) for x in v)
    if isinstance(v, (int, float)):
        assert np.isfinite(v)
        return 1
    return 0
files = {}
objects = {}
for dirname in ('verify_claude', 'code_release'):
    for p in sorted((ROOT / dirname).rglob('*')):
        if p.suffix not in ('.json', '.jsonl', '.log', '.txt', '.py', '.md'):
            continue
        s = p.read_text()
        rel = str(p.relative_to(ROOT))
        r = dict(lines=len(s.splitlines()), sha256=hashlib.sha256(s.encode()).hexdigest())
        if p.suffix in ('.json', '.jsonl'):
            v = [json.loads(l) for l in s.splitlines() if l.strip()] if p.suffix == '.jsonl' else json.loads(s)
            r['numeric_values'] = numeric_leaves(v)
            r['entries'] = len(v)
            objects[rel] = v
        files[rel] = r

ex = objects['verify_claude/extra_experiments.json']
results = {'inventory': files, 'extra': {}, 'generalization': {}, 'pinn': {}, 'logs': {}}
for e in ('exp1', 'exp2', 'exp3'):
    result = {}
    for room, by_setting in ex[e].items():
        result[room] = {}
        for setting, value in by_setting.items():
            if isinstance(value, dict):
                result[room][setting] = {k: stats(v) for k,v in value.items()}
            elif isinstance(value, list):
                result[room][setting] = stats(value)
            else:
                result[room][setting] = value
    results['extra'][e] = result
for e in ('exp4','exp5','exp7'):
    results['extra'][e] = ex[e]
for name, rows in [(k,v) for k,v in objects.items() if 'gen_' in k or 'generalization_lroom.json' in k] + [('exp6', ex['exp6'])]:
    summary = {k: stats([r[k] for r in rows]) for k in rows[0] if k not in ('src','trial')}
    results['generalization'][name] = summary
    print(name, json.dumps(summary))

for m in ('2','4','8','16','32'):
    for a,b in [('proposed','bc'),('esm_nobc_default','nobc'),('proposed_beta_err','beta_err')]:
        assert np.allclose(ex['exp1']['lroom'][m][a], ex['exp3']['lroom'][m][b], atol=1e-10,rtol=1e-10)
orig = objects['code_release/results/generalization_lroom.json']
rerun = objects['verify_claude/gen_code_default_es3_col4_fixedcorner.json']
results['original_rerun_max_abs_difference'] = {k: max(abs(a[k]-b[k]) for a,b in zip(orig,rerun)) for k in ('NMSE_total','NMSE_refl','beta_err','BC_res')}
records = sum([v for k,v in objects.items() if k.endswith('.jsonl')], [])
assert len({r['key'] for r in records}) == len(records)
groups = collections.defaultdict(list)
for r in records:
    groups[(r['loss'],r['M'],r['lam_bc'])].append(r)
for summary in objects['code_release/results/summary.json']:
    key = (summary['loss'], summary['M'],summary['lam_bc'])
    rows = groups[key]
    for method in ('A','B'):
        for metric,v in summary[method].items():
            assert np.allclose(sorted(v), sorted(r[method][metric] for r in rows),atol=1e-12,rtol=1e-12)
for key,rows in sorted(groups.items()):
    result = {'seeds': sorted(r['seed'] for r in rows)}
    for method in ('A','B'):
        result[method] = {k: stats([r[method][k] for r in rows]) for k in rows[0][method]}
    results['pinn'][str(key)] = result
    print('PINN',key,'seeds',result['seeds'],'A refl',result['A']['NMSE_refl_dB'],'B refl',result['B']['NMSE_refl_dB'],'time',result['A']['train_s'])
results['pinn_configuration_values'] = {k: sorted({str(r['pc'][k]) for r in records}) for k in records[0]['pc']}
print('PINN settings',results['pinn_configuration_values'])
for p in sorted((ROOT/'code_release/logs').glob('*')):
    s = p.read_text()
    r = {'header':next((l for l in s.splitlines() if 'Method A PINN' in l),''),
         'metrics':{k:float(v) for k,v in re.findall(r'^\s*(\w+)\s*:\s*([-+\de.]+)\s*$',s,re.M)},
         'last_line':s.splitlines()[-1]}
    results['logs'][p.name] = r
data = np.load(ROOT/'code_release/results/freq_sweep_B.npz')
results['frequency_npz'] = {k:np.asarray(data[k]).tolist() for k in data.files}
results['frequency_npz_pearson_nm_bvp_resp'] = float(np.corrcoef(data['nm_bvp'],data['resp'])[0,1])
results['counts'] = {'text_source_files':len(files), 'pinn_unique_records':len(records), 'pinn_groups':len(groups)}
print('NPZ',[(k, data[k].shape) for k in data.files])
print('NPZ correlation', results['frequency_npz_pearson_nm_bvp_resp'])
print('Records',len(records),'groups',len(groups),'read files',len(files))
print('EXP1')
for room,d in results['extra']['exp1'].items():
    for m,r in d.items(): print(room,m,{k:round(v['median'],6) for k,v in r.items()})
print('EXP2',results['extra']['exp2'])
(OUT/'reaggregated.json').write_text(json.dumps(results,indent=2)+'\n')
