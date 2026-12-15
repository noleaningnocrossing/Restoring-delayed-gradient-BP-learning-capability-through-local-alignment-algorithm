from pathlib import Path
import json,hashlib,zipfile,platform
import torch,numpy,sklearn,pandas
root=Path(__file__).resolve().parent
primary=list((root/'runs').glob('*.json'))
snapshot=list((root/'snapshot_runs').glob('*.json'))
long60=list((root/'long60'/'runs').glob('*.json'))
assert len(primary)==385,len(primary)
assert len(snapshot)==20,len(snapshot)
assert len(long60)==15,len(long60)
assert len({p.name for p in primary})==385
for f in primary+snapshot+long60:
    d=json.loads(f.read_text());assert 'curves' in d and 'final' in d
    assert d['final']['reason']=='complete',f
manifest={
 'date':'2026-12-04','project':'Stage B: uniform distributed delay boundary, depths 13 and 25',
 'counts':{'primary_25ep':len(primary),'snapshot_controls_25ep':len(snapshot),'long_checks_60ep':len(long60),'total':len(primary)+len(snapshot)+len(long60)},
 'versions':{'python':platform.python_version(),'torch':torch.__version__,'numpy':numpy.__version__,'sklearn':sklearn.__version__,'pandas':pandas.__version__},
 'dataset_split_seed':20261201,'paired_seeds':[11,22,33,101,102],
 'main_depths':[13,25],'max_delays':[0,1,2,4],'alignment_weights':[0,1],
 'main_lrs_13':[.02,.05,.075,.10,.15,.2,.25], 'main_lrs_25':[.02,.05,.075,.1],
 'round4_sha256':hashlib.sha256((root/'reference4'/'run.py').read_bytes()).hexdigest(),
 'round7_sha256':hashlib.sha256((root/'reference7'/'experiment.py').read_bytes()).hexdigest(),
}
(root/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
out=root.parent/'stage_B_13_25_delay_complete.zip'
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
    for file in sorted(root.rglob('*')):
        if file.is_file() and file.suffix!='.tmp' and '__pycache__' not in file.parts:
            z.write(file,arcname=f'stage_B_13_25/{file.relative_to(root)}')
with zipfile.ZipFile(out) as z:
 assert z.testzip() is None
 print('ZIP COUNT',len(z.namelist()))
print(out, 'bytes',out.stat().st_size, 'original json counts',len(primary),len(snapshot),len(long60))
