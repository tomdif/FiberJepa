"""Freeze a deterministic final-checkpoint registry before any Push-T Pro test run.

Run one intact grader per checkpoint and verify the executed actions afterward.
The command does not include a test retry or a parameter sweep.
"""
import argparse,datetime,hashlib,json,subprocess,sys
from pathlib import Path
import torch
from fiber.evaluate import sha

ROOT=Path("results/pro")
LOCK=Path("reports/pro_lock.json")
SEEDS=(0,42,3072)
SOURCES=[*sorted(Path("fiber/pro").glob("*.py")),Path('fiber/anchor.py'),
         Path('scripts/pro_cache.py'),Path('scripts/train_pro.py'),Path('scripts/pro_panel.py')]
UPSTREAM=Path('research/jepa-dojo/jepa_dojo/pusht_pro')
# Match the default arguments from the single successful development policy.
OPTIONS='trim=42,n=192,h=14,iters=2,chunk=40,rng=98257,scale=30,jitter=0.205,stuck=17,escape=8'


def identity(base,seed,match):
    name=base/f"pro_{'' if match else 'control_'}{seed}.pt"
    d=torch.load(name,weights_only=True,map_location='cpu')
    assert (d['seed'],d['match'],d['data'])==(seed,match,'8d3a37dad7a5')
    assert d['step']==19999 and d['steps']==20000 and d['bs']==1536
    assert d['lr']==.0018 and d['config']==dict(width=192,latent=32)
    return dict(path=str(name),sha=sha(name),step=d['step'],match=match)


def upstream():
    return {str(p.name):sha(p) for p in sorted(UPSTREAM.glob('*.py'))}


def registry():
    return dict(code={str(p):sha(p) for p in SOURCES},
                upstream=upstream(),options=OPTIONS,primary=0,
                play=sha('data/pro/play.pt'),training=sha('data/pro/rgb.npz'),
                kernel=sha('data/pro/kernel.npy'),
                models=[identity(Path('models'),s,True) for s in SEEDS])


def freeze():
    assert not list((ROOT/'test').glob('*'))
    assert not LOCK.exists()
    info=registry()
    info['time']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    LOCK.parent.mkdir(exist_ok=True)
    with LOCK.open('x') as f:
        json.dump(info,f,indent=2,sort_keys=True)
        f.write('\n')
    print('registry',sha(LOCK),flush=True)


def grade(seed,control=False,test=False):
    if test:
        if control:
            raise ValueError('Ablations use development tasks only.')
        saved=json.loads(LOCK.read_text())
        saved.pop('time')
        assert registry()==saved
    split='test' if test else 'dev'
    folder=ROOT/split
    folder.mkdir(exist_ok=True,parents=True)
    key=('test' if test else 'ctrl' if control else 'trim')+str(seed)
    agent=identity(Path('models'),seed,not control)
    out=folder/(key+'.jsonl')
    full=folder/(key+'_receipt.json')
    trace=folder/(key+'_sensors.npz')
    assert not out.exists() and not full.exists() and not trace.exists()
    target='fiber.pro.policy'
    config='path='+agent['path']+',trace='+str(trace)+','+OPTIONS
    args=[sys.executable,'-u','-m','jepa_dojo.pusht_pro.grade','--policy',target,
          '--policy-arg',config,'--split',split,'--tasks','500',
          '--trained-on','380k Push-T Pro play transitions, RGB renderings and actions',
          '--note','Image silhouette cues, learned free response, contact predictor and search'
          + (' without embedding agreement' if control else ''),'--out',str(out)]
    print(args,flush=True)
    with full.open('x') as f:
        json.dump(dict(command=args,agent=agent,policy={str(p):sha(p) for p in SOURCES},
                       grade=upstream(),lock=sha(LOCK) if test else None),f,sort_keys=True,indent=2)
    subprocess.run(args,check=True)
    subprocess.run([sys.executable,'-u','scripts/pro_replay.py',key,'--split',split],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['freeze','develop','control','test'])
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS))
    o=p.parse_args()
    if o.mode=='freeze':
        freeze()
    else:
        for s in o.seeds:
            grade(s,control=o.mode=='control',test=o.mode=='test')

