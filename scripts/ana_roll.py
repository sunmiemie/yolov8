import json,glob,csv,math,sys
from pathlib import Path
B=Path.home()/'air2air_pilot'/'pipeline_runs'
clips=['rk_multirotor','rk_fixedwing','rk_heli','xq_multirotor','xq_fixedwing','xq_heli','xq_multi','iphone_heli']
def run(m,n):
    r=sorted(glob.glob(str(B/'roll'/m/n/'test*'/'runs'/f'*_{m}')))+sorted(glob.glob(str(B/'perframe'/m/n/'test*'/'runs'/f'*_{m}')));return Path(r[-1]) if r else None
MODES=sys.argv[1].split(',') if len(sys.argv)>1 else ['full','rolling','rolling2','rollbest','rollvis']
def boxes(R):
    d={}
    for row in csv.DictReader(open(R/'data/frames.csv',encoding='utf-8-sig')):
        if row['x1']:d[round(float(row['time_s']),1)]=((float(row['x1'])+float(row['x2']))/2,(float(row['y1'])+float(row['y2']))/2)
    return d
out={}
for n in clips:
    for m in MODES:
        R=run(m,n)
        if R is None or not (R/'data/report.json').exists():out[(n,m)]=None;continue
        rep=json.load(open(R/'data/report.json'));ev=rep['events']
        acq=[e['time'] for e in ev if e['event']=='YOLO_ACQUIRED'];lost=[e['time'] for e in ev if e['event'].startswith('LOST')]
        reacq=[]
        for t in lost:
            nx=[a for a in acq if a>t];reacq.append(round(nx[0]-t,1) if nx else None)
        sc=json.load(open(R/'score_clip.json')) if (R/'score_clip.json').exists() else None
        bps=rep['blocks_per_sample'];srch={k:v for k,v in bps.items() if k in('SEARCH','WARMUP')};trk={k:v for k,v in bps.items() if k.startswith('YOLO')}
        o=dict(first=acq[0] if acq else None,n_lost=len(lost),reacq=reacq,max_blk=rep['blocks_max'],
               srch_mean=sum(v['mean']*v['n'] for v in srch.values())/max(1,sum(v['n'] for v in srch.values())),
               trk_mean=sum(v['mean']*v['n'] for v in trk.values())/max(1,sum(v['n'] for v in trk.values())),
               trk_max=max([v['max'] for v in trk.values()],default=0),srch_max=max([v['max'] for v in srch.values()],default=0),
               states=rep['states'],R=str(R))
        if sc:o.update(tracked=sc['tracked'],pos=sc['labelled_pos'],wrong=sc['wrong'],recall=sc['recall'],seq=sc['seq'])
        out[(n,m)]=o
# iphone: per-second agreement with original manually checked v2 run
orig=sorted(glob.glob(str(B/'v2clips/iphone_heli/test*/runs/*v2')))
if orig:
    Ob=boxes(Path(orig[-1]))
    for m in MODES:
        if not out.get(('iphone_heli',m)):continue
        Rb=boxes(Path(out[('iphone_heli',m)]['R']));secs_o=set(int(t) for t in Ob);secs_r=set(int(t) for t in Rb)
        agree=0;new=[];dis=[]
        for s in sorted(secs_r):
            pr=[Rb[t] for t in Rb if int(t)==s];po=[Ob[t] for t in Ob if int(t)==s]
            if po and any(math.dist(a,b)<40 for a in pr for b in po):agree+=1
            elif not po:new.append(s)
            else:dis.append((s,[tuple(map(int,p)) for p in pr[:1]],[tuple(map(int,p)) for p in po[:1]]))
        out[('iphone_heli',m)].update(sec_orig=len(secs_o),sec_run=len(secs_r),sec_agree=agree,sec_new=new,
            sec_missing=[s for s in sorted(secs_o) if s not in secs_r],disagree=dis)
for (n,m),o in out.items():
    if o is None:print(n,m,'MISSING');continue
    o=dict(o);o.pop('R');print(n,m,json.dumps(o,ensure_ascii=False))
