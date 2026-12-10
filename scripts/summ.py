import sys,json
for l in sys.stdin:
    n,m,j=l.split(' ',2)
    if j.strip()=='MISSING':print(n,m,'MISSING');continue
    d=json.loads(j)
    tr=(f"{d['tracked']}/{d['pos']} w{d['wrong']} {d['seq']}" if 'tracked' in d else f"sec {d.get('sec_run')} agree {d.get('sec_agree')} miss {d.get('sec_missing')}")
    print(f"{n:14s} {m:9s} first {d['first']:.1f} lost {d['n_lost']} reacq {d['reacq']} blk max {d['max_blk']} srch {d['srch_mean']:.1f}/{d['srch_max']} trk {d['trk_mean']:.2f}/{d['trk_max']} | {tr}")
