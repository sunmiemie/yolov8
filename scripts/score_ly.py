"""Score dumped detections: recall by block / camera / type / size, false alarms per frame."""
import json, os, sys, collections, numpy as np
ROOT = os.path.expanduser('~/air2air_pilot'); meta = {m['stem']: m for m in json.load(open(f'{ROOT}/data/ly/meta.json'))}
def match(p, g, pad=6):
    pc = ((p[0]+p[2])/2, (p[1]+p[3])/2); gc = ((g[0]+g[2])/2, (g[1]+g[3])/2)
    return (g[0]-pad <= pc[0] <= g[2]+pad and g[1]-pad <= pc[1] <= g[3]+pad) or (p[0]-pad <= gc[0] <= p[2]+pad and p[1]-pad <= gc[1] <= p[3]+pad)
def near(p, g):
    pc = ((p[0]+p[2])/2, (p[1]+p[3])/2); gc = ((g[0]+g[2])/2, (g[1]+g[3])/2); return np.hypot(pc[0]-gc[0], pc[1]-gc[1]) <= max(40, 0.75*max(g[2]-g[0], g[3]-g[1]))
BINS = [(0, 16), (16, 32), (32, 64), (64, 9999)]
def score(path, ths=(0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6)):
    data = json.load(open(path)); res = {}
    for th in ths:
        hit = collections.defaultdict(list); fa_pos, fa_neg = collections.defaultdict(list), collections.defaultdict(list)
        for d in data:
            m = meta[d['stem']]; sel = [b for b, c in d['dets'] if c >= th]
            keys = ['all', 'cam:' + m['cam'], 'type:' + m['type']] + (['block:' + m['block'][:2]] if m['block'] else [])
            fa = sum(1 for b in sel if not any(match(b, g) or near(b, g) for g in d['gts']))
            for k in keys: (fa_pos if d['gts'] else fa_neg)[k].append(fa)
            for g in d['gts']:
                h = any(match(b, g) for b in sel); sz = max(g[2]-g[0], g[3]-g[1]); sb = next(f'{a}-{b}px' for a, b in BINS if a <= sz < b)
                for k in keys + ['size:' + sb, m['cam'] + '|size:' + sb]: hit[k].append(h)
        res[th] = {k: dict(recall=round(float(np.mean(v)), 4), n=len(v), fa_pos_frame=round(float(np.mean(fa_pos[k])), 3) if fa_pos.get(k) else None,
                         fa_neg_frame=round(float(np.mean(fa_neg[k])), 3) if fa_neg.get(k) else None) for k, v in sorted(hit.items())}
        for k in fa_neg:
            if k not in res[th]: res[th][k] = dict(recall=None, n=0, fa_pos_frame=None, fa_neg_frame=round(float(np.mean(fa_neg[k])), 3), n_neg=len(fa_neg[k]))
    return res
if __name__ == '__main__':
    for p in sys.argv[1:]:
        r = score(p); json.dump(r, open(p.replace('ly_dets_', 'ly_score_'), 'w'), ensure_ascii=False, indent=1)
        print('==', os.path.basename(p))
        for th in r: a = r[th]['all']; print(f"  conf {th}: recall {a['recall']:.3f} (n={a['n']})  FA/pos-frame {a['fa_pos_frame']}  FA/neg-frame {a['fa_neg_frame']}")
