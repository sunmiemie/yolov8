"""Score a pipeline run on a trimmed test clip against the 2-s labels. usage: score_clip.py <clip> <vid> <t0> <run> [split]"""
import cv2, csv, glob, json, os, sys, numpy as np
ROOT = os.path.expanduser('~/air2air_pilot'); clip, vid, t0, run = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
LY = f'{ROOT}/data/ly/' + (sys.argv[5] if len(sys.argv) > 5 else 'test')
sys.path.insert(0, f'{ROOT}/scripts'); from score_ly import match, near
cap = cv2.VideoCapture(clip); fps = cap.get(5); n = int(cap.get(7)); dur = n / fps; labs = {}
for f in sorted(glob.glob(f'{LY}/labels/{vid}_s*.txt')):
    s = int(os.path.basename(f)[6:12])
    if t0 <= s <= t0 + dur - 0.5:
        labs[s] = [[cx*3840 - w*1920, cy*2160 - h*1080, cx*3840 + w*1920, cy*2160 + h*1080] for cx, cy, w, h in (map(float, l.split()[1:5]) for l in open(f) if l.strip())]
cache = clip[:-4] + '_align.json'
if os.path.exists(cache): off = json.load(open(cache))['offset_frames']
else:
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok: break
        frames.append(cv2.resize(fr, (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32))
    res = {}
    for s in sorted(labs)[2::max(1, len(labs)//4)][:4]:
        ref = cv2.resize(cv2.imread(f'{LY}/images/{vid}_s{s:06d}.jpg'), (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32); c = int(round((s - t0) * fps))
        sc = [(float(((frames[i] - ref) ** 2).mean()), i - c) for i in range(max(0, c - 120), min(len(frames), c + 121))]; res[s] = min(sc)
    off = int(np.median([d for _, d in res.values()])); json.dump({'offset_frames': off, 'probes': {str(k): v for k, v in res.items()}}, open(cache, 'w'))
    print('alignment probes (mse, offset):', res)
fr = {int(r['frame']): r for r in csv.DictReader(open(f'{run}/data/frames.csv', encoding='utf-8-sig'))}; keys = np.array(sorted(fr))
tp = miss = wrong = neg = negfp = 0; seq = []
for s, boxes in sorted(labs.items()):
    t = (s - t0) * fps + off; k = int(keys[np.argmin(np.abs(keys - t))]); r = fr[k]
    det = r['detected'] == '1'; p = [float(r[x]) for x in ('x1', 'y1', 'x2', 'y2')] if det else None
    if not boxes: neg += 1; negfp += det; seq.append('.' if not det else 'x'); continue
    ok = det and any(match(p, g) or near(p, g) for g in boxes); tp += ok; wrong += det and not ok; miss += not det; seq.append('T' if ok else 'W' if det else '-')
rep = json.load(open(f'{run}/data/report.json')); ev = [e['event'] for e in rep['events']]
out = dict(vid=vid, t0=t0, dur=round(dur, 1), offset=off, labelled_pos=tp+miss+wrong, tracked=tp, wrong=wrong, miss=miss, recall=round(tp/max(1, tp+miss+wrong), 4),
           neg_frames=neg, neg_frames_with_box=negfp, acquired=ev.count('YOLO_ACQUIRED'), lost=sum('LOST' in e for e in ev), seq=''.join(seq))
print(json.dumps(out, ensure_ascii=False)); json.dump(out, open(f'{run}/score_clip.json', 'w'), ensure_ascii=False)
