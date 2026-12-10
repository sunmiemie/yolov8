"""Build the board benchmark package data (run on the GPU server). Output: ~/air2air_pilot/board_bench/"""
import cv2, glob, json, os, random, shutil, sys, numpy as np, torch
ROOT = os.path.expanduser('~/air2air_pilot'); B = f'{ROOT}/board_bench'; rng = random.Random(20261209)
sys.path.insert(0, f'{B}/board'); from common import postprocess
for d in ['convert/calib', 'board/data', 'board/model']: os.makedirs(f'{B}/{d}', exist_ok=True)
shutil.copy(f'{B}/model/ly_p2_320.onnx', f'{B}/convert/ly_p2_320.onnx')
# 1) calibration images: 150 positive + 50 background training crops (320x320, native resolution)
ims = sorted(glob.glob(f'{ROOT}/data/ly/crops_train/images/*.jpg'))
pos = [p for p in ims if '_p' in os.path.basename(p)]; neg = [p for p in ims if p not in set(pos)]
sel = rng.sample(pos, 150) + rng.sample(neg, 50)
with open(f'{B}/convert/calib/dataset.txt', 'w') as f:
    for i, p in enumerate(sel):
        shutil.copy(p, f'{B}/convert/calib/c{i:03d}.jpg'); f.write(f'calib/c{i:03d}.jpg\n')
# 2) test tiles from the held-out test set: 24 per size bin + 40 background, RGB uint8
bins = [(0, 8), (8, 12), (12, 20), (20, 40), (40, 1e9)]; pool = {b: [] for b in bins}; bgpool = []
labs = sorted(glob.glob(f'{ROOT}/data/ly/test/labels/*.txt')); rng.shuffle(labs)
for lf in labs:
    rows = [list(map(float, l.split()[1:5])) for l in open(lf) if l.strip()]
    img = lf.replace('/labels/', '/images/')[:-4] + '.jpg'
    if not rows: bgpool.append(img); continue
    for cx, cy, w, h in rows:
        s = max(w*3840, h*2160)
        for b in bins:
            if b[0] <= s < b[1] and len(pool[b]) < 60: pool[b].append((img, cx*3840, cy*2160, w*3840, h*2160))
tiles, gts, meta = [], [], []
for b in bins:
    for img, cx, cy, w, h in rng.sample(pool[b], min(24, len(pool[b]))):
        fr = cv2.imread(img); ox = int(np.clip(cx - 160 + rng.randint(-100, 100), 0, 3840-320)); oy = int(np.clip(cy - 160 + rng.randint(-100, 100), 0, 2160-320))
        tiles.append(fr[oy:oy+320, ox:ox+320, ::-1]); gts.append([[cx-w/2-ox, cy-h/2-oy, cx+w/2-ox, cy+h/2-oy]]); meta.append(dict(img=os.path.basename(img), size_bin=f'{b[0]}-{int(min(b[1],999))}'))
for img in rng.sample(bgpool, min(40, len(bgpool))):
    fr = cv2.imread(img); ox, oy = rng.randint(0, 3840-320), rng.randint(0, 2160-320)
    tiles.append(fr[oy:oy+320, ox:ox+320, ::-1]); gts.append([]); meta.append(dict(img=os.path.basename(img), size_bin='background'))
tiles = np.ascontiguousarray(np.stack(tiles)).astype(np.uint8)
# 3) FP32 reference: same network, same RGB/255 input, same post-processing as the board
m = torch.load(f'{B}/model/ly_p2.pt', map_location='cpu', weights_only=False)['model'].float().eval()
raw = []
with torch.no_grad():
    for t in tiles: raw.append(m(torch.from_numpy(t).permute(2, 0, 1)[None].float() / 255)[0].numpy())
raw = np.concatenate(raw)  # (N,5,8500)
ref = dict(gts=gts, meta=meta, dets=[postprocess(r[None], conf=0.05) for r in raw])
np.savez_compressed(f'{B}/board/data/test_tiles.npz', tiles=tiles, ref_raw=raw[:20].astype(np.float32))
json.dump(ref, open(f'{B}/board/data/test_ref.json', 'w'))
shutil.copy(f'{B}/board/data/test_tiles.npz', f'{B}/convert/test_tiles.npz'); shutil.copy(f'{B}/board/data/test_ref.json', f'{B}/convert/test_ref.json')
print('test tiles', tiles.shape, {b: sum(1 for x in meta if x['size_bin'] == b) for b in sorted(set(x['size_bin'] for x in meta))})
# 4) motion + loop data: 120 consecutive frames of the 4K60 RK multirotor clip (frames 1200-1319, target tracked)
run = sorted(glob.glob(f'{ROOT}/pipeline_runs/perframe/f60_4k/rk_multirotor/test*/runs/*_f60_4k'))[-1]
import csv
box = {int(r['frame']): [float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')] for r in csv.DictReader(open(f'{run}/data/frames.csv', encoding='utf-8-sig')) if r['x1']}
cap = cv2.VideoCapture(f'{ROOT}/raw/clips/rk_multirotor.mp4'); cap.set(1, 1200)
g4k, g2k, lt, lb = [], [], [], []
for i in range(1200, 1320):
    ok, fr = cap.read(); g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    g4k.append(cv2.resize(g, (960, 540), interpolation=cv2.INTER_AREA))
    g2k.append(cv2.resize(cv2.resize(g, (2560, 1440), interpolation=cv2.INTER_AREA), (640, 360), interpolation=cv2.INTER_AREA))
    b = box.get(i + 1) or lb[-1]; cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2; ox = int(np.clip(cx-160, 0, 3840-320)); oy = int(np.clip(cy-160, 0, 2160-320))
    lt.append(fr[oy:oy+320, ox:ox+320, ::-1]); lb.append(b)
np.savez_compressed(f'{B}/board/data/motion.npz', g4k=np.stack(g4k), g2k=np.stack(g2k))
np.savez_compressed(f'{B}/board/data/loop_tiles.npz', tiles=np.ascontiguousarray(np.stack(lt)))
print('motion/loop data done'); os.system(f'du -sh {B}/convert {B}/board')
