"""Shared helpers for the RK3588 benchmark. Needs only numpy (+ rknnlite on the board)."""
import os, time, json
import numpy as np

def postprocess(out, conf=0.25, iou=0.5, max_det=20):
    """out: (1,5,N) = cx,cy,w,h,score in 320-px tile coordinates -> [[x1,y1,x2,y2,score], ...] after NMS."""
    o = np.asarray(out, dtype=np.float32).reshape(5, -1); s = o[4]
    k = np.nonzero(s >= conf)[0]
    if k.size == 0: return []
    k = k[np.argsort(-s[k])][:200]
    cx, cy, w, h = o[0, k], o[1, k], o[2, k], o[3, k]
    b = np.stack([cx - w/2, cy - h/2, cx + w/2, cy + h/2, s[k]], 1); keep = []
    while len(b) and len(keep) < max_det:
        keep.append(b[0])
        if len(b) == 1: break
        r = b[1:]; xx1 = np.maximum(b[0, 0], r[:, 0]); yy1 = np.maximum(b[0, 1], r[:, 1]); xx2 = np.minimum(b[0, 2], r[:, 2]); yy2 = np.minimum(b[0, 3], r[:, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a0 = (b[0, 2]-b[0, 0])*(b[0, 3]-b[0, 1]); ar = (r[:, 2]-r[:, 0])*(r[:, 3]-r[:, 1])
        b = r[inter / np.maximum(a0 + ar - inter, 1e-6) < iou]
    return [[float(v) for v in x] for x in keep]

MASKS = {'0': 'NPU_CORE_0', '1': 'NPU_CORE_1', '2': 'NPU_CORE_2', 'auto': 'NPU_CORE_AUTO', '012': 'NPU_CORE_0_1_2'}
def load(model_path, core='0'):
    if os.environ.get('BENCH_MOCK'): from mock_rknnlite import RKNNLite   # development only
    else: from rknnlite.api import RKNNLite
    r = RKNNLite(verbose=False)
    if r.load_rknn(model_path) != 0: raise RuntimeError(f'load_rknn failed: {model_path}')
    if r.init_runtime(core_mask=getattr(RKNNLite, MASKS[core])) != 0: raise RuntimeError(f'init_runtime failed (core {core})')
    return r

def infer(r, tile):
    """tile: (320,320,3) uint8 RGB -> raw output (1,5,8500)."""
    return r.inference(inputs=[tile[None]])[0]

def stats(ms):
    a = np.asarray(ms, dtype=np.float64)
    return dict(n=int(a.size), mean=round(float(a.mean()), 3), p50=round(float(np.percentile(a, 50)), 3), p95=round(float(np.percentile(a, 95)), 3), p99=round(float(np.percentile(a, 99)), 3), max=round(float(a.max()), 3))

def _hit(d, g, tol=6):
    cx, cy = (d[0]+d[2])/2, (d[1]+d[3])/2
    return g[0]-tol <= cx <= g[2]+tol and g[1]-tol <= cy <= g[3]+tol

def eval_dets(dets, ref, conf=0.25):
    """Compare detections on the test tiles with the labels and with the FP32 (server) reference."""
    by = {}; agree = total_ref = 0
    for d, g, m, rd in zip(dets, ref['gts'], ref['meta'], ref['dets']):
        d = [x for x in d if x[4] >= conf]; rd = [x for x in rd if x[4] >= conf]; b = by.setdefault(m['size_bin'], dict(tiles=0, hit=0, ref_hit=0, false=0))
        b['tiles'] += 1
        if g: b['hit'] += any(_hit(x, g[0]) for x in d); b['ref_hit'] += any(_hit(x, g[0]) for x in rd)
        b['false'] += sum(1 for x in d if not any(_hit(x, gg, 20) for gg in g))
        for x in rd:
            total_ref += 1; agree += any(abs((x[0]+x[2])/2-(y[0]+y[2])/2) <= 3 and abs((x[1]+x[3])/2-(y[1]+y[3])/2) <= 3 for y in d)
    return dict(per_bin=by, agree_with_fp32=f'{agree}/{total_ref}')

def save(name, obj):
    os.makedirs('results', exist_ok=True); json.dump(obj, open(f'results/{name}.json', 'w'), indent=1, ensure_ascii=False)
