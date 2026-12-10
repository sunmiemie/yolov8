"""NPU benchmark: single-block latency, multi-core throughput, INT8 accuracy vs the FP32 reference.
usage: python3 bench_npu.py [--model model/ly_p2_320_int8.rknn] [--runs 300]"""
import argparse, json, os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from common import load, infer, postprocess, stats, eval_dets, save
ap = argparse.ArgumentParser(); ap.add_argument('--model', default='model/ly_p2_320_int8.rknn'); ap.add_argument('--runs', type=int, default=300); a = ap.parse_args()
name = os.path.splitext(os.path.basename(a.model))[0]; R = {'model': a.model}
D = np.load('data/test_tiles.npz'); tiles = D['tiles']; ref = json.load(open('data/test_ref.json')); N = len(tiles)
def lat(r, runs):
    for i in range(20): infer(r, tiles[i % N])                      # warm-up
    t = []
    for i in range(runs):
        t0 = time.perf_counter(); infer(r, tiles[i % N]); t.append((time.perf_counter() - t0) * 1000)
    return stats(t)
print(f'== {name}: single block latency (ms), one instance');
r0 = load(a.model, '0'); R['latency_core0'] = lat(r0, a.runs); print('  core0         ', R['latency_core0'])
try:
    r012 = load(a.model, '012'); R['latency_core012_mode'] = lat(r012, a.runs); r012.release(); print('  NPU_CORE_0_1_2', R['latency_core012_mode'])
except Exception as e: R['latency_core012_mode'] = str(e); print('  NPU_CORE_0_1_2 failed:', e)
out = infer(r0, tiles[0]); t = []
for i in range(200):
    t0 = time.perf_counter(); postprocess(out, conf=0.25); t.append((time.perf_counter() - t0) * 1000)
R['postprocess_numpy'] = stats(t); print('  post-process (numpy, 1 block)', R['postprocess_numpy'])
# ---- three instances, one per core, driven by threads
print('== three instances (core 0/1/2) driven by 3 threads')
rs = [r0, load(a.model, '1'), load(a.model, '2')]; pool = ThreadPoolExecutor(3)
def batch(idx):  # run blocks idx split round-robin over the 3 instances, return wall ms
    groups = [idx[k::3] for k in range(3)]
    t0 = time.perf_counter(); list(pool.map(lambda k: [infer(rs[k], tiles[i % N]) for i in groups[k]], range(3))); return (time.perf_counter() - t0) * 1000
for nb in (1, 2, 3, 6, 12, 112):
    batch(list(range(nb)))
    ts = [batch(list(range(j*nb, j*nb+nb))) for j in range(max(5, min(100, 600 // nb)))]
    R[f'threads3_{nb}blocks'] = stats(ts); print(f'  {nb:3d} blocks per frame: wall', R[f'threads3_{nb}blocks'])
R['throughput_blocks_per_s_threads3'] = round(112 * 1000 / R['threads3_112blocks']['mean'], 1)
R['throughput_blocks_per_s_single'] = round(1000 / R['latency_core0']['mean'], 1)
print(f"  throughput: single core {R['throughput_blocks_per_s_single']} blocks/s, 3 threads {R['throughput_blocks_per_s_threads3']} blocks/s")
# ---- accuracy of this model on the test tiles vs labels and vs the FP32 reference computed on the server
print('== accuracy on', N, 'test tiles (conf 0.25)')
dets = [postprocess(infer(r0, t), conf=0.05) for t in tiles]
R['accuracy'] = eval_dets(dets, ref); R['accuracy_fp32_reference'] = eval_dets(ref['dets'], ref)
raw = D['ref_raw']; cs = []
for i in range(len(raw)):
    o = np.asarray(infer(r0, tiles[i]), np.float32).ravel(); f = raw[i].ravel(); cs.append(float(o @ f / (np.linalg.norm(o) * np.linalg.norm(f) + 1e-9)))
R['cosine_vs_fp32_raw'] = stats(cs)
for k, v in sorted(R['accuracy']['per_bin'].items()):
    f = R['accuracy_fp32_reference']['per_bin'][k]
    print(f"  {k:>10}: tiles {v['tiles']:3d}  hit {v['hit']:3d} (FP32 {f['hit']:3d})  false boxes {v['false']:3d} (FP32 {f['false']:3d})")
print('  detections agreeing with FP32 (<=3 px):', R['accuracy']['agree_with_fp32'], ' raw-output cosine:', R['cosine_vs_fp32_raw']['mean'])
for r in rs: r.release()
save(f'npu_{name}', R); print('saved results/npu_%s.json' % name)
