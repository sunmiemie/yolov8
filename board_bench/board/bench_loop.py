"""Simulated tracking loop on real data (RK3588 4K60 clip, 120 consecutive frames, played back and forth).
Per frame: camera-motion estimate (CPU) + template match (CPU) + 1 block on the NPU + post-process.
  serial    : everything one after another
  pipelined : NPU works on frame i while the CPU estimates motion for frame i+1
  paced     : frames arrive every 16.67 ms (60 fps camera); if the loop falls behind, frames are dropped
  search    : 2 blocks per frame on 2 NPU cores + motion (the first seconds before lock-on)
usage: python3 bench_loop.py [--model model/ly_p2_320_int8.rknn] [--res g4k|g2k] [--npts 300] [--frames 1200]"""
import argparse, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from common import load, infer, postprocess, stats, save
ap = argparse.ArgumentParser(); ap.add_argument('--model', default='model/ly_p2_320_int8.rknn'); ap.add_argument('--res', default='g4k')
ap.add_argument('--npts', type=int, default=300); ap.add_argument('--frames', type=int, default=1200); a = ap.parse_args()
G = np.load('data/motion.npz')[a.res]; T = np.load('data/loop_tiles.npz')['tiles']; n = len(G)
seq = [i % (2*n-2) for i in range(a.frames + 1)]; seq = [s if s < n else 2*n-2-s for s in seq]   # ping-pong, no jumps
try:
    import cv2; cv2.setNumThreads(1); HAVE_CV = True
except Exception: HAVE_CV = False
if HAVE_CV:
    def motion(p4, c4):
        p8, c8 = [cv2.resize(x, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).astype(np.float32) for x in (p4, c4)]
        (sx, sy), _ = cv2.phaseCorrelate(p8, c8); pts = cv2.goodFeaturesToTrack(p4, a.npts, 0.005, 6)
        if pts is not None and len(pts) >= 15:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(p4, c4, pts, (pts + np.float32([sx*2, sy*2])).astype(np.float32), winSize=(21, 21), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            ok = st.ravel() == 1
            if ok.sum() >= 15: cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=1.0)
    def tmpl(t0, t1):
        cv2.minMaxLoc(cv2.matchTemplate(cv2.cvtColor(t1[71:249, 71:249], cv2.COLOR_RGB2GRAY), cv2.cvtColor(t0[151:169, 151:169], cv2.COLOR_RGB2GRAY), cv2.TM_CCOEFF_NORMED))
else:   # proxy without OpenCV: FFT phase correlation only (cheaper than the real motion step)
    def motion(p4, c4):
        A = np.fft.rfft2(p4[::2, ::2].astype(np.float32)); B = np.fft.rfft2(c4[::2, ::2].astype(np.float32)); X = A*np.conj(B); X /= np.abs(X)+1e-6; np.fft.irfft2(X, s=p4[::2, ::2].shape)
    def tmpl(t0, t1): pass
R = dict(model=a.model, res=a.res, npts=a.npts, opencv=HAVE_CV, frames=a.frames)
rs = [load(a.model, c) for c in '012']; npu = ThreadPoolExecutor(3)
def frame_cpu(i): motion(G[seq[i-1]], G[seq[i]]); tmpl(T[seq[i-1]], T[seq[i]])
# serial
t = []; t_cpu = []; t_npu = []
for i in range(1, a.frames + 1):
    t0 = time.perf_counter(); frame_cpu(i); t1 = time.perf_counter(); postprocess(infer(rs[0], T[seq[i]])); t2 = time.perf_counter()
    t.append((t2-t0)*1000); t_cpu.append((t1-t0)*1000); t_npu.append((t2-t1)*1000)
R['serial_frame_ms'] = stats(t); R['serial_cpu_part_ms'] = stats(t_cpu); R['serial_npu_part_ms'] = stats(t_npu); R['serial_fps'] = round(1000/R['serial_frame_ms']['mean'], 1)
print(f"serial    : {R['serial_fps']} fps  frame {R['serial_frame_ms']}  (cpu part {R['serial_cpu_part_ms']['mean']} ms, npu+post {R['serial_npu_part_ms']['mean']} ms)")
# pipelined: NPU(i) overlaps CPU(i+1)
frame_cpu(1); fut = None; t = []; tp = time.perf_counter()
for i in range(1, a.frames + 1):
    t0 = time.perf_counter(); f = npu.submit(lambda k: postprocess(infer(rs[k % 3], T[seq[k]])), i)
    if i < a.frames: frame_cpu(i+1)
    f.result(); t.append((time.perf_counter()-t0)*1000)
R['pipelined_frame_ms'] = stats(t); R['pipelined_fps'] = round(a.frames/(time.perf_counter()-tp), 1)
print(f"pipelined : {R['pipelined_fps']} fps  frame {R['pipelined_frame_ms']}")
# paced at 60 fps with frame dropping (pipelined worker)
period = 1/60; start = time.perf_counter(); done = dropped = 0; late = []; i = 1
while True:
    now = time.perf_counter(); due = int((now - start) / period) + 1     # newest frame that has "arrived"
    if due > a.frames: break
    if due > i: dropped += due - i; i = due
    t0 = time.perf_counter(); f = npu.submit(lambda k: postprocess(infer(rs[k % 3], T[seq[k]])), i); frame_cpu(min(i+1, a.frames)); f.result(); done += 1; late.append((time.perf_counter()-t0)*1000); i += 1
    nxt = start + (i - 1) * period; s = nxt - time.perf_counter()
    if s > 0: time.sleep(s)
R['paced60'] = dict(frames=a.frames, processed=done, dropped=dropped, drop_pct=round(100*dropped/a.frames, 2), frame_ms=stats(late))
print(f"paced 60  : processed {done}/{a.frames}, dropped {dropped} ({R['paced60']['drop_pct']}%)")
# search mode: 2 blocks per frame on cores 0/1 in parallel + motion
t = []
for i in range(1, min(a.frames, 600) + 1):
    t0 = time.perf_counter(); fs = [npu.submit(lambda k, c: postprocess(infer(rs[c], T[seq[k]])), i, c) for c in (0, 1)]; frame_cpu(i); [f.result() for f in fs]; t.append((time.perf_counter()-t0)*1000)
R['search_2blocks_frame_ms'] = stats(t); R['search_fps'] = round(1000/R['search_2blocks_frame_ms']['mean'], 1)
print(f"search    : {R['search_fps']} fps  frame {R['search_2blocks_frame_ms']}")
for r in rs: r.release()
save(f"loop_{os.path.splitext(os.path.basename(a.model))[0]}_{a.res}_{a.npts}pts", R)
