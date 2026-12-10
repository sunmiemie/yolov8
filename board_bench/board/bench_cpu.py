"""CPU benchmark for the per-frame tracking work: camera-motion estimation, template matching, crop.
Runs the exact pipeline code when OpenCV is importable; always runs numpy-only fallbacks as well.
usage: python3 bench_cpu.py   (run on the big cores: taskset -c 4-7 python3 bench_cpu.py)"""
import time, sys
import numpy as np
from common import stats, save
M = np.load('data/motion.npz'); L = np.load('data/loop_tiles.npz')['tiles']; R = {}
try:
    import cv2; R['opencv'] = cv2.__version__; cv2.setNumThreads(1)
except Exception as e:
    cv2 = None; R['opencv'] = f'missing ({e.__class__.__name__})'
print('OpenCV:', R['opencv'])
def timeit(fn, pairs, reps=1):
    t = []
    for p in pairs:
        t0 = time.perf_counter(); fn(*p); t.append((time.perf_counter() - t0) * 1000)
    return stats(t)
if cv2 is not None:
    def cam_motion(p4, c4, npts=1500):   # identical to run_pipeline_f.py (npts=1500)
        p8, c8 = [cv2.resize(x, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).astype(np.float32) for x in (p4, c4)]
        (sx, sy), resp = cv2.phaseCorrelate(p8, c8)
        def res(dx, dy):
            Mx = np.float32([[1, 0, dx], [0, 1, dy]]); w = cv2.warpAffine(p8, Mx, (p8.shape[1], p8.shape[0])); m = slice(40, -40)
            return float(np.abs(w[m, m] - c8[m, m]).mean())
        if res(-sx, -sy) < res(sx, sy): sx, sy = -sx, -sy
        init = np.array([sx*2, sy*2], np.float32); pts = cv2.goodFeaturesToTrack(p4, npts, 0.005, 6)
        if pts is not None and len(pts) >= 15:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(p4, c4, pts, (pts+init).astype(np.float32), winSize=(21, 21), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            ok = st.ravel() == 1
            if ok.sum() >= 15: cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=1.0)
    def phase_only(p4, c4):
        p8, c8 = [cv2.resize(x, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).astype(np.float32) for x in (p4, c4)]; cv2.phaseCorrelate(p8, c8)
    def tmpl(a, b):
        t = cv2.cvtColor(a[151:169, 151:169], cv2.COLOR_RGB2GRAY); w = cv2.cvtColor(b[71:249, 71:249], cv2.COLOR_RGB2GRAY); cv2.minMaxLoc(cv2.matchTemplate(w, t, cv2.TM_CCOEFF_NORMED))
    for res_name in ('g4k', 'g2k'):
        g = M[res_name]; pairs = [(g[i], g[i+1]) for i in range(len(g)-1)]
        for npts in (1500, 500, 300):
            R[f'cam_motion_{res_name}_{npts}pts'] = timeit(lambda p, c: cam_motion(p, c, npts), pairs); print(f'  cam_motion {res_name} {npts} pts', R[f'cam_motion_{res_name}_{npts}pts'])
        R[f'phase_corr_only_{res_name}'] = timeit(phase_only, pairs); print(f'  phase-correlation only {res_name}', R[f'phase_corr_only_{res_name}'])
    R['template_match'] = timeit(tmpl, [(L[i], L[i+1]) for i in range(len(L)-1)]); print('  template match', R['template_match'])
# numpy-only fallbacks (no OpenCV): FFT phase correlation at the same sizes
def np_phase(a, b):
    A = np.fft.rfft2(a.astype(np.float32)); Bf = np.fft.rfft2(b.astype(np.float32)); X = A * np.conj(Bf); X /= np.abs(X) + 1e-6
    r = np.fft.irfft2(X, s=a.shape); return np.unravel_index(np.argmax(r), r.shape)
for res_name in ('g4k', 'g2k'):
    g = M[res_name][:, ::2, ::2]; pairs = [(g[i], g[i+1]) for i in range(len(g)-1)]
    R[f'numpy_phase_corr_{res_name}_half'] = timeit(np_phase, pairs); print(f'  numpy phase-corr {res_name} (1/8 res)', R[f'numpy_phase_corr_{res_name}_half'])
F = np.zeros((2160, 3840, 3), np.uint8)
R['numpy_crop_320_from_4k'] = timeit(lambda i: np.ascontiguousarray(F[1000:1320, 2000+i:2320+i]), [(i,) for i in range(200)]); print('  crop 320 from 4K frame', R['numpy_crop_320_from_4k'])
Y = np.zeros((2160, 3840), np.uint8)
R['numpy_downscale_4k_to_quarter'] = timeit(lambda y: y.reshape(540, 4, 960, 4).mean(axis=(1, 3)).astype(np.uint8), [(Y,)]*20); print('  numpy 4x downscale of 4K Y plane (RGA would do this)', R['numpy_downscale_4k_to_quarter'])
save('cpu', R); print('saved results/cpu.json')
