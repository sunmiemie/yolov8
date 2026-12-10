"""Convert the ONNX model to RKNN for RK3588 (run on the PC/WSL that has rknn-toolkit2 2.3.2, in this folder).
Builds an INT8 model (calibrated on calib/*.jpg) and an FP16 model, then checks both in the PC simulator
against the FP32 reference on 145 held-out test tiles.
usage: python3 convert_rknn.py            (add --no-sim to skip the simulator check)"""
import json, sys
import numpy as np
from rknn.api import RKNN
from common import postprocess, eval_dets
def build(quant, out):
    r = RKNN(verbose=False)
    r.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform='rk3588', quantized_algorithm='normal', quantized_method='channel', optimization_level=3)
    assert r.load_onnx(model='ly_p2_320.onnx') == 0, 'load_onnx failed'
    assert r.build(do_quantization=quant, dataset='calib/dataset.txt' if quant else None) == 0, 'build failed'
    assert r.export_rknn(out) == 0, 'export failed'; print('exported', out); return r
D = np.load('test_tiles.npz'); tiles = D['tiles']; ref = json.load(open('test_ref.json')); res = {}
for quant, out in ((True, 'ly_p2_320_int8.rknn'), (False, 'ly_p2_320_fp16.rknn')):
    r = build(quant, out)
    if '--no-sim' not in sys.argv:
        assert r.init_runtime() == 0          # PC simulator
        dets = [postprocess(r.inference(inputs=[t[None]], data_format='nhwc')[0], conf=0.05) for t in tiles]
        res[out] = eval_dets(dets, ref)
        print(out, json.dumps(res[out]['per_bin'], ensure_ascii=False))
    r.release()
res['fp32_reference'] = eval_dets(ref['dets'], ref)
json.dump(res, open('sim_eval.json', 'w'), indent=1, ensure_ascii=False); print('saved sim_eval.json  ->  copy *.rknn to board/model/')
