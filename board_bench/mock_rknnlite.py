"""Development stand-in for rknnlite.api.RKNNLite: runs the PyTorch model on CPU (server-side script test only)."""
import numpy as np, torch, os
class RKNNLite:
    NPU_CORE_0, NPU_CORE_1, NPU_CORE_2, NPU_CORE_AUTO, NPU_CORE_0_1_2 = 1, 2, 4, 0, 7
    _m = None
    def __init__(self, verbose=False): pass
    def load_rknn(self, p):
        if RKNNLite._m is None:
            RKNNLite._m = torch.load(os.environ['MOCK_PT'], map_location='cpu', weights_only=False)['model'].float().eval(); torch.set_num_threads(2)
        return 0
    def init_runtime(self, core_mask=0): return 0
    def inference(self, inputs):
        with torch.no_grad(): return [RKNNLite._m(torch.from_numpy(inputs[0]).permute(0, 3, 1, 2).float() / 255)[0].numpy()]
    def release(self): pass
