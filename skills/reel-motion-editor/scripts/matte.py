"""Person matte (who is in front) for text-behind-the-person effects.

Uses the small PP-HumanSeg model in ../models/person_seg.onnx (Apache-2.0, from the OpenCV model zoo), run with
onnxruntime (pip install onnxruntime). The coarse 192x192 mask is upsampled smoothly, its edge band is refined on the
real frame with a colour guided filter when OpenCV has ximgproc, and it is smoothed over time so it does not flicker.

  python3 matte.py frame.jpg out.png      # quick test on one picture
"""
import os, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, '..', 'models', 'person_seg.onnx')


def _box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)


def _ss(x, a, b):
    x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)


def guided(I, p, r=8, eps=2e-3):
    """Grey guided filter (He et al.). I, p float32 0..1, same size."""
    mI, mp = _box(I, r), _box(p, r)
    cIp = _box(I * p, r) - mI * mp; vI = _box(I * I, r) - mI * mI
    a = cIp / (vI + eps); b = mp - a * mI
    return _box(a, r) * I + _box(b, r)


class Matte:
    def __init__(self, smooth=0.55):
        self.net = None; self.sess = None
        try:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(MODEL, providers=['CPUExecutionProvider'])
        except ImportError:
            print('matte: onnxruntime missing (pip install onnxruntime); using OpenCV DNN, edges may be worse')
            self.net = cv2.dnn.readNetFromONNX(MODEL)
        self.prev = None; self.smooth = smooth

    def coarse(self, bgr):
        x = cv2.resize(bgr, (192, 192), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255
        x = ((x - 0.5) / 0.5).transpose(2, 0, 1)[None]
        if self.net is not None:
            self.net.setInput(x); o = self.net.forward()[0]
        else:
            o = self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0][0]
        e = np.exp(o - o.max(0)); return (e[1] / e.sum(0)).astype(np.float32)

    def __call__(self, bgr, reset=False):
        """float32 alpha (H, W) in 0..1 for a BGR uint8 frame."""
        H, W = bgr.shape[:2]
        p = self.coarse(bgr)
        if reset or self.prev is None or self.prev.shape != p.shape: self.prev = p
        else: p = self.prev * self.smooth + p * (1 - self.smooth); self.prev = p
        w2, h2 = W // 2, H // 2
        a = _ss(cv2.resize(p, (w2, h2), interpolation=cv2.INTER_CUBIC), 0.42, 0.58)
        if hasattr(cv2, 'ximgproc'):
            g = cv2.resize(bgr, (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            gf = cv2.ximgproc.guidedFilter(g, a, 10, 4e-3)
            band = np.clip(1 - np.abs(a - 0.5) * 2.4, 0, 1)
            a = np.clip(a * (1 - band) + gf * band, 0, 1)
        a = cv2.GaussianBlur(a, (0, 0), 1.0)
        return cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)

    def low(self, bgr, size=(135, 240)):
        """Quick low-res mask for planning (no smoothing)."""
        return _ss(cv2.resize(self.coarse(bgr), size, interpolation=cv2.INTER_LINEAR), 0.42, 0.58)


if __name__ == '__main__':
    im = cv2.imread(sys.argv[1]); a = Matte()(im, True)
    vis = (im * 0.25).astype(np.uint8); out = (im * a[..., None] + vis * (1 - a[..., None])).astype(np.uint8)
    cv2.imwrite(sys.argv[2], out); print('ok', a.shape, float(a.mean()))
