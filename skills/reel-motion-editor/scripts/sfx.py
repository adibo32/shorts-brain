"""Sound effects synthesised in code (no files, no licences): pop, whoosh, impact, ding, kaching, click, tick_roll,
swipe, scribble, sparkle, bubbles, party, typing, boing. All mono float32 at 48 kHz, peak 1.0."""
import numpy as np

SR = 48000
_rng = np.random.default_rng(3)


def _t(d): return np.arange(int(d * SR)) / SR


def _norm(x):
    m = np.max(np.abs(x)) + 1e-9
    return (x / m).astype(np.float32)


def _band(noise, lo, hi):
    X = np.fft.rfft(noise); f = np.fft.rfftfreq(len(noise), 1 / SR)
    X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, len(noise))


def _sweep_noise(d, f0, f1, bw=0.6):
    """Noise whose band centre glides from f0 to f1 (frame by frame)."""
    n = int(d * SR); out = np.zeros(n); hop = 1024; win = np.hanning(hop * 2)
    for i in range(0, n, hop):
        c = f0 * (f1 / f0) ** (i / max(1, n))
        seg = _band(_rng.standard_normal(hop * 2), c * (1 - bw / 2), c * (1 + bw)) * win
        out[i:i + hop * 2] += seg[:len(out[i:i + hop * 2])]
    return out


def pop():
    t = _t(0.11); f = 900 * np.exp(-t * 28) + 220
    return _norm(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 38))


def bubble():
    t = _t(0.09); f = 300 + 1100 * (t / t[-1]) ** 1.5
    return _norm(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / t[-1]) ** 2)


def bubbles():
    out = np.zeros(int(0.7 * SR))
    for k in range(6):
        s = bubble() * (0.6 + 0.4 * _rng.random()); i = int(k * 0.1 * SR + _rng.integers(0, 2000))
        out[i:i + len(s)] += s[:len(out) - i]
    return _norm(out)


def whoosh(d=0.42):
    x = _sweep_noise(d, 300, 2600); env = np.sin(np.pi * _t(d) / d) ** 2
    return _norm(x * env)


def swipe():
    d = 0.22; return _norm(_sweep_noise(d, 900, 4000, 0.4) * np.sin(np.pi * _t(d) / d) ** 1.5)


def scribble():
    d = 0.45; x = _sweep_noise(d, 1800, 2400, 0.8) * (0.6 + 0.4 * np.sin(2 * np.pi * 14 * _t(d)) ** 2)
    return _norm(x * np.sin(np.pi * _t(d) / d))


def impact():
    t = _t(0.7)
    low = np.sin(2 * np.pi * (48 + 60 * np.exp(-t * 10)) * t) * np.exp(-t * 5.5)
    hit = _band(_rng.standard_normal(len(t)), 80, 2500) * np.exp(-t * 30)
    return _norm(low * 1.0 + hit * 0.5)


def ding():
    t = _t(1.1); x = sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t * dcy) for f, a, dcy in ((1568, 1, 4), (3136, 0.45, 6), (4704, 0.2, 9), (2350, 0.15, 7)))
    return _norm(x * (1 - np.exp(-t * 400)))


def kaching():
    out = np.zeros(int(1.2 * SR))
    for k, tt in enumerate((0.0, 0.07)):
        t = _t(0.12); h = _band(_rng.standard_normal(len(t)), 1500, 9000) * np.exp(-t * 45)
        i = int(tt * SR); out[i:i + len(h)] += h * 0.7
    t = _t(1.0); bell = sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t * d) for f, a, d in ((2093, 1, 3.5), (2637, 0.7, 4), (3136, 0.5, 5), (4186, 0.3, 7)))
    i = int(0.13 * SR); out[i:i + len(bell)] += bell[:len(out) - i]
    return _norm(out)


def click():
    t = _t(0.03); x = _band(_rng.standard_normal(len(t)), 2000, 9000) * np.exp(-t * 300) + 0.5 * np.sin(2 * np.pi * 3200 * t) * np.exp(-t * 200)
    return _norm(x)


def tick():
    t = _t(0.015); return _norm(np.sin(2 * np.pi * 4200 * t) * np.exp(-t * 500))


def tick_roll(d=0.85):
    out = np.zeros(int(d * SR)); s = tick(); k = 0.0; step = 0.045
    while k < d - 0.02:
        i = int(k * SR); out[i:i + len(s)] += s[:len(out) - i] * 0.8; step *= 1.06; k += step
    return _norm(out)


def sparkle():
    out = np.zeros(int(0.8 * SR))
    for k in range(12):
        f = _rng.uniform(2800, 7000); t = _t(0.18); s = np.sin(2 * np.pi * f * t) * np.exp(-t * 30)
        i = int(_rng.uniform(0, 0.6) * SR); out[i:i + len(s)] += s * _rng.uniform(0.4, 1)
    return _norm(out)


def party():
    out = np.zeros(int(1.0 * SR)); p = impact()[:int(0.25 * SR)] * 0.5
    out[:len(p)] += p; s = sparkle(); out[int(0.05 * SR):int(0.05 * SR) + len(s)] += s[:len(out) - int(0.05 * SR)] * 0.8
    return _norm(out)


def typing(d=1.2):
    out = np.zeros(int(d * SR)); c = click(); k = 0.0
    while k < d - 0.04:
        i = int(k * SR); out[i:i + len(c)] += c[:len(out) - i] * _rng.uniform(0.4, 0.9); k += _rng.uniform(0.06, 0.13)
    return _norm(out)


def boing():
    t = _t(0.45); f = 180 + 260 * np.exp(-t * 6) * (1 + 0.5 * np.sin(2 * np.pi * 9 * t))
    return _norm(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 5))


LIB = {'pop': pop, 'bubble': bubble, 'bubbles': bubbles, 'whoosh': whoosh, 'swipe': swipe, 'scribble': scribble, 'impact': impact,
       'ding': ding, 'kaching': kaching, 'click': click, 'tick': tick, 'tick_roll': tick_roll, 'sparkle': sparkle, 'party': party,
       'typing': typing, 'boing': boing}


def make(name):
    if name not in LIB: raise SystemExit(f'unknown sound "{name}". Choose from: {", ".join(sorted(LIB))}')
    return LIB[name]()
