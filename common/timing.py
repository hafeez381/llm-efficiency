"""CUDA-synchronised timer: warm-ups discarded, every repetition kept (spec: report unit and reps)."""
import time


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_fn(fn, warmup=3, reps=10):
    """Return per-repetition wall times in milliseconds for fn(), synchronising before and after."""
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(reps):
        _sync(); t0 = time.perf_counter()
        fn()
        _sync(); out.append((time.perf_counter() - t0) * 1e3)
    return out


class Section:
    """Accumulate synchronised time per named phase: with sec('draft'): ..."""
    def __init__(self, sync=True):
        self.totals, self.sync = {}, sync

    def __call__(self, name):
        sec = self
        class _Ctx:
            def __enter__(self):
                if sec.sync: _sync()
                self.t0 = time.perf_counter()
            def __exit__(self, *a):
                if sec.sync: _sync()
                sec.totals[name] = sec.totals.get(name, 0.0) + (time.perf_counter() - self.t0) * 1e3
        return _Ctx()
