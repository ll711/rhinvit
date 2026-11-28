import copy
from pathlib import Path

import yaml


def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path, overrides=None):
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base:
        cfg = _merge(load_config(path.parent / base), cfg)
    if overrides:
        cfg = _merge(cfg, overrides)
    return cfg


def parse_overrides(items):
    """['train.epochs=5', 'model.alpha_init=0.5'] -> nested dict (YAML-typed)."""
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        d = out
        keys = k.split(".")
        for kk in keys[:-1]:
            d = d.setdefault(kk, {})
        val = yaml.safe_load(v)
        if isinstance(val, str):        # YAML 1.1 reads '1e-05' as a string
            try:
                val = float(val)
            except ValueError:
                pass
        d[keys[-1]] = val
    return out
