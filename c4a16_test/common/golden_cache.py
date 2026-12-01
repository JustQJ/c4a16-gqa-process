"""Versioned, atomic reference and result cache."""

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..quant_flash_attn_paramset_common import DEFAULT_KV_LAYOUT, DEFAULT_SCALE_DTYPE

CACHE_VERSION = 1


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def input_recipe(case, profile):
    # TND/N2TGD only affected the source Q scale representation. The logical
    # tensors and the reference are shared when the effective lengths match.
    fields = asdict(case)
    for key in ("name", "suite", "kind", "model", "tp", "source_q_scale_layout", "performance",
                "max_q", "max_kv", "mask", "lse", "kv_layout"):
        fields.pop(key)
    if case.scale_dtype == DEFAULT_SCALE_DTYPE:
        fields.pop("scale_dtype")
    fields["used_q"] = case.q_lengths
    return dict(version=CACHE_VERSION, profile=profile, fields=fields)


def cache_run_slot(cache, suite, name, profile, mode, layout, scale_dtype=DEFAULT_SCALE_DTYPE):
    slot = cache / "runs" / suite / name / profile / mode
    if layout != DEFAULT_KV_LAYOUT:
        slot /= layout
    return slot if scale_dtype == DEFAULT_SCALE_DTYPE else slot / scale_dtype


def _atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def save_json(path, obj):
    _atomic(Path(path), lambda stream: stream.write(
        (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()))


def save_tensor(path, identity, values):
    import torch
    _atomic(Path(path), lambda stream: torch.save(dict(identity=identity, values=values), stream))


def load_tensor(path, identity):
    import torch
    data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if data["identity"] != identity:
        raise ValueError(f"Stale tensor cache: {path}")
    return tuple(data["values"])
