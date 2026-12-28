import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def finite_number(value, name, low=None, high=None):
    value = float(value)
    if (
        not math.isfinite(value)
        or (low is not None and value < low)
        or (high is not None and value > high)
    ):
        raise ValueError(f"{name} must be finite and within [{low}, {high}].")
    return value


def ensure_models():
    """Restore split model files atomically and verify each digest."""
    import hashlib
    import tempfile
    import shutil

    for name, digest in read_json(ROOT / "config/parts.json").items():
        target = ROOT / name
        if (
            target.exists()
            and hashlib.sha256(target.read_bytes()).hexdigest() == digest
        ):
            continue
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            out = Path(tmp) / target.name
            with out.open("wb") as dest:
                for part in sorted(target.parent.glob(target.name + ".part*")):
                    with part.open("rb") as src:
                        shutil.copyfileobj(src, dest)
            if hashlib.sha256(out.read_bytes()).hexdigest() != digest:
                raise ValueError("Incomplete model download: " + name)
            out.replace(target)
