"""Small shared helpers for reproducible HERIDAL experiments."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PIPELINE_VERSION = "heridal-tiles-v1"
os.environ.setdefault("YOLO_CONFIG_DIR",str(ROOT/".ultralytics"))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """Commit a complete JSON document; an interrupted write leaves the old one intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def load_config(path):
    import yaml
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("source", "test_source", "prepared", "runs"):
        cfg[key] = str((ROOT / cfg[key]).resolve())
    if cfg.get("groups_file"):
        cfg["groups_file"] = str((ROOT / cfg["groups_file"]).resolve())
    return cfg


def verify_manifest(manifest, required_splits=None):
    """Fail if source bytes changed after the split was frozen."""
    original = {k:v for k,v in manifest.items() if k != "identity"}
    if fingerprint(original) != manifest["identity"]:
        raise ValueError("Изменился сам manifest; подготовьте данные заново")
    for row in manifest["images"]:
        if required_splits is not None and row.get("split") not in required_splits:
            continue
        for key in ("image", "annotation"):
            if sha256(row[key]) != row[key + "_sha256"]:
                raise ValueError(f"Изменились данные manifest: {row[key]}")


def verify_training_tiles(prepared):
    prepared=Path(prepared)
    path=prepared/"derived_manifest.json"
    if path.exists():
        record=read_json(path)
        if fingerprint(record["files"]) != record["identity"]:
            raise ValueError("Изменился manifest тайлов")
        for row in record["files"]:
            if sha256(prepared/row["path"]) != row["sha256"]:
                raise ValueError(f"Изменились обучающие тайлы: {row['path']}")


def load_package(path):
    path = Path(path).resolve()
    p = read_json(path)
    if p["pipeline_version"] != PIPELINE_VERSION:
        raise ValueError("Несовместимая версия обработки пакета")
    weights = (path.parent / p["weights"]).resolve()
    if sha256(weights) != p["weights_sha256"]:
        raise ValueError("Контрольная сумма весов не совпала с пакетом")
    p["weights_path"] = str(weights)
    return p
