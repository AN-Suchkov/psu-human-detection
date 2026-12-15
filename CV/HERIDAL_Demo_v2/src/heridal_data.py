"""HERIDAL VOC audit, scene split and lossless tiles. No GT-driven inference grid."""
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from experiment import fingerprint, read_json, sha256, verify_manifest, write_json


def starts(length, tile, overlap):
    if tile <= 0 or not 0 <= overlap < 1:
        raise ValueError("Некорректные tile/overlap")
    last = max(0, length-tile)
    return sorted(set(list(range(0, last+1, max(1, round(tile*(1-overlap))))) + [last]))


def grid(width, height, tile, overlap):
    return [(x, y, min(x+tile, width), min(y+tile, height))
            for y in starts(height, tile, overlap) for x in starts(width, tile, overlap)]


def read_voc(path, width, height, origin=1, size_policy="strict"):
    root = ET.parse(path).getroot()
    size = root.find("size")
    if size_policy not in ("strict","actual_with_audit"):
        raise ValueError(f"Неизвестная политика размеров XML: {size_policy}")
    if size_policy == "strict" and size is not None and (int(size.findtext("width")), int(size.findtext("height"))) != (width, height):
        raise ValueError(f"Размер XML не совпадает с изображением: {path}")
    boxes = []
    for obj in root.findall("object"):
        if obj.findtext("name", "").strip().lower() != "person":
            raise ValueError(f"Неизвестный класс в {path}")
        if int(obj.findtext("difficult", "0")):
            raise ValueError(f"Требуется явная методика difficult: {path}")
        box = obj.find("bndbox")
        x1, y1, x2, y2 = [float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        # Optional standard VOC inclusive -> zero-based; this HERIDAL copy uses origin=0.
        x1, y1 = x1-origin, y1-origin
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Некорректная рамка {(x1,y1,x2,y2)}: {path}")
        boxes.append([x1, y1, x2, y2])
    return boxes


def tile_boxes(boxes, rect, min_visibility):
    """Reject a tile with ANY discarded visible person; never label a fragment background."""
    x, y, x2, y2 = rect
    result = []
    for a, b, c, d in boxes:
        left, top, right, bottom = max(a, x), max(b, y), min(c, x2), min(d, y2)
        if right <= left or bottom <= top:
            continue
        visible = (right-left)*(bottom-top)/((c-a)*(d-b))
        if visible < min_visibility:
            return None
        result.append([left-x, top-y, right-x, bottom-y])
    return result


def scene(stem):
    stem = re.sub(r"^(train|test|val)_", "", stem, flags=re.I)
    # HERIDAL identifiers are e.g. train_BLI_0001. Conservative whole-site grouping.
    value = re.sub(r"[_-]?\d+$", "", stem)
    if not value or value == stem:
        raise ValueError(f"Не удалось определить сцену {stem}; задайте groups_file")
    return value.upper()


def scan(images_dir, labels_dir, origin, groups, size_policy="strict"):
    from cvlib import as_np, list_images
    paths = list_images(images_dir)
    if not paths:
        raise ValueError(f"Нет изображений: {images_dir}")
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("Повторяющиеся имена изображений")
    labels = {p.stem: p for p in Path(labels_dir).glob("*.xml")}
    if set(labels) != {p.stem for p in paths}:
        raise ValueError(f"Непарные изображения/XML: {images_dir}")
    rows = []
    for index,path in enumerate(paths,1):
        image = as_np(path)
        h, w = image.shape[:2]
        xml = labels[path.stem]
        size = ET.parse(xml).getroot().find("size")
        declared = [int(size.findtext("width")),int(size.findtext("height"))] if size is not None else None
        # Decoded pixel identity also catches metadata-only differences in duplicates.
        import hashlib
        rows.append(dict(id=path.stem, image=str(path.resolve()), annotation=str(xml.resolve()),
                         image_sha256=sha256(path), annotation_sha256=sha256(xml),
                         pixels_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                         width=w, height=h, xml_declared_size=declared,
                         xml_size_mismatch=declared is not None and declared != [w,h],
                         boxes=read_voc(xml, w, h, origin,size_policy),
                         group=groups.get(path.stem) or scene(path.stem)))
        if index % 100 == 0:
            print(f"Аудит исходных снимков: {index}/{len(paths)}",flush=True)
    return rows


def prepare(cfg):
    import cv2
    import numpy as np
    import yaml
    from cvlib import as_np, list_images
    output = Path(cfg["prepared"])
    if output.exists():
        raise FileExistsError(f"Подготовленные данные уже существуют: {output}; используйте новый prepared")
    source, test = Path(cfg["source"]), Path(cfg["test_source"])
    groups = read_json(cfg["groups_file"]) if cfg.get("groups_file") else {}
    split_dir = source / "ImageSets/Main"
    official = {}
    for kind in ("train","val"):
        path = split_dir / f"{kind}.txt"
        official[kind] = set(path.read_text().split()) if path.exists() else set()
    expected = official["train"] | official["val"]
    actual = {p.stem for p in list_images(source/"JPEGImages")}
    if expected and actual != expected:
        raise ValueError(f"Загрузка train не завершена или состав отличается от ImageSets: отсутствует {len(expected-actual)}, лишних {len(actual-expected)}")
    official_test = split_dir/"test.txt"
    if official_test.exists():
        expected_test = set(official_test.read_text().split())
        actual_test = {p.stem for p in list_images(test/"images")}
        if actual_test != expected_test:
            raise ValueError("Состав test отличается от официального ImageSets/Main/test.txt")
    audit_settings = dict(source=str(source),test=str(test),origin=cfg["voc_origin"],groups=groups,
                          size_policy=cfg["xml_size_policy"])
    scan_path = output.parent/"heridal_source_audit.json"
    cached = read_json(scan_path) if scan_path.exists() else None
    if cached and cached["settings"] == audit_settings:
        verify_manifest(cached)
        train = [r for r in cached["images"] if r["source_partition"] == "training"]
        testing = [r for r in cached["images"] if r["source_partition"] == "test"]
        print("Повторно использован проверенный аудит исходных файлов",flush=True)
    else:
        train = scan(source / "JPEGImages", source / "Annotations", cfg["voc_origin"], groups,cfg["xml_size_policy"])
        testing = scan(test / "images", test / "labels", cfg["voc_origin"], groups,cfg["xml_size_policy"])
        for r in train:
            r["source_partition"] = "training"
        for r in testing:
            r["source_partition"] = "test"
        cached = dict(settings=audit_settings,images=train+testing)
        cached["identity"] = fingerprint(cached)
        write_json(scan_path,cached)
    aliases = cfg.get("scene_aliases",{})
    for row in train+testing:
        row["group"] = aliases.get(row["group"],row["group"])
    # Test membership comes from the official test archive names, never from random sampling.
    if any(not r["id"].startswith("test_") for r in testing):
        raise ValueError("Test содержит снимки без официального test_ префикса")
    if any(r["id"].startswith("test_") for r in train):
        raise ValueError("Test обнаружен в исходных обучающих данных")
    seen,duplicate_groups = {},{}
    for row in train+testing:
        digest = row["pixels_sha256"]
        duplicate_groups.setdefault(digest,[]).append(row)
    duplicates = [[dict(id=r["id"],source=r["source_partition"],group=r["group"]) for r in rows]
                  for rows in duplicate_groups.values() if len(rows)>1]
    policy = cfg.get("test_leakage_policy","error")
    if policy not in ("error","exclude_sites"):
        raise ValueError(f"Неизвестная политика утечки: {policy}")
    if policy == "error" and duplicates:
        raise ValueError(f"Дубликат снимка: {duplicates[0]}")
    banned_groups = {r["group"] for r in testing} if policy == "exclude_sites" else set()
    if policy == "exclude_sites":
        # A renamed test copy also quarantines its entire training capture site.
        for rows in duplicate_groups.values():
            if any(r["source_partition"] == "test" for r in rows):
                banned_groups.update(r["group"] for r in rows if r["source_partition"] == "training")
    excluded = [dict(r,reason="test-related site quarantine") for r in train if r["group"] in banned_groups]
    train = [r for r in train if r["group"] not in banned_groups]
    for row in train+testing:
        digest = row["pixels_sha256"]
        if digest in seen:
            raise ValueError(f"Дубликат остался после карантина: {row['id']} / {seen[digest]}")
        seen[digest] = row["id"]
    print(f"Карантин test-площадок: {len(excluded)} исходников; осталось train/val: {len(train)}",flush=True)
    explicit_val = [r for r in train if r["id"] in official["val"] or r["id"].startswith("val_")]
    rng = random.Random(cfg["seed"])
    official_group_overlap = {r["group"] for r in explicit_val} & {r["group"] for r in train if r["id"] in official["train"]}
    use_official = bool(explicit_val) and not official_group_overlap
    if use_official:
        val_groups = {r["group"] for r in explicit_val}
    else:
        scenes = sorted({r["group"] for r in train})
        if len(scenes) < 2:
            raise ValueError("Для независимого val нужны минимум две группы сцен")
        rng.shuffle(scenes)
        # Closest feasible whole-site subset; a greedy prefix can overshoot badly.
        possible = {0:()}
        for g in scenes:
            count = sum(r["group"] == g for r in train)
            for size,selection in list(possible.items()):
                possible.setdefault(size+count,selection+(g,))
        size = min((n for n in possible if 0<n<len(train)),
                   key=lambda n:(abs(n-len(train)*cfg["val_fraction"]),n))
        val_groups = set(possible[size])
    for row in train:
        row["split"] = "val" if row["group"] in val_groups else "train"
    for row in testing:
        row["split"] = "test"
    manifest = dict(schema=1, config=cfg, source_url="https://zenodo.org/records/5662351",
                    source_download_audit=read_json(source/"download_audit.json") if (source/"download_audit.json").exists() else None,
                    source_audit_identity=cached["identity"],duplicates=duplicates,
                    excluded_test_related=excluded, test_site_quarantine=sorted(banned_groups),
                    official_split_used=use_official, official_split_shared_groups=sorted(official_group_overlap),
                    coordinate_system="zero-based half-open xyxy", voc_origin=cfg["voc_origin"],
                    grouping="whole site prefix, or explicit groups_file; test is historical official holdout",
                    images=train+testing)
    manifest["identity"] = fingerprint(manifest)
    # Freeze original membership BEFORE producing any derivative files.
    write_json(output / "manifest.json", manifest)
    tiles, rejected = [], []
    for row in train:
        for i, rect in enumerate(grid(row["width"], row["height"], cfg["tile"], cfg["overlap"])):
            boxes = tile_boxes(row["boxes"], rect, cfg["min_visibility"])
            tile = dict(source=row["id"], split=row["split"], index=i, rect=rect, boxes=boxes)
            if boxes is None:
                rejected.append(tile)
            else:
                tiles.append(tile)
    positive = sum(bool(t["boxes"]) for t in tiles if t["split"] == "train")
    empty = [t for t in tiles if t["split"] == "train" and not t["boxes"]]
    rng.shuffle(empty)
    keep = {(t["source"], t["index"]) for t in empty[:max(1, round(positive*cfg["empty_ratio"]))]}
    tiles = [t for t in tiles if t["split"] != "train" or t["boxes"] or (t["source"], t["index"]) in keep]
    by_id = {r["id"]: r for r in train}
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (output / kind / split).mkdir(parents=True, exist_ok=True)
    current, image = None, None
    print(f"Нарезка: {len(tiles)} тайлов; исключено частичных: {len(rejected)}",flush=True)
    for tile_index,t in enumerate(tiles,1):
        if current != t["source"]:
            current, image = t["source"], as_np(by_id[t["source"]]["image"])
        x, y, x2, y2 = t["rect"]
        canvas = np.full((cfg["tile"], cfg["tile"], 3), 114, dtype=np.uint8)
        canvas[:y2-y, :x2-x] = image[y:y2, x:x2]
        name = f"{t['source']}_{t['index']:03d}"
        cv2.imencode(".png", canvas)[1].tofile(output / "images" / t["split"] / (name+".png"))
        lines = []
        for a,b,c,d in t["boxes"]:
            lines.append(f"0 {(a+c)/2/cfg['tile']:.9f} {(b+d)/2/cfg['tile']:.9f} {(c-a)/cfg['tile']:.9f} {(d-b)/cfg['tile']:.9f}")
        (output / "labels" / t["split"] / (name+".txt")).write_text("\n".join(lines), encoding="utf-8")
        if tile_index % 250 == 0:
            print(f"Сохранены тайлы: {tile_index}/{len(tiles)}",flush=True)
    mismatched = [dict(id=r["id"],declared=r["xml_declared_size"],actual=[r["width"],r["height"]]) for r in train+testing if r["xml_size_mismatch"]]
    write_json(output / "audit.json", dict(tiles=tiles, rejected_partial=rejected,xml_size_mismatches=mismatched,
               duplicates=duplicates,excluded_test_related=[r["id"] for r in excluded],
               test_site_quarantine=sorted(banned_groups),
               xml_size_missing=[r["id"] for r in train+testing if r["xml_declared_size"] is None],
               splits={s: sum(r["split"] == s for r in manifest["images"]) for s in ("train","val","test")},
               possible_related_test_sites=sorted({r["group"] for r in testing} & {r["group"] for r in train})))
    (output / "dataset.yaml").write_text(yaml.safe_dump(dict(path=str(output.resolve()),
        train="images/train", val="images/val", names={0: "person"}), allow_unicode=True), encoding="utf-8")
    write_json(output / "ready.json", dict(manifest=manifest["identity"], tiles=len(tiles)))
    print(f"Аудит размеров XML: {len(mismatched)} несовпадений; использованы реальные размеры без изменения bbox")
    return manifest
