import argparse
import gc
import hashlib
import inspect
import json
import os
import platform
import shutil
import sqlite3
import sys
import time
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata

import networkx as nx
import numpy as np
import pandas as pd

PROJECT = r"E:\code\cv_practice\projects\imc2025"
THIRD_PARTY = os.path.join(PROJECT, "third_party")
sys.path.insert(0, THIRD_PARTY)

import h5py
import kornia.feature as KF
import pycolmap
import torch
from lightglue import ALIKED
from lightglue.utils import load_image
from tqdm import tqdm

from database import COLMAPDatabase, pair_id_to_image_ids
from h5_to_db import add_keypoints, add_matches
import metric


CACHE_SCHEMA_VERSION = "imc-cache-v1"
DETECTION_THRESHOLD = 0.01
LIGHTGLUE_WIDTH_CONFIDENCE = -1
LIGHTGLUE_DEPTH_CONFIDENCE = -1
FEATURE_CACHE_FILES = ("keypoints.h5", "descriptors.h5")
MATCH_CACHE_FILES = ("matches.h5",)
CACHE_README = """IMC local pipeline cache (run_local.py)
=======================================
Layout:
  features/<feature_key>/{keypoints.h5,descriptors.h5,manifest.json}
  matches/<match_key>/{matches.h5,manifest.json}
  quarantine/<stage>/...   # invalid entries moved aside on rewrite

Keys are SHA-256 of canonical JSON configuration + input fingerprints.
Entries are read-only on hit and published by atomic directory rename on miss.
See each manifest.json for key_fields, output sizes/SHA-256, stats and versions.
"""


def _canonical_json_bytes(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _canonical_sha256(obj):
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def _sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _source_sha256(fn):
    try:
        return hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()
    except Exception:
        return "unavailable"


def _package_version(dist_name, module=None):
    try:
        return importlib_metadata.version(dist_name)
    except Exception:
        version = getattr(module, "__version__", None) if module is not None else None
        return str(version) if version is not None else "unknown"


def _cache_versions():
    return {
        "lightglue": _package_version("lightglue"),
        "kornia": _package_version("kornia", KF),
        "torch": _package_version("torch", torch),
        "h5py": _package_version("h5py", h5py),
        "numpy": _package_version("numpy", np),
    }


def _manifest_dependencies():
    deps = _cache_versions()
    deps["python"] = platform.python_version()
    deps["pycolmap"] = _package_version("pycolmap", pycolmap)
    return deps


def _matcher_conf(device):
    return {
        "width_confidence": LIGHTGLUE_WIDTH_CONFIDENCE,
        "depth_confidence": LIGHTGLUE_DEPTH_CONFIDENCE,
        "mp": True if "cuda" in str(device) else False,
    }


def _aliked_model_info():
    info = {"name": "ALIKED", "class": f"{ALIKED.__module__}.{ALIKED.__qualname__}"}
    try:
        conf = getattr(ALIKED, "default_conf", {}) or {}
        model_name = conf.get("model_name", "aliked-n16")
        info["model_name"] = model_name
        ckpt = os.path.join(torch.hub.get_dir(), "checkpoints", f"{model_name}.pth")
        if os.path.isfile(ckpt):
            info["weights_file"] = os.path.basename(ckpt)
            info["weights_size"] = int(os.path.getsize(ckpt))
            info["weights_sha256"] = _sha256_file(ckpt)
    except Exception:
        pass
    return info


def _image_fingerprints(images):
    fps = []
    for path in images:
        st = os.stat(path)
        fps.append({
            "name": os.path.basename(path),
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "sha256": _sha256_file(path),
        })
    return fps


def _build_feature_key_fields(args, image_fps):
    device = str(args.device)
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "stage": "features",
        "dataset": args.dataset,
        "image_manifest_sha256": _canonical_sha256(image_fps),
        "ordered_images": image_fps,
        "num_features": int(args.num_features),
        "resize_to": int(args.resize_to),
        "detection_threshold": DETECTION_THRESHOLD,
        "device_type": "cuda" if "cuda" in device else "cpu",
        "device": device,
        "model": _aliked_model_info(),
        "detector_code_sha256": _source_sha256(detect_aliked),
        "dependency_versions": _cache_versions(),
    }


def _build_match_key_fields(args, images, index_pairs, feature_key, pair_kind="exhaustive"):
    pair_entries = [
        [int(i), int(j), os.path.basename(images[i]), os.path.basename(images[j])]
        for i, j in index_pairs
    ]
    device = str(args.device)
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "stage": "matches",
        "dataset": args.dataset,
        "feature_key": feature_key,
        "min_matches": int(args.min_matches),
        "matcher": {
            "name": "kornia.feature.LightGlueMatcher",
            "features": "aliked",
            "config": _matcher_conf(args.device),
            "device": device,
            "device_type": "cuda" if "cuda" in device else "cpu",
        },
        "pairs": {
            "kind": pair_kind,
            "count": len(pair_entries),
            "pair_list_sha256": _canonical_sha256(pair_entries),
        },
        "matcher_code_sha256": _source_sha256(match_with_lightglue),
        "dependency_versions": _cache_versions(),
    }


def _h5_feature_stats(feature_dir):
    kp_path = os.path.join(feature_dir, "keypoints.h5")
    desc_path = os.path.join(feature_dir, "descriptors.h5")
    with h5py.File(kp_path, "r") as f_kp, h5py.File(desc_path, "r") as f_desc:
        kp_keys = list(f_kp.keys())
        desc_keys = list(f_desc.keys())
        if kp_keys != desc_keys:
            raise ValueError("keypoints.h5 and descriptors.h5 image keys differ")
        counts = [int(f_kp[key].shape[0]) for key in kp_keys]
        desc_counts = [int(f_desc[key].shape[0]) for key in desc_keys]
        if counts != desc_counts:
            raise ValueError("keypoints.h5 and descriptors.h5 row counts differ")
        kp_dims = sorted({int(f_kp[key].shape[1]) for key in kp_keys if f_kp[key].ndim == 2})
        desc_dims = sorted({int(f_desc[key].shape[1]) for key in desc_keys if f_desc[key].ndim == 2})
        kp_dtypes = sorted({str(f_kp[key].dtype) for key in kp_keys})
        desc_dtypes = sorted({str(f_desc[key].dtype) for key in desc_keys})
    return {
        "n_images": len(kp_keys),
        "total_keypoints": int(sum(counts)),
        "total_descriptors": int(sum(desc_counts)),
        "per_image_min": int(min(counts)) if counts else 0,
        "per_image_max": int(max(counts)) if counts else 0,
        "keypoint_dims": kp_dims,
        "descriptor_dims": desc_dims,
        "keypoints_dtypes": kp_dtypes,
        "descriptors_dtypes": desc_dtypes,
        "image_keys_order": kp_keys,
    }


def _h5_match_stats(feature_dir):
    path = os.path.join(feature_dir, "matches.h5")
    counts = []
    dtypes = set()
    with h5py.File(path, "r") as f_match:
        for key1 in f_match.keys():
            group = f_match[key1]
            if not isinstance(group, h5py.Group):
                raise ValueError(f"matches.h5 key {key1} is not a group")
            for key2 in group.keys():
                ds = group[key2]
                if not isinstance(ds, h5py.Dataset) or ds.ndim != 2 or ds.shape[1] != 2:
                    raise ValueError(f"matches.h5[{key1}/{key2}] has unexpected shape/type")
                counts.append(int(ds.shape[0]))
                dtypes.add(str(ds.dtype))
    return {
        "stored_pairs": len(counts),
        "total_matches": int(sum(counts)),
        "per_pair_min": int(min(counts)) if counts else 0,
        "per_pair_max": int(max(counts)) if counts else 0,
        "match_dtypes": sorted(dtypes),
    }


def _validate_cache_entry(stage, key, key_fields, entry_dir, output_names):
    if not os.path.isdir(entry_dir):
        return None, "not_found"
    manifest_path = os.path.join(entry_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        return None, "missing_manifest"
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception as exc:
        return None, f"invalid_manifest:{exc}"
    if not isinstance(manifest, dict):
        return None, "invalid_manifest:not_object"
    if manifest.get("schema_version") != CACHE_SCHEMA_VERSION:
        return None, "schema_version_mismatch"
    if manifest.get("stage") != stage:
        return None, "stage_mismatch"
    if manifest.get("key") != key:
        return None, "key_mismatch"
    manifest_fields = manifest.get("key_fields")
    if (not isinstance(manifest_fields, dict) or manifest_fields != key_fields
            or _canonical_sha256(manifest_fields) != key):
        return None, "key_fields_mismatch"
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        return None, "missing_outputs"
    for name in output_names:
        info = outputs.get(name)
        if not isinstance(info, dict):
            return None, f"missing_output_meta:{name}"
        size = info.get("size")
        sha = info.get("sha256")
        if (not isinstance(size, int) or isinstance(size, bool)
                or not isinstance(sha, str) or len(sha) != 64):
            return None, f"bad_output_meta:{name}"
        path = os.path.join(entry_dir, name)
        if not os.path.isfile(path):
            return None, f"missing_output:{name}"
        try:
            if os.path.getsize(path) != size:
                return None, f"size_mismatch:{name}"
            if _sha256_file(path) != sha:
                return None, f"sha256_mismatch:{name}"
        except OSError as exc:
            return None, f"unreadable_output:{name}:{exc}"
    stats = manifest.get("stats")
    if not isinstance(stats, dict):
        return None, "missing_stats"
    required = (("n_images", "total_keypoints") if stage == "features"
                else ("stored_pairs", "total_matches"))
    for field in required:
        value = stats.get(field)
        if not isinstance(value, int) or isinstance(value, bool):
            return None, f"bad_stats:{field}"
    # Cross-check manifest stats against the validated h5 outputs (cheap shape scan).
    try:
        actual_stats = (_h5_feature_stats(entry_dir) if stage == "features"
                        else _h5_match_stats(entry_dir))
    except Exception as exc:
        return None, f"h5_inspect_failed:{exc}"
    for field in required:
        if stats.get(field) != actual_stats.get(field):
            return None, f"stats_mismatch:{field}"
    return manifest, "ok"


def _atomic_copy(src, dst):
    tmp = f"{dst}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


class CacheStore:
    def __init__(self, root):
        self.root = root
        self.stage_dirs = {
            "features": os.path.join(root, "features"),
            "matches": os.path.join(root, "matches"),
        }

    def entry_dir(self, stage, key):
        return os.path.join(self.stage_dirs[stage], key)

    def try_materialize(self, stage, key, key_fields, output_names, dest_dir):
        entry_dir = self.entry_dir(stage, key)
        try:
            manifest, reason = _validate_cache_entry(
                stage, key, key_fields, entry_dir, output_names
            )
        except Exception as exc:
            return None, f"validation_error:{exc}"
        if manifest is None:
            return None, reason
        try:
            for name in output_names:
                info = manifest["outputs"][name]
                dst = os.path.join(dest_dir, name)
                _atomic_copy(os.path.join(entry_dir, name), dst)
                if (os.path.getsize(dst) != info["size"]
                        or _sha256_file(dst) != info["sha256"]):
                    raise IOError(f"copy verification failed for {name}")
        except Exception as exc:
            return None, f"materialize_failed:{exc}"
        return manifest, "ok"


def _cache_open(cache_dir, feature_dir):
    try:
        root = os.path.abspath(cache_dir)
        feature_abs = os.path.abspath(feature_dir)
        root_norm = os.path.normcase(root)
        feature_norm = os.path.normcase(feature_abs)
        try:
            common = os.path.commonpath([root_norm, feature_norm])
        except ValueError:
            common = ""
        if common == feature_norm:
            print(f"WARNING: cache disabled: cache_dir {cache_dir} is inside "
                  f"feature_dir {feature_dir}; --clean must not remove cache")
            return None
        os.makedirs(os.path.join(root, "features"), exist_ok=True)
        os.makedirs(os.path.join(root, "matches"), exist_ok=True)
        readme_path = os.path.join(root, "README.txt")
        if not os.path.exists(readme_path):
            tmp = f"{readme_path}.tmp.{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(CACHE_README)
            os.replace(tmp, readme_path)
        print(f"[cache] enabled dir={cache_dir}")
        return CacheStore(root)
    except Exception as exc:
        print(f"WARNING: cache disabled ({cache_dir}): {exc}")
        return None


def _cache_provenance(args, feature_dir):
    return {
        "dataset": args.dataset,
        "workdir": args.workdir,
        "feature_dir": feature_dir,
        "cache_dir": args.cache_dir,
        "device": str(args.device),
        "cpu_threads": int(args.cpu_threads),
        "gpu_pace": float(args.gpu_pace),
        "cluster_mode": args.cluster_mode,
        "min_modularity": float(args.min_modularity),
        "map_selection": args.map_selection,
        "skip_score": bool(args.skip_score),
    }


def _store_cache_entry(store, stage, key, key_fields, src_dir, output_names,
                       stats, provenance):
    parent = store.stage_dirs[stage]
    final_dir = store.entry_dir(stage, key)
    tmp_dir = os.path.join(
        parent, f".tmp-{stage}-{key[:12]}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    )
    try:
        os.makedirs(tmp_dir, exist_ok=False)
        outputs = {}
        for name in output_names:
            src = os.path.join(src_dir, name)
            if not os.path.isfile(src):
                raise FileNotFoundError(src)
            dst = os.path.join(tmp_dir, name)
            shutil.copyfile(src, dst)
            outputs[name] = {
                "size": int(os.path.getsize(dst)),
                "sha256": _sha256_file(dst),
            }
        script_path = os.path.abspath(__file__)
        manifest = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "stage": stage,
            "key": key,
            "key_fields": key_fields,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "created_by": {
                "script": os.path.basename(script_path),
                "script_sha256": (_sha256_file(script_path) if os.path.isfile(script_path)
                                   else "unknown"),
                "python": platform.python_version(),
            },
            "provenance": provenance,
            "dependencies": _manifest_dependencies(),
            "outputs": outputs,
            "stats": stats,
        }
        with open(os.path.join(tmp_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True, ensure_ascii=False)
            f.write("\n")
        verified, reason = _validate_cache_entry(
            stage, key, key_fields, tmp_dir, output_names
        )
        if verified is None:
            raise RuntimeError(f"staged entry failed validation: {reason}")
        if os.path.exists(final_dir):
            existing, _ = _validate_cache_entry(
                stage, key, key_fields, final_dir, output_names
            )
            if existing is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                return existing
            quarantine_dir = os.path.join(store.root, "quarantine", stage)
            os.makedirs(quarantine_dir, exist_ok=True)
            qpath = os.path.join(
                quarantine_dir, f"{key}-{int(time.time() * 1000)}-{os.getpid()}"
            )
            try:
                os.replace(final_dir, qpath)
            except FileNotFoundError:
                pass
        os.replace(tmp_dir, final_dir)
        return manifest
    except Exception as exc:
        print(f"WARNING: cache {stage} store failed for key {key[:16]} "
              f"({exc}); continuing without cache write")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return None


def _cached_or_detect_features(store, args, images, feature_dir, feature_key,
                               feature_key_fields, provenance):
    t_start = time.perf_counter()
    manifest, reason = store.try_materialize(
        "features", feature_key, feature_key_fields,
        FEATURE_CACHE_FILES, feature_dir,
    )
    if manifest is not None:
        stats = manifest["stats"]
        print(f"[cache] feature HIT key={feature_key[:16]}... "
              f"keypoints={stats['total_keypoints']} images={stats['n_images']} "
              f"verify_copy={time.perf_counter() - t_start:.2f}s")
        return manifest
    print(f"[cache] feature MISS key={feature_key[:16]}... reason={reason}")
    t_compute = time.perf_counter()
    detect_aliked(
        images, feature_dir, args.num_features, args.resize_to, args.device,
        pace=args.gpu_pace,
    )
    compute_s = time.perf_counter() - t_compute
    try:
        stats = _h5_feature_stats(feature_dir)
        manifest = _store_cache_entry(
            store, "features", feature_key, feature_key_fields, feature_dir,
            FEATURE_CACHE_FILES, stats, provenance,
        )
    except Exception as exc:
        print(f"WARNING: cache features store failed for key {feature_key[:16]}... "
              f"({exc}); continuing without cache write")
        manifest = None
    if manifest is not None:
        print(f"[cache] feature STORED key={feature_key[:16]}... "
              f"keypoints={stats['total_keypoints']} images={stats['n_images']} "
              f"compute={compute_s:.2f}s store={time.perf_counter() - t_compute - compute_s:.2f}s")
    return manifest


def _cached_or_match_lightglue(store, args, images, index_pairs, feature_dir,
                               match_key, match_key_fields, provenance):
    t_start = time.perf_counter()
    manifest, reason = store.try_materialize(
        "matches", match_key, match_key_fields, MATCH_CACHE_FILES, feature_dir,
    )
    if manifest is not None:
        stats = manifest["stats"]
        print(f"[cache] match HIT key={match_key[:16]}... "
              f"total_matches={stats['total_matches']} stored_pairs={stats['stored_pairs']} "
              f"verify_copy={time.perf_counter() - t_start:.2f}s")
        return int(stats["total_matches"])
    print(f"[cache] match MISS key={match_key[:16]}... reason={reason}")
    t_compute = time.perf_counter()
    total_matches = match_with_lightglue(
        images, index_pairs, feature_dir, args.device,
        min_matches=args.min_matches, pace=args.gpu_pace,
    )
    compute_s = time.perf_counter() - t_compute
    try:
        stats = _h5_match_stats(feature_dir)
        if int(stats["total_matches"]) != int(total_matches):
            raise ValueError(
                f"computed matches {total_matches} != h5 total {stats['total_matches']}"
            )
        manifest = _store_cache_entry(
            store, "matches", match_key, match_key_fields, feature_dir,
            MATCH_CACHE_FILES, stats, provenance,
        )
    except Exception as exc:
        print(f"WARNING: cache matches store failed for key {match_key[:16]}... "
              f"({exc}); continuing without cache write")
        manifest = None
    if manifest is not None:
        print(f"[cache] match STORED key={match_key[:16]}... "
              f"total_matches={stats['total_matches']} stored_pairs={stats['stored_pairs']} "
              f"compute={compute_s:.2f}s store={time.perf_counter() - t_compute - compute_s:.2f}s")
    return int(total_matches)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ETs")
    p.add_argument("--data-root", default=os.path.join(PROJECT, "data"))
    p.add_argument("--workdir", default=os.path.join(PROJECT, "work"))
    p.add_argument("--num-features", type=int, default=4096)
    p.add_argument("--resize-to", type=int, default=1024)
    p.add_argument("--min-matches", type=int, default=15)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--clean", action="store_true")
    p.add_argument("--skip-score", action="store_true")
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--sort-images", action="store_true")
    p.add_argument("--cluster-mode", choices=["fixed", "auto"], default="auto")
    p.add_argument("--cluster-threshold", type=int, default=100)
    p.add_argument("--min-modularity", type=float, default=0.35)
    p.add_argument("--map-selection", choices=["overwrite", "largest"], default="overwrite")
    # Duty-cycle pacing: sleep pace * work_time after each GPU call so local
    # utilization stays below the requested 80% ceiling.
    p.add_argument("--gpu-pace", type=float, default=0.35)
    # Limit COLMAP worker threads so short experiments do not saturate the CPU.
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument(
        "--cache-dir",
        default=None,
        help="Optional persistent config-aware cache directory for ALIKED features and "
             "LightGlue matches (disabled by default; feature/key hit/miss logs are printed).",
    )
    p.add_argument(
        "--camera-model",
        choices=["simple-pinhole", "simple-radial"],
        default="simple-pinhole",
        help="COLMAP camera model passed to h5_to_db.add_keypoints (default: simple-pinhole). "
             "Does not affect feature/match cache keys.",
    )
    p.add_argument(
        "--single-camera",
        action="store_true",
        help="Share a single COLMAP camera across all images (single_camera=True in "
             "h5_to_db.add_keypoints; default: False, one camera per image). "
             "Does not affect feature/match cache keys.",
    )
    return p.parse_args()


def get_predictions(data_root, dataset, allow_missing=False):
    gt_path = os.path.join(data_root, "train_labels.csv")
    gt = pd.read_csv(gt_path)
    gt = gt[gt.dataset == dataset].copy()
    if len(gt) == 0:
        raise ValueError(f"No rows for dataset {dataset}")
    # Preserve the original order.
    images_dir = os.path.join(data_root, "raw", "train", dataset)
    present = gt.image.map(lambda x: os.path.exists(os.path.join(images_dir, x)))
    if not present.all():
        missing = gt.image[~present].tolist()
        if not allow_missing:
            raise FileNotFoundError(f"Missing {len(missing)} images, first: {missing[:3]}")
        print(f"WARNING: using {int(present.sum())}/{len(gt)} available images for {dataset}")
        gt = gt[present].copy()
    return gt, images_dir


def get_exhaustive_pairs(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def _maybe_pace(t0, device, pace):
    if pace <= 0 or "cuda" not in str(device):
        return
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    time.sleep(elapsed * pace)


def detect_aliked(images, feature_dir, num_features, resize_to, device, pace=0.0):
    os.makedirs(feature_dir, exist_ok=True)
    extractor = ALIKED(
        max_num_keypoints=num_features,
        detection_threshold=DETECTION_THRESHOLD,
        resize=resize_to,
    ).eval().to(device=device, dtype=torch.float32)

    kp_path = os.path.join(feature_dir, "keypoints.h5")
    desc_path = os.path.join(feature_dir, "descriptors.h5")
    with h5py.File(kp_path, "w") as f_kp, h5py.File(desc_path, "w") as f_desc:
        for path in tqdm(images, desc="ALIKED"):
            key = os.path.basename(path)
            t0 = time.perf_counter()
            image = load_image(path, resize=None).to(device)
            with torch.inference_mode():
                feats = extractor.extract(image)
            kp = feats["keypoints"].reshape(-1, 2).detach().cpu().numpy()
            desc = feats["descriptors"].reshape(len(kp), -1).cpu().numpy()
            _maybe_pace(t0, device, pace)
            f_kp[key] = kp
            f_desc[key] = desc


def match_with_lightglue(images, index_pairs, feature_dir, device, min_matches=15, pace=0.0):
    # This mirrors the official baseline: kornia's LightGlueMatcher is given
    # ALIKED descriptors plus LAFs built from the keypoint centers.
    matcher = KF.LightGlueMatcher("aliked", _matcher_conf(device)).eval().to(device)

    match_path = os.path.join(feature_dir, "matches.h5")
    total_matches = 0
    with h5py.File(os.path.join(feature_dir, "keypoints.h5"), "r") as f_kp, \
         h5py.File(os.path.join(feature_dir, "descriptors.h5"), "r") as f_desc, \
         h5py.File(match_path, "w") as f_match:
        for i, j in tqdm(index_pairs, desc="LightGlue"):
            t0 = time.perf_counter()
            key1 = os.path.basename(images[i])
            key2 = os.path.basename(images[j])
            kp1 = torch.from_numpy(f_kp[key1][...]).to(device)
            kp2 = torch.from_numpy(f_kp[key2][...]).to(device)
            desc1 = torch.from_numpy(f_desc[key1][...]).to(device)
            desc2 = torch.from_numpy(f_desc[key2][...]).to(device)
            with torch.inference_mode():
                _dists, idxs = matcher(
                    desc1,
                    desc2,
                    KF.laf_from_center_scale_ori(kp1[None]),
                    KF.laf_from_center_scale_ori(kp2[None]),
                )
            matches = idxs.detach().cpu().numpy().reshape(-1, 2)
            _maybe_pace(t0, device, pace)
            if len(matches) < min_matches:
                continue
            group = f_match.require_group(key1)
            if key2 in group:
                del group[key2]
            group.create_dataset(key2, data=matches.astype(np.int64))
            total_matches += len(matches)
    return total_matches


def compute_graph_clusters(database_path, threshold):
    """Split scenes by keeping only strongly verified image pairs.

    COLMAP can accept a chain of weak cross-scene matches and merge unrelated
    scenes into one model.  A high inlier threshold keeps the dense within-scene
    graph and turns isolated/low-support images into outliers.
    """
    if threshold <= 0:
        return None
    conn = sqlite3.connect(database_path)
    images = dict(conn.execute("SELECT image_id, name FROM images"))
    rows = conn.execute("SELECT pair_id, rows FROM two_view_geometries").fetchall()
    conn.close()

    graph = nx.Graph()
    graph.add_nodes_from(images.values())
    for pair_id, n_inliers in rows:
        if n_inliers < threshold:
            continue
        id1, id2 = pair_id_to_image_ids(pair_id)
        graph.add_edge(images[int(id1)], images[int(id2)], weight=n_inliers)

    components = list(nx.connected_components(graph))
    labels = {}
    cluster_idx = 0
    for comp in components:
        if len(comp) >= 3:
            for name in comp:
                labels[name] = cluster_idx
            cluster_idx += 1
    print(f"graph clustering: threshold={threshold}, components={len(components)}, "
          f"scenes={cluster_idx}, outliers={len(images) - sum(1 for x in labels)}")
    if not labels:
        print("graph clustering: no component with at least 3 images; keeping COLMAP maps")
        return None
    return labels


def compute_graph_clusters_auto(database_path, min_threshold=30, max_threshold=500,
                                min_modularity=0.35):
    """Pick a threshold only when the match graph has a clear community split.

    A fixed inlier threshold works when scenes are visually distinct (ETs), but
    stairs is a counterexample: the scenes share so many repetitive structures
    that every threshold either merges them or fragments both.  In that case we
    keep COLMAP's maps and let the reconstruction decide.
    """
    conn = sqlite3.connect(database_path)
    images = dict(conn.execute("SELECT image_id, name FROM images"))
    rows = conn.execute("SELECT pair_id, rows FROM two_view_geometries").fetchall()
    conn.close()

    full_graph = nx.Graph()
    full_graph.add_nodes_from(images.values())
    edge_weights = []
    for pair_id, n_inliers in rows:
        if n_inliers <= 0:
            continue
        id1, id2 = pair_id_to_image_ids(pair_id)
        full_graph.add_edge(images[int(id1)], images[int(id2)], weight=n_inliers)
        edge_weights.append(n_inliers)

    candidates = sorted({w for w in edge_weights if min_threshold <= w <= max_threshold})
    results = []
    for threshold in candidates:
        graph = nx.Graph()
        graph.add_nodes_from(images.values())
        for pair_id, n_inliers in rows:
            if n_inliers < threshold:
                continue
            id1, id2 = pair_id_to_image_ids(pair_id)
            graph.add_edge(images[int(id1)], images[int(id2)], weight=n_inliers)
        components = list(nx.connected_components(graph))
        large = [set(c) for c in components if len(c) >= 3]
        if len(large) < 2:
            continue
        largest_frac = max(len(c) for c in large) / max(len(images), 1)
        if largest_frac > 0.8:
            continue
        in_large = set().union(*large)
        parts = large + [{name} for name in images.values() if name not in in_large]
        modularity = nx.community.modularity(full_graph, parts, weight="weight")
        results.append((modularity, threshold, large))

    if not results:
        print("graph clustering auto: no balanced multi-scene split; keeping COLMAP maps")
        return None

    best_mod = max(r[0] for r in results)
    if best_mod < min_modularity:
        print(f"graph clustering auto: best modularity={best_mod:.3f} "
              f"< {min_modularity}; keeping COLMAP maps")
        return None

    # Prefer the least fragmented partition that is within 0.05 modularity of
    # the best one.  Higher thresholds can split one real scene into several
    # pure sub-clusters (ETs does this around 400 inliers) without improving
    # the metric.
    eligible = [r for r in results if r[0] >= best_mod - 0.05]
    modularity, threshold, large = min(
        eligible, key=lambda r: (len(r[2]), r[1])
    )
    labels = {}
    for cluster_idx, comp in enumerate(large):
        for name in comp:
            labels[name] = cluster_idx
    print(f"graph clustering auto: threshold={threshold}, scenes={len(large)}, "
          f"outliers={len(images) - len(labels)}, modularity={modularity:.3f}")
    return labels


def run(args):
    if args.cpu_threads and args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
    os.makedirs(args.workdir, exist_ok=True)
    gt, images_dir = get_predictions(args.data_root, args.dataset, allow_missing=args.allow_missing)
    if args.sort_images:
        gt = gt.sort_values("image").reset_index(drop=True)
    predictions = gt.reset_index(drop=True)
    images = [os.path.join(images_dir, x) for x in predictions.image.tolist()]
    if args.max_images and args.max_images > 0:
        images = images[: args.max_images]
        predictions = predictions.iloc[: args.max_images].reset_index(drop=True)
    n = len(images)
    print(f"dataset={args.dataset} images={n} device={args.device} features={args.num_features}")

    feature_dir = os.path.join(args.workdir, "featureout", args.dataset)
    if args.clean and os.path.isdir(feature_dir):
        shutil.rmtree(feature_dir)
    os.makedirs(feature_dir, exist_ok=True)

    index_pairs = get_exhaustive_pairs(n)
    print(f"pairs={len(index_pairs)} (exhaustive)")

    cache_store = _cache_open(args.cache_dir, feature_dir) if args.cache_dir else None
    provenance = _cache_provenance(args, feature_dir) if cache_store is not None else None

    t0 = time.time()
    feature_key = None
    feature_key_fields = None
    if cache_store is not None:
        try:
            t_key = time.perf_counter()
            image_fps = _image_fingerprints(images)
            feature_key_fields = _build_feature_key_fields(args, image_fps)
            feature_key = _canonical_sha256(feature_key_fields)
            print(f"[cache] feature key={feature_key[:16]}... "
                  f"keygen={time.perf_counter() - t_key:.2f}s")
        except Exception as exc:
            print(f"WARNING: feature cache disabled: failed to build key ({exc})")
            cache_store = None
            provenance = None
            feature_key = None
            feature_key_fields = None
    if cache_store is not None:
        _cached_or_detect_features(
            cache_store, args, images, feature_dir, feature_key,
            feature_key_fields, provenance,
        )
    else:
        detect_aliked(
            images, feature_dir, args.num_features, args.resize_to, args.device,
            pace=args.gpu_pace,
        )
    t_detect = time.time() - t0
    print(f"feature detection {t_detect:.1f}s")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t0 = time.time()
    match_key = None
    match_key_fields = None
    if cache_store is not None:
        try:
            t_key = time.perf_counter()
            match_key_fields = _build_match_key_fields(
                args, images, index_pairs, feature_key,
            )
            match_key = _canonical_sha256(match_key_fields)
            print(f"[cache] match key={match_key[:16]}... "
                  f"keygen={time.perf_counter() - t_key:.2f}s")
        except Exception as exc:
            print(f"WARNING: match cache disabled: failed to build key ({exc})")
            match_key = None
            match_key_fields = None
    if cache_store is not None and match_key is not None:
        total_matches = _cached_or_match_lightglue(
            cache_store, args, images, index_pairs, feature_dir,
            match_key, match_key_fields, provenance,
        )
    else:
        total_matches = match_with_lightglue(
            images, index_pairs, feature_dir, args.device,
            min_matches=args.min_matches,
            pace=args.gpu_pace,
        )
    t_match = time.time() - t0
    print(f"feature matching {t_match:.1f}s, total matches {total_matches}")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    database_path = os.path.join(feature_dir, "colmap.db")
    if os.path.exists(database_path):
        os.remove(database_path)
    db = COLMAPDatabase.connect(database_path)
    db.create_tables()
    fname_to_id = add_keypoints(db, feature_dir, images_dir, "", args.camera_model,
                                args.single_camera)
    add_matches(db, feature_dir, fname_to_id)
    db.commit()
    db.close()
    print("imported into COLMAP")

    t0 = time.time()
    pycolmap.match_exhaustive(database_path)
    print(f"RANSAC/verification {time.time() - t0:.1f}s")

    output_path = os.path.join(feature_dir, "colmap_rec_aliked")
    os.makedirs(output_path, exist_ok=True)
    mapper_options = pycolmap.IncrementalPipelineOptions()
    mapper_options.min_model_size = 3
    mapper_options.max_num_models = 25
    if args.cpu_threads and args.cpu_threads > 0:
        mapper_options.num_threads = args.cpu_threads
    t0 = time.time()
    maps = pycolmap.incremental_mapping(
        database_path=database_path,
        image_path=images_dir,
        output_path=output_path,
        options=mapper_options,
    )
    print(f"reconstruction {time.time() - t0:.1f}s, maps={len(maps)}")

    filename_to_index = {row.image: idx for idx, row in predictions.iterrows()}
    cluster = [None] * len(predictions)
    rotations = [None] * len(predictions)
    translations = [None] * len(predictions)
    registered = 0
    assigned_map_sizes = {}
    for map_index, cur_map in maps.items():
        map_size = len(cur_map.images)
        for _, image in cur_map.images.items():
            name = os.path.basename(image.name)
            if name not in filename_to_index:
                print("unknown image in map", image.name)
                continue
            if args.map_selection == "largest" and assigned_map_sizes.get(name, -1) >= map_size:
                continue
            assigned_map_sizes[name] = map_size
            idx = filename_to_index[name]
            cluster[idx] = map_index
            rotations[idx] = np.asarray(deepcopy(image.cam_from_world.rotation.matrix()))
            translations[idx] = np.asarray(deepcopy(image.cam_from_world.translation))
            if args.map_selection == "largest":
                registered = len(assigned_map_sizes)
            else:
                registered += 1
    print(f"registered {registered}/{n} images, clusters={len(maps)}, map_selection={args.map_selection}")

    if args.cluster_mode == "auto":
        graph_labels = compute_graph_clusters_auto(
            database_path, min_modularity=args.min_modularity,
        )
    else:
        graph_labels = compute_graph_clusters(database_path, args.cluster_threshold)
    if graph_labels is not None:
        applied = 0
        for idx, row in predictions.iterrows():
            # Unregistered images must stay outliers.
            cluster[idx] = None if rotations[idx] is None else graph_labels.get(row.image)
            if cluster[idx] is not None:
                applied += 1
        print(f"graph clusters assigned to {applied} registered images")

    submission_path = os.path.join(args.workdir, f"submission_{args.dataset}.csv")
    array_to_str = lambda a: ";".join([f"{x:.09f}" for x in a])
    none_to_str = lambda k: ";".join(["nan"] * k)
    with open(submission_path, "w", encoding="utf-8") as f:
        f.write("dataset,scene,image,rotation_matrix,translation_vector\n")
        for idx, row in predictions.iterrows():
            cluster_name = "outliers" if cluster[idx] is None else f"cluster{cluster[idx]}"
            rotation = none_to_str(9) if rotations[idx] is None else array_to_str(rotations[idx].flatten())
            translation = none_to_str(3) if translations[idx] is None else array_to_str(translations[idx])
            f.write(f"{row.dataset},{cluster_name},{row.image},{rotation},{translation}\n")
    print("wrote", submission_path)

    if not args.skip_score:
        gt_filtered = os.path.join(args.data_root, f"train_labels_{args.dataset}.csv")
        th = pd.read_csv(os.path.join(args.data_root, "train_thresholds.csv"))
        th_filtered = os.path.join(args.data_root, f"train_thresholds_{args.dataset}.csv")
        predictions.to_csv(gt_filtered, index=False)
        th[th.dataset == args.dataset].to_csv(th_filtered, index=False)
        t0 = time.time()
        score = metric.score(
            gt_csv=gt_filtered,
            user_csv=submission_path,
            thresholds_csv=th_filtered,
            inl_cf=0,
            strict_cf=-1,
            verbose=True,
        )
        print(f"metric {time.time() - t0:.1f}s, raw={score}")


if __name__ == "__main__":
    run(parse_args())
