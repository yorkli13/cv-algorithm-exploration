import argparse
import os
import shutil
import sys
import time

import cv2
import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from lightglue import ALIKED
from lightglue.utils import load_image
import kornia.feature as KF
import pycolmap
import gc

PROJECT = r"E:\code\cv_practice\projects\imc2025"
sys.path.insert(0, PROJECT)
import run_local as rl
import metric
from database import COLMAPDatabase
from h5_to_db import add_keypoints, add_matches


def import_into_colmap(img_dir, feature_dir, database_path):
    db = COLMAPDatabase.connect(database_path)
    db.create_tables()
    fname_to_id = add_keypoints(db, feature_dir, img_dir, "", "simple-pinhole", False)
    add_matches(db, feature_dir, fname_to_id)
    db.commit()
    db.close()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ETs")
    p.add_argument("--data-root", default=os.path.join(PROJECT, "data"))
    p.add_argument("--workdir", default=os.path.join(PROJECT, "work"))
    p.add_argument("--num-features", type=int, default=4096)
    p.add_argument("--resize-to", type=int, default=1024)
    p.add_argument("--min-matches", type=int, default=40)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--clean", action="store_true")
    p.add_argument("--skip-score", action="store_true")
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--sort-images", action="store_true")
    p.add_argument("--cluster-mode", choices=["fixed", "auto"], default="auto")
    p.add_argument("--cluster-threshold", type=int, default=100)
    p.add_argument("--min-modularity", type=float, default=0.35)
    p.add_argument("--gpu-pace", type=float, default=1.0)
    p.add_argument("--tiling", choices=["none", "quad", "half"], default="half")
    p.add_argument("--tile-resize", type=int, default=1024)
    p.add_argument("--tile-max-features", type=int, default=4096)
    p.add_argument("--tile-min-initial-matches", type=int, default=40)
    p.add_argument("--tile-min-view-matches", type=int, default=10)
    p.add_argument("--tile-ransac-thresh", type=float, default=4.0)
    return p.parse_args()


def make_views(img, mode):
    h, w = img.shape[-2:]
    xm, ym = w // 2, h // 2
    boxes = [
        (0, 0, xm, ym),
        (xm, 0, w, ym),
        (0, ym, xm, h),
        (xm, ym, w, h),
    ]
    views = []
    for x0, y0, x1, y1 in boxes:
        crop = img[:, y0:y1, x0:x1]
        views.append((crop, float(x0), float(y0), 1.0, 1.0))
    if mode == "half":
        nh, nw = max(1, h // 2), max(1, w // 2)
        half = F.interpolate(img[None], size=(nh, nw), mode="bilinear", align_corners=False)[0]
        views.append((half, 0.0, 0.0, w / nw, h / nh))
    return views


def extract_tile_views(images, feature_dir, tile_mode, tile_max_features, tile_resize,
                       device, pace, needed_names):
    kp_path = os.path.join(feature_dir, "keypoints.h5")
    with h5py.File(kp_path, "r") as f:
        full_kps = {k: f[k][...].astype(np.float32) for k in f.keys()}

    extractor = ALIKED(
        max_num_keypoints=tile_max_features,
        detection_threshold=0.01,
        resize=tile_resize,
    ).eval().to(device=device, dtype=torch.float32)

    views_data = {}
    combined = {}
    full_lens = {}
    for path in tqdm(images, desc="ALIKED-tiles"):
        name = os.path.basename(path)
        full_lens[name] = len(full_kps[name])
        if name not in needed_names:
            combined[name] = full_kps[name]
            continue
        img = load_image(path, resize=None)  # [3,H,W] float32 CPU
        vlist = []
        offset = 0
        for crop, ox, oy, sx, sy in make_views(img, tile_mode):
            t0 = time.perf_counter()
            with torch.inference_mode():
                feats = extractor.extract(crop.to(device=device, dtype=torch.float32))
            kp_local = feats["keypoints"].reshape(-1, 2).detach().cpu().numpy().astype(np.float32)
            desc = feats["descriptors"].reshape(len(kp_local), -1).detach().cpu().numpy().astype(np.float32)
            rl._maybe_pace(t0, device, pace)
            kp_orig = kp_local * np.array([sx, sy], dtype=np.float32) + np.array([ox, oy], dtype=np.float32)
            vlist.append({
                "kp_local": kp_local,
                "desc": desc,
                "kp_orig": kp_orig,
                "offset": offset,
            })
            offset += len(kp_local)
        views_data[name] = vlist
        combined[name] = np.concatenate([full_kps[name]] + [v["kp_orig"] for v in vlist], axis=0)
        if not torch.cuda.is_available():
            gc.collect()
    return views_data, combined, full_lens, full_kps


def apply_tiling(images, feature_dir, tile_mode, tile_resize, tile_max_features,
                 min_initial, min_view, ransac_thresh, min_matches, device, pace):
    if tile_mode == "none":
        return

    init_matches = {}
    with h5py.File(os.path.join(feature_dir, "matches.h5"), "r") as f:
        for key1 in f.keys():
            for key2 in f[key1].keys():
                arr = f[key1][key2][...].astype(np.int64)
                if len(arr) > 0:
                    init_matches[(key1, key2)] = arr

    valid_pairs = {
        pair for pair, arr in init_matches.items()
        if len(arr) >= min_initial
    }
    print(f"tiling: initial pairs={len(init_matches)}, valid pairs to tile={len(valid_pairs)} "
          f"(threshold {min_initial} raw matches)")
    if not valid_pairs:
        print("tiling: no valid pairs; keeping initial features")
        return

    needed_names = set()
    for key1, key2 in valid_pairs:
        needed_names.add(key1)
        needed_names.add(key2)

    views_data, combined, full_lens, full_kps = extract_tile_views(
        images, feature_dir, tile_mode, tile_max_features, tile_resize,
        device, pace, needed_names,
    )

    matcher = KF.LightGlueMatcher(
        "aliked",
        {"width_confidence": -1, "depth_confidence": -1,
         "mp": True if "cuda" in str(device) else False},
    ).eval().to(device)

    final_matches = {}
    stats = {"valid": 0, "raw_init": 0, "raw_tiles": 0, "after_ransac": 0}
    for (key1, key2), m_init in init_matches.items():
        if (key1, key2) not in valid_pairs:
            final_matches[(key1, key2)] = m_init
            continue

        stats["valid"] += 1
        stats["raw_init"] += len(m_init)
        coords1 = [full_kps[key1][m_init[:, 0]]]
        coords2 = [full_kps[key2][m_init[:, 1]]]
        gidx1 = [m_init[:, 0]]
        gidx2 = [m_init[:, 1]]

        vs1 = views_data.get(key1, [])
        vs2 = views_data.get(key2, [])
        tile_count = 0
        for va in vs1:
            if len(va["kp_local"]) < 2:
                continue
            kp1 = torch.from_numpy(va["kp_local"]).to(device)
            desc1 = torch.from_numpy(va["desc"]).to(device)
            laf1 = KF.laf_from_center_scale_ori(kp1[None])
            for vb in vs2:
                if len(vb["kp_local"]) < 2:
                    continue
                t0 = time.perf_counter()
                kp2 = torch.from_numpy(vb["kp_local"]).to(device)
                desc2 = torch.from_numpy(vb["desc"]).to(device)
                laf2 = KF.laf_from_center_scale_ori(kp2[None])
                with torch.inference_mode():
                    _d, idxs = matcher(desc1, desc2, laf1, laf2)
                matches = idxs.detach().cpu().numpy().reshape(-1, 2)
                rl._maybe_pace(t0, device, pace)
                if len(matches) < min_view:
                    continue
                tile_count += len(matches)
                coords1.append(va["kp_orig"][matches[:, 0]])
                coords2.append(vb["kp_orig"][matches[:, 1]])
                gidx1.append(full_lens[key1] + va["offset"] + matches[:, 0])
                gidx2.append(full_lens[key2] + vb["offset"] + matches[:, 1])

        stats["raw_tiles"] += tile_count
        c1 = np.concatenate(coords1, axis=0).astype(np.float32)
        c2 = np.concatenate(coords2, axis=0).astype(np.float32)
        g1 = np.concatenate(gidx1, axis=0).astype(np.int64)
        g2 = np.concatenate(gidx2, axis=0).astype(np.int64)

        # Estimate the pair geometry from the full-image matches, then keep
        # tile matches that are geometrically consistent with that F matrix.
        n_init = len(m_init)
        Fmat = None
        keep_init = np.ones(n_init, dtype=bool)
        if n_init >= 8:
            Fmat, mask_init = cv2.findFundamentalMat(
                full_kps[key1][m_init[:, 0]].astype(np.float32),
                full_kps[key2][m_init[:, 1]].astype(np.float32),
                cv2.FM_RANSAC, ransac_thresh, 0.999, 10000,
            )
            if mask_init is not None and int(mask_init.sum()) >= 8:
                keep_init = mask_init.ravel().astype(bool)
        if Fmat is None or Fmat.shape != (3, 3):
            keep = np.ones(len(c1), dtype=bool)
        else:
            p1h = np.hstack([c1, np.ones((len(c1), 1), dtype=np.float32)])
            p2h = np.hstack([c2, np.ones((len(c2), 1), dtype=np.float32)])
            Fp1 = p1h @ Fmat.T
            Fp2 = p2h @ Fmat
            num = np.sum(p2h * Fp1, axis=1) ** 2
            d1 = num / (Fp1[:, 0] ** 2 + Fp1[:, 1] ** 2 + 1e-9)
            d2 = num / (Fp2[:, 0] ** 2 + Fp2[:, 1] ** 2 + 1e-9)
            epi = np.sqrt(np.maximum(d1, d2))
            keep = epi <= ransac_thresh
            keep[:n_init] = keep_init
        pairs = np.stack([g1[keep], g2[keep]], axis=1)
        if len(pairs) < 8:
            pairs = m_init[keep_init].copy()
        pairs = np.unique(pairs, axis=0)
        stats["after_ransac"] += len(pairs)
        final_matches[(key1, key2)] = pairs

    print(f"tiling stats: valid={stats['valid']}, raw_init={stats['raw_init']}, "
          f"raw_tiles={stats['raw_tiles']}, after_ransac={stats['after_ransac']}")

    # Replace keypoints and matches with the combined representation.  COLMAP
    # only reads keypoints.h5 and matches.h5; descriptors are not needed now.
    tmp_kp = os.path.join(feature_dir, "keypoints_combined.h5")
    tmp_match = os.path.join(feature_dir, "matches_tiled.h5")
    with h5py.File(tmp_kp, "w") as f:
        for key, arr in combined.items():
            f.create_dataset(key, data=arr.astype(np.float32))
    with h5py.File(tmp_match, "w") as f:
        for (key1, key2), arr in final_matches.items():
            grp = f.require_group(key1)
            if key2 in grp:
                del grp[key2]
            grp.create_dataset(key2, data=arr.astype(np.int64))
    os.replace(tmp_kp, os.path.join(feature_dir, "keypoints.h5"))
    os.replace(tmp_match, os.path.join(feature_dir, "matches.h5"))


def run(args):
    os.makedirs(args.workdir, exist_ok=True)
    gt, images_dir = rl.get_predictions(args.data_root, args.dataset, allow_missing=args.allow_missing)
    if args.sort_images:
        gt = gt.sort_values("image").reset_index(drop=True)
    predictions = gt.reset_index(drop=True)
    images = [os.path.join(images_dir, x) for x in predictions.image.tolist()]
    if args.max_images and args.max_images > 0:
        images = images[: args.max_images]
        predictions = predictions.iloc[: args.max_images].reset_index(drop=True)
    n = len(images)

    feature_dir = os.path.join(args.workdir, "featureout", args.dataset)
    if args.clean and os.path.isdir(feature_dir):
        shutil.rmtree(feature_dir)
    os.makedirs(feature_dir, exist_ok=True)

    index_pairs = rl.get_exhaustive_pairs(n)
    print(f"dataset={args.dataset} images={n} pairs={len(index_pairs)} features={args.num_features} "
          f"tiling={args.tiling} tile_resize={args.tile_resize} tire_max_kp={args.tile_max_features} "
          f"pace={args.gpu_pace}")

    t0 = time.time()
    rl.detect_aliked(
        images, feature_dir, args.num_features, args.resize_to, args.device,
        pace=args.gpu_pace,
    )
    print(f"feature detection {time.time() - t0:.1f}s")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t0 = time.time()
    total_matches = rl.match_with_lightglue(
        images, index_pairs, feature_dir, args.device,
        min_matches=args.min_matches, pace=args.gpu_pace,
    )
    print(f"initial matching {time.time() - t0:.1f}s total_matches={total_matches}")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t0 = time.time()
    apply_tiling(
        images, feature_dir, args.tiling, args.tile_resize, args.tile_max_features,
        args.tile_min_initial_matches, args.tile_min_view_matches,
        args.tile_ransac_thresh, args.min_matches, args.device, args.gpu_pace,
    )
    print(f"tiling + merge {time.time() - t0:.1f}s")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    database_path = os.path.join(feature_dir, "colmap.db")
    if os.path.exists(database_path):
        os.remove(database_path)
    import_into_colmap(images_dir, feature_dir=feature_dir, database_path=database_path)
    t0 = time.time()
    pycolmap.match_exhaustive(database_path)
    print(f"RANSAC/verification {time.time() - t0:.1f}s")

    output_path = os.path.join(feature_dir, "colmap_rec_aliked")
    os.makedirs(output_path, exist_ok=True)
    mapper_options = pycolmap.IncrementalPipelineOptions()
    mapper_options.min_model_size = 3
    mapper_options.max_num_models = 25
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
    assigned = {}
    for map_index, cur_map in maps.items():
        for _, image in cur_map.images.items():
            name = os.path.basename(image.name)
            if name not in filename_to_index:
                continue
            if name in assigned and assigned[name] >= len(cur_map.images):
                continue
            assigned[name] = len(cur_map.images)
            idx = filename_to_index[name]
            cluster[idx] = map_index
            pose = image.cam_from_world
            pose = pose() if callable(pose) else pose
            rotations[idx] = np.asarray(pose.rotation.matrix()).copy()
            translations[idx] = np.asarray(pose.translation).copy()
    print(f"registered {len(assigned)}/{n} images, maps={maps}")

    if args.cluster_mode == "auto":
        graph_labels = rl.compute_graph_clusters_auto(
            database_path, min_modularity=args.min_modularity,
        )
    else:
        graph_labels = rl.compute_graph_clusters(database_path, args.cluster_threshold)
    if graph_labels is not None:
        applied = 0
        for idx, row in predictions.iterrows():
            cluster[idx] = None if rotations[idx] is None else graph_labels.get(row.image)
            if cluster[idx] is not None:
                applied += 1
        print(f"graph clusters assigned to {applied} registered images")

    submission_path = os.path.join(args.workdir, f"submission_{args.dataset}.csv")
    array_to_str = lambda a: ";".join([f"{x:.09f}" for x in np.asarray(a).reshape(-1)])
    none_to_str = lambda k: ";".join(["nan"] * k)
    with open(submission_path, "w", encoding="utf-8") as f:
        f.write("dataset,scene,image,rotation_matrix,translation_vector\n")
        for idx, row in predictions.iterrows():
            cluster_name = "outliers" if cluster[idx] is None else f"cluster{cluster[idx]}"
            if cluster[idx] is None:
                rotation = none_to_str(9)
                translation = none_to_str(3)
            else:
                rotation = none_to_str(9) if rotations[idx] is None else array_to_str(rotations[idx])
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
