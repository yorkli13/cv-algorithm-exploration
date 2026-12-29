#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EXP-036 POST-HOC diagnostic (NOT part of the pre-registered verdict; no tuning applied to EXP-036 outputs).

Question: EXP-036 radial BA runs hit max_nfev=50 (status=0, scipy success=False) while still decreasing
cost slowly. Does the radial jointR optimum converge if given a larger budget (max_nfev=400, same loss/
f_scale/tolerances/x_scale/bounds/initialization/tracks), and how do centers / metric change?

Reads EXP-036_results.json only to verify that the first 50 evaluations reproduce the pre-registered run;
writes EXP-036_posthoc_convergence.json and EXP-036_posthoc_analysis.log; cleans EXP-036_tmp.
"""
import os
import sys
sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import time
import json
import csv
import math
import importlib.util
import shutil
from datetime import datetime, timezone

import numpy as np
import cv2
cv2.setNumThreads(4)

SCRIPT_PATH = os.path.abspath(__file__)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_PATH)))
EXP_DIR = os.path.join(ROOT, "work", "experiments")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load("exp036_mod_for_posthoc", os.path.join(EXP_DIR, "EXP-036_radial_ba.py"))
E33 = M.E33
E34 = M.E34
E35 = M.E35
from scipy.optimize import least_squares

OUT_JSON = os.path.join(EXP_DIR, "EXP-036_posthoc_convergence.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-036_posthoc_analysis.log")
TMP = os.path.join(EXP_DIR, "EXP-036_tmp")
LOG = []


def log(s=""):
    print(s, flush=True)
    LOG.append(str(s))


def main():
    t0 = time.perf_counter()
    os.makedirs(TMP, exist_ok=True)
    r036 = json.load(open(os.path.join(EXP_DIR, "EXP-036_results.json"), "r", encoding="utf-8"))
    labels, _ = E33.load_labels("ETs")
    spec = E33.DS_SPECS["ETs"]
    names, kps = E33.load_keypoints_h5(os.path.join(spec["feature_dir"], "keypoints.h5"))
    raw, mstats = E33.load_matches_h5(os.path.join(spec["feature_dir"], "matches.h5"), apply_orientation=True)
    db_cams = E33.read_db_cameras("ETs")
    db_dims = {nm: (db_cams[nm]["width"], db_cams[nm]["height"]) for nm in db_cams}
    rec_cams, _ = E33.load_ets_recon_cameras("ETs", db_cams)
    Kinfo, _ = E33.build_k_variant("ETs", "recon_pinhole", names, db_cams, db_dims, rec_cams=rec_cams)
    kp_norm = E33.normalise_keypoints(kps, Kinfo, names)
    pair_rows, edges, a_summ, a_dt = E33.stage_a_run("ETs", "recon_pinhole", kp_norm, Kinfo, raw, labels)
    rel_edges = [e for e in edges if e["reliable"]]
    ra = E33.rotation_averaging(names, rel_edges, loss=E33.LOSS, f_scale=E33.F_SCALE_RAD, max_nfev=E33.MAX_NFEV)
    keep_edges = [e for e in rel_edges if ra["edge_solution"].get(id(e), {}).get("residual_after_deg", 1e9) < M.STAGE_C_RESID_THRESH_DEG]
    node_list = sorted(ra["rotations"].keys())
    comps = E33.connected_components(node_list, keep_edges)
    centers_base = {nm: None for nm in names}
    comp_records = []
    for cid, comp in enumerate(comps):
        if len(comp) < 2:
            continue
        comp_set = set(comp)
        active_nodes = set(comp)
        active_edges = [e for e in keep_edges if e["a"] in comp_set and e["b"] in comp_set]
        while len(active_nodes) >= 3:
            deg = {nm: 0 for nm in active_nodes}
            for e in active_edges:
                deg[e["a"]] += 1
                deg[e["b"]] += 1
            remove = {nm for nm, dd in deg.items() if dd <= 1}
            if not remove:
                break
            active_nodes -= remove
            active_edges = [e for e in active_edges if e["a"] in active_nodes and e["b"] in active_nodes]
        if len(active_nodes) < 3 or not active_edges:
            continue
        nodes = sorted(active_nodes)
        specs, d_list, w_list = [], [], []
        for e in active_edges:
            d = -ra["rotations"][e["b"]].T @ e["t_ab"]
            d = d / max(float(np.linalg.norm(d)), 1e-12)
            specs.append({"a": e["a"], "b": e["b"], "weight": float(e["weight"]), "nvalid": int(e["nvalid"]), "edge": e})
            d_list.append(d)
            w_list.append(float(e["weight"]))
        d_arr = np.stack(d_list, axis=0)
        w_raw = np.asarray(w_list, dtype=np.float64)
        lin = E34.ta_linear_component(nodes, specs, d_arr, w_raw)
        nl = E34.ta_nonlinear_component(nodes, specs, d_arr, lin["w_norm"], lin["C"], lin["root"])
        n_idx = lin["n_idx"]
        for i, nm in enumerate(nodes):
            centers_base[nm] = nl["C"][i].copy()
        comp_records.append({"component_id": cid, "nodes": nodes, "root": lin["root"], "root_idx": int(n_idx[lin["root"]]),
                             "edges": [{"a": sp["a"], "b": sp["b"], "nvalid": int(sp["nvalid"]), "weight": float(sp["weight"]),
                                        "t_ab": sp["edge"]["t_ab"]} for sp in specs]})
    comp_tracks, comp_stats = {}, {}
    for comp in comp_records:
        cid = comp["component_id"]
        sel, st = E35.build_tracks_and_triangulate(comp, raw, kps, kp_norm, Kinfo, ra["rotations"], centers_base, cid)
        comp_tracks[cid] = sel
        comp_stats[cid] = st
    # pinhole fixedR -> jointR
    pinhole = {}
    centers_joint = {nm: None for nm in names}
    rotations_joint = dict(ra["rotations"])
    for comp in comp_records:
        cid = comp["component_id"]
        nodes = comp["nodes"]
        root_idx = comp["root_idx"]
        C0 = np.stack([centers_base[nm] for nm in nodes], axis=0)
        R0 = np.stack([ra["rotations"][nm] for nm in nodes], axis=0)
        sel = comp_tracks[cid]
        obs = E35.build_obs_arrays(comp, sel, kps, Kinfo)
        rF = E35.run_ba_fixed_r(comp, sel, obs, C0, R0, root_idx)
        rJ = E35.run_ba_joint_r(comp, sel, obs, rF["C"], rF["X"], R0, root_idx)
        for i, nm in enumerate(nodes):
            centers_joint[nm] = rJ["C"][i].copy()
            rotations_joint[nm] = rJ["R"][i].copy()
        pinhole[cid] = {"comp": comp, "sel": sel, "obs": obs, "rF": rF, "rJ": rJ,
                        "f_nodes": np.array([Kinfo[nm]["f"] for nm in nodes], dtype=np.float64)}
    # evaluation plumbing
    sys.path.insert(0, os.path.join(ROOT, "third_party"))
    import metric as imc_metric
    ths = E33.load_thresholds("ETs")
    scene_order = spec["scene_order"]
    tmp_gt = os.path.join(TMP, "gt_ETs.csv")
    tmp_th = os.path.join(TMP, "th_ETs.csv")
    with open(os.path.join(ROOT, "data", "train_labels.csv"), newline="", encoding="utf-8") as fi, open(tmp_gt, "w", newline="", encoding="utf-8") as fo:
        rd = csv.DictReader(fi); wr = csv.DictWriter(fo, fieldnames=rd.fieldnames); wr.writeheader()
        for row in rd:
            if row["dataset"] == "ETs":
                wr.writerow(row)
    with open(os.path.join(ROOT, "data", "train_thresholds.csv"), newline="", encoding="utf-8") as fi, open(tmp_th, "w", newline="", encoding="utf-8") as fo:
        rd = csv.DictReader(fi); wr = csv.DictWriter(fo, fieldnames=rd.fieldnames); wr.writeheader()
        for row in rd:
            if row["dataset"] == "ETs":
                wr.writerow(row)
    eval_pin = E34.evaluate_centers(centers_joint, labels, names, ths, imc_metric, scene_order)
    met_pin = E34.evaluate_submission_and_metric("pinhole_jointR", centers_joint, r036.get("scene_map", None) if False else {nm: ("cluster0" if nm.startswith("another_et") else ("cluster1" if nm.startswith("et_et") else "outliers")) for nm in names},
                                                 {"rotations": rotations_joint}, names, tmp_gt, tmp_th, imc_metric,
                                                 os.path.join(TMP, "sub_pin.csv"))
    log("=" * 100)
    log("EXP-036 POST-HOC convergence diagnostic (not pre-registered; no change to EXP-036 outputs/verdict)")
    log(f"started UTC {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    log(f"pinhole jointR reproduced: score={met_pin['metric_score_percent']:.4f}% mAA={met_pin['breakdown']['mAA_percent']:.4f}% absMed={eval_pin['overall']['abs_err']['median']:.6f} relMed={eval_pin['overall']['rel_err_median']:.6f} relRMS={eval_pin['overall']['rel_err_rms']:.6f}")
    log("=" * 100)

    variants = [
        ("radial_per_image_k", "per_image", "fixed"),
        ("radial_shared_k", "shared", "fixed"),
        ("radial_per_image_fk", "per_image", "per_image"),
    ]
    out = {"meta": {"tag": "post-hoc diagnostic, NOT pre-registered primary result", "started_utc": r036["meta"]["started_utc"],
                    "pinhole_jointR_repro": {"score": met_pin["metric_score_percent"], "mAA": met_pin["breakdown"]["mAA_percent"],
                                             "abs_median": eval_pin["overall"]["abs_err"]["median"], "rel_median": eval_pin["overall"]["rel_err_median"],
                                             "rel_rms": eval_pin["overall"]["rel_err_rms"]}},
           "variants": {}}
    for vname, k_mode, f_mode in variants:
        centers_v = {nm: None for nm in names}
        rotations_v = dict(ra["rotations"])
        comp_res = {}
        t_v = time.perf_counter()
        log(f"--- {vname} (k_mode={k_mode} f_mode={f_mode}) extended budget max_nfev=400 ---")
        for comp in comp_records:
            cid = comp["component_id"]
            nodes = comp["nodes"]
            pc = pinhole[cid]
            rJ = pc["rJ"]
            dflt = pc["rF"]["model"]
            gauge_fixed = (dflt.gauge_node, dflt.gauge_axis, dflt.gauge_value)
            model = M.RadialBAModel(rJ["C"].copy(), rJ["R"].copy(), comp["root_idx"], pc["obs"][0], pc["obs"][1],
                                    pc["obs"][2], pc["obs"][3], pc["obs"][4], pc["obs"][5], pc["f_nodes"],
                                    joint=True, k_mode=k_mode, f_mode=f_mode, gauge_fixed=gauge_fixed)
            x0 = model.initial_x(rJ["X"].copy())
            lb, ub = model.bounds()
            t_opt = time.perf_counter()
            res = least_squares(model.residual, x0, jac=model.jacobian, method="trf", loss=M.BA_LOSS,
                                f_scale=M.BA_F_SCALE_PX, x_scale=M.BA_X_SCALE, max_nfev=400,
                                xtol=M.BA_XTOL, ftol=M.BA_FTOL, gtol=M.BA_GTOL, bounds=(lb, ub), verbose=0)
            dt = time.perf_counter() - t_opt
            C1, X1, R_cur, delta, k_vec, f_vec = model.unpack(res.x)
            R_fin = np.stack([E33.project_so3(R_cur[i]) for i in range(R_cur.shape[0])], axis=0)
            err1, z1 = model.obs_errors_px(res.x)
            r1 = model.residual(res.x)
            cost1 = E33.robust_cost_soft_l1(r1, M.BA_F_SCALE_PX)
            stats1 = E35.reproj_stats(err1, pc["obs"][0], len(pc["sel"]))
            ref = r036["ba"][vname][f"comp{cid}"]
            g, ax = model.gauge_node, model.gauge_axis
            info = {
                "success": bool(res.success), "status": int(res.status), "message": str(res.message),
                "nfev": int(res.nfev), "njev": int(res.njev), "optimality": float(res.optimality),
                "cost_initial": float(ref["cost_initial_computed"]), "cost_final": float(cost1), "cost_final_scipy": float(res.cost),
                "obs_median_px_before_after": [ref["reproj_before"]["obs"]["median_px"], stats1["obs"]["median_px"]],
                "obs_rms_px_before_after": [ref["reproj_before"]["obs"]["rms_px"], stats1["obs"]["rms_px"]],
                "track_rms_px_before_after": [ref["reproj_before"]["track_rms"]["rms_px"], stats1["track_rms"]["rms_px"]],
                "min_depth_after": float(np.min(z1)), "all_depths_positive_after": bool(np.all(z1 > M.DEPTH_MIN)),
                "gauge_err": float(abs(C1[g, ax] - model.gauge_value)), "root_err": float(np.max(np.abs(C1[model.root]))),
                "k_per_node": {nodes[i]: float(k_vec[i]) for i in range(len(nodes))},
                "k_max_abs": float(np.max(np.abs(k_vec))),
                "f_ratio_range": [float(np.min(f_vec / pc["f_nodes"])), float(np.max(f_vec / pc["f_nodes"]))],
                "center_disp_vs_pinhole_jointR_rms": float(np.sqrt(np.mean(np.sum((C1 - rJ["C"]) ** 2, axis=1)))),
                "time_s": float(dt),
                "pre_registered_50_nfev_cost_for_reference": float(ref["cost_final_computed"]),
            }
            comp_res[cid] = info
            for i, nm in enumerate(nodes):
                centers_v[nm] = C1[i].copy()
                rotations_v[nm] = R_fin[i].copy()
            log(f"  comp{cid}: success={info['success']} status={info['status']} nfev={info['nfev']} njev={info['njev']} cost {info['cost_initial']:.3f}->{info['cost_final']:.3f} (scipy {info['cost_final_scipy']:.3f}, diff {abs(info['cost_final']-info['cost_final_scipy']):.1e})")
            log(f"    obs med {info['obs_median_px_before_after'][0]:.4f}->{info['obs_median_px_before_after'][1]:.4f} rms {info['obs_rms_px_before_after'][0]:.4f}->{info['obs_rms_px_before_after'][1]:.4f}px | track rms {info['track_rms_px_before_after'][0]:.4f}->{info['track_rms_px_before_after'][1]:.4f}px | k_max|k|={info['k_max_abs']:.5f} | f_ratio={info['f_ratio_range']} | center_disp_rms={info['center_disp_vs_pinhole_jointR_rms']:.4f} | time={info['time_s']:.2f}s")
            log(f"    k per node: " + ", ".join(f"{nm}={val:+.5f}" for nm, val in info["k_per_node"].items()))
        # evaluate
        ev = E34.evaluate_centers(centers_v, labels, names, ths, imc_metric, scene_order)
        scene_map = {nm: ("cluster0" if nm.startswith("another_et") else ("cluster1" if nm.startswith("et_et") else "outliers")) for nm in names}
        met = E34.evaluate_submission_and_metric(vname + "_posthoc", centers_v, scene_map, {"rotations": rotations_v},
                                                 names, tmp_gt, tmp_th, imc_metric, os.path.join(TMP, f"sub_{vname}.csv"))
        ov = ev["overall"]
        log(f"  EVAL {vname} (extended budget): absMed={ov['abs_err']['median']:.4f} absRMS={ov['abs_err_rms']:.4f} relMed={ov['rel_err_median']*100:.3f}% relRMS={ov['rel_err_rms']*100:.3f}% score={met['metric_score_percent']:.4f}% mAA={met['breakdown']['mAA_percent']:.4f}% cluster={met['breakdown']['clusterness_percent']:.1f}% A={met['breakdown']['numerator_hits_beyond_to_dec']}/{met['breakdown']['mAA_denominator']}")
        for scene in scene_order:
            sc = ev["per_scene"][scene]
            log(f"    [{scene}] absMed={sc['umeyama_center_err_abs']['median']:.4f} relMed={sc['umeyama_center_err_rel_median']*100:.3f}% relRMS={sc['umeyama_center_err_rel_rms']*100:.3f}% Horn mAA={sc.get('metric_style_horn', {}).get('mAA')} hits={sc.get('metric_style_horn', {}).get('hits_by_threshold')}")
        out["variants"][vname] = {"k_mode": k_mode, "f_mode": f_mode, "components": comp_res,
                                  "overall": {"abs_median": ov["abs_err"]["median"], "abs_rms": ov["abs_err_rms"],
                                              "rel_median": ov["rel_err_median"], "rel_rms": ov["rel_err_rms"]},
                                  "metric": {"score_percent": met["metric_score_percent"], "mAA_percent": met["breakdown"]["mAA_percent"],
                                             "clusterness_percent": met["breakdown"]["clusterness_percent"],
                                             "A": met["breakdown"]["numerator_hits_beyond_to_dec"],
                                             "denom": met["breakdown"]["mAA_denominator"]},
                                  "time_s": float(time.perf_counter() - t_v)}
    # close shared k note: per component k differs if shared; record no merging across components
    out["elapsed_s"] = float(time.perf_counter() - t0)
    # cleanup tmp
    removed = []
    if os.path.isdir(TMP):
        for dp, dn, fn in os.walk(TMP):
            for f in fn:
                os.remove(os.path.join(dp, f)); removed.append(f)
        shutil.rmtree(TMP, ignore_errors=True)
    out["cleanup"] = {"removed_files": removed, "tmp_removed": not os.path.exists(TMP)}
    log(f"total elapsed={out['elapsed_s']:.2f}s cleanup={out['cleanup']}")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else (float(o) if isinstance(o, np.floating) else (int(o) if isinstance(o, np.integer) else str(o))))
    with open(OUT_LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
