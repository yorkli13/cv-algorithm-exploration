#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-039 post-hoc diagnostic (NOT pre-registered; does NOT replace the pre-registered EXP-039 verdict):
B1 outlier-rejection variant with S4 joint-stage iteration budget raised from 800 to 2000
(only max_nfev of S4 changes; tracks, outlier gate >8px / min 2 obs, loss soft_l1 f_scale=4, sqc param,
pinhole jointR init, gauge and evaluation identical to EXP-039 B1_outlier_reject).
Motivation: in the clean EXP-039 run, B1 comp1 S4 hit 800/800 status=0 while cost was still dropping
(5210.0->4122.3) and metric improved to 55.56%/38.46%; this diagnostic checks whether the gain holds
when the continuation stage is allowed to converge.
Outputs: EXP-039_posthoc_results.json, EXP-039_posthoc_analysis.log, EXP-039_submission_posthoc_B1_S4cap2000.csv
(temp files in EXP-039_tmp cleaned).
"""
import os
import sys
sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import time, json, shutil, traceback, importlib.util
from datetime import datetime, timezone
import numpy as np, cv2, psutil
cv2.setNumThreads(4)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace"); sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SCRIPT_PATH = os.path.abspath(__file__)
EXP_DIR = os.path.dirname(SCRIPT_PATH)
ROOT = os.path.dirname(os.path.dirname(EXP_DIR))
TMP_DIR = os.path.join(EXP_DIR, "EXP-039_tmp")
E39_PATH = os.path.join(EXP_DIR, "EXP-039_robust_track_ba.py")
OUT_JSON = os.path.join(EXP_DIR, "EXP-039_posthoc_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-039_posthoc_analysis.log")
OUT_SUB = "EXP-039_submission_posthoc_B1_S4cap2000.csv"
LOG = []


def log(msg=""):
    s = str(msg); print(s, flush=True); LOG.append(s)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def main():
    t0 = time.perf_counter()
    os.makedirs(TMP_DIR, exist_ok=True)
    M39 = load("exp039_for_posthoc", E39_PATH)
    M39.M38.TMP_DIR = TMP_DIR; M39.M37.TMP_DIR = TMP_DIR
    sampler = M39.E33.ResourceSampler(interval=0.1); sampler.start()
    cpu0 = psutil.Process().cpu_times()
    log("=" * 100)
    log("EXP-039 POST-HOC diagnostic (not pre-registered): B1 outlier rejection with S4 joint cap 800 -> 2000 (ETs, pure CPU 4 threads)")
    log(f"started UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} | script sha256={M39.sha256_file(SCRIPT_PATH)[:16]}..")
    log("=" * 100)
    base = M39.M38.prepare_static()
    pipe = M39.M38.run_pipeline_datasets(base)
    log(f"flow reproduction: ra_ok={pipe['repro']['ra_ok']} ta_ok={pipe['repro']['ta_ok']} pools_ok={pipe['repro']['pools_ok']}")
    stages = M39.STAGE_BASE + [{"name": "S4_joint_all_after_outlier_reject", "active": "all", "cap": 2000, "loss": "soft_l1", "f_scale": 4.0}]
    rec = M39.run_variant_flow("posthoc_B1_S4cap2000", "posthoc_not_preregistered",
                               "post-hoc: B1 outlier rejection on baseline top-2000 tracks with S4 joint cap 2000 (all else identical)",
                               "baseline_top2000", None, stages, M39.FILTER_B1, OUT_SUB, base, pipe)
    M39.log_run(rec)
    LOG.extend(M39.LOG_LINES)
    main_res = json.load(open(os.path.join(EXP_DIR, "EXP-039_results.json"), "r", encoding="utf-8"))
    main_b1 = main_res["runs"]["B1_outlier_reject"]
    base_rec = main_res["runs"]["baseline_repro"]
    cr = M39.criteria_for_variant(rec, base_rec, True, True)
    log(f"\nPOST-HOC criteria vs reproduced EXP-037 baseline (sanity/baseline assumed ok from main run): ba_converged={cr['ba_converged']} ({cr['ba_converged_components']}) strict_all_stages={cr['strict_converged_all_stages']} | score={cr['metric_score_percent']:.4f}% mAA={cr['metric_mAA_percent']:.4f}% cluster={cr['metric_clusterness_percent']:.1f}% A={cr['A_over_52']} | center red% {[round(cr['center_metrics'][m]['reduction']*100,2) for m in ('abs_median','abs_rms','rel_median','rel_rms')]} | positive(per EXP-039 rule)={cr['positive']} verdict={cr['verdict']}")
    for cid in (0, 1):
        info = rec["ba"][f"comp{cid}"]; b1 = main_b1["ba"][f"comp{cid}"]
        log(f"  comp{cid}: main B1 final {b1['final_stage']} success={b1['final_stage_success']} status={b1['final_stage_status']} nfev={b1['final_stage_nfev']}/{b1['final_stage_max_nfev']} cost_fs4={b1['cost_final_final_dataset_fs4']:.4f} | posthoc final success={info['final_stage_success']} status={info['final_stage_status']} nfev={info['final_stage_nfev']}/{info['final_stage_max_nfev']} cost_fs4={info['cost_final_final_dataset_fs4']:.4f} all_stages_success={info['all_stages_success']} ok_ba_converged={info['ok_ba_converged']}")
    log(f"  metric main B1: {main_b1['metric_summary']['score_percent']:.4f}%/{main_b1['metric_summary']['mAA_percent']:.4f}%/{main_b1['metric_summary']['clusterness_percent']:.1f}% vs posthoc: {rec['metric_summary']['score_percent']:.4f}%/{rec['metric_summary']['mAA_percent']:.4f}%/{rec['metric_summary']['clusterness_percent']:.1f}%")
    log(f"  center main B1: absMed={main_b1['centers_summary']['abs_median']:.6f} absRMS={main_b1['centers_summary']['abs_rms']:.6f} relMed={main_b1['centers_summary']['rel_median']*100:.4f}% relRMS={main_b1['centers_summary']['rel_rms']*100:.4f}% | posthoc: absMed={rec['centers_summary']['abs_median']:.6f} absRMS={rec['centers_summary']['abs_rms']:.6f} relMed={rec['centers_summary']['rel_median']*100:.4f}% relRMS={rec['centers_summary']['rel_rms']*100:.4f}%")
    sampler.stop(); cpu1 = psutil.Process().cpu_times()
    wall = time.perf_counter() - t0
    res_summary = M39.E33.resource_summary(sampler, cpu0, cpu1, wall)
    # cleanup
    cleanup = {"removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
    if os.path.isdir(TMP_DIR):
        for dirpath, _, filenames in os.walk(TMP_DIR):
            for fn in filenames:
                fp = os.path.join(dirpath, fn)
                cleanup["removed_bytes"] += int(os.path.getsize(fp)); cleanup["removed_files"].append(os.path.relpath(fp, ROOT).replace("\\", "/")); os.remove(fp)
        shutil.rmtree(TMP_DIR, ignore_errors=True); cleanup["tmp_dir_removed"] = not os.path.exists(TMP_DIR)
    out = {"meta": {"note": "POST-HOC diagnostic, NOT pre-registered; does not replace EXP-039 pre-registered verdict (negative).",
                    "script": os.path.basename(SCRIPT_PATH), "script_sha256": M39.sha256_file(SCRIPT_PATH),
                    "started_utc": main_res["meta"]["started_utc"], "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
           "change_vs_B1": {"S4_max_nfev": [800, 2000], "other_config_identical": True},
           "run": rec, "criteria_vs_reproduced_baseline": cr,
           "comparison_vs_main_B1": {"main_score_percent": main_b1["metric_summary"]["score_percent"], "posthoc_score_percent": rec["metric_summary"]["score_percent"],
                                     "main_mAA_percent": main_b1["metric_summary"]["mAA_percent"], "posthoc_mAA_percent": rec["metric_summary"]["mAA_percent"],
                                     "main_rel_rms": main_b1["centers_summary"]["rel_rms"], "posthoc_rel_rms": rec["centers_summary"]["rel_rms"]},
           "resources": res_summary, "cleanup": cleanup, "wall_s": wall}
    M39.write_json(OUT_JSON, out)
    log(f"\nwall={wall:.2f}s resources={json.dumps(M39.M37.sanitize(res_summary))} cleanup={cleanup['removed_files']} removed_bytes={cleanup['removed_bytes']} tmp_dir_removed={cleanup['tmp_dir_removed']}")
    with open(OUT_LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        try:
            log("FATAL EXCEPTION:\n" + tb)
            with open(OUT_LOG, "w", encoding="utf-8") as f:
                f.write("\n".join(LOG) + "\n")
        except Exception:
            pass
        raise
