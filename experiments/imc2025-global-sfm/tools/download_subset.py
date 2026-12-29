import os
import csv
import socket
import sys
import time

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "image-matching-challenge-2025-ongoing"
DATA = r"E:\code\cv_practice\projects\imc2025\data\raw"
LIST = r"E:\code\cv_practice\projects\imc2025\data\file_list_all.csv"

prefixes = sys.argv[1:] or ["train/ETs/"]
socket.setdefaulttimeout(90)
api = KaggleApi()
api.authenticate()

rows = []
with open(LIST, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if any(row["name"].startswith(p) for p in prefixes):
            rows.append(row)

print(f"selected {len(rows)} files for prefixes {prefixes}")
for row in rows:
    name = row["name"]
    size = int(row["size"])
    dest_dir = os.path.join(DATA, os.path.dirname(name))
    os.makedirs(dest_dir, exist_ok=True)
    out = os.path.join(dest_dir, os.path.basename(name))
    if os.path.exists(out) and os.path.getsize(out) == size:
        print("skip", name)
        continue
    print("download", name, size, flush=True)
    for attempt in range(3):
        try:
            api.competition_download_file(COMP, name, path=dest_dir, force=True, quiet=True)
            break
        except Exception as e:
            print(f"  retry {attempt + 1}/3: {type(e).__name__}: {str(e)[:160]}", flush=True)
            time.sleep(3 * (attempt + 1))
    # The current kaggle API client writes redirected downloads to a file
    # literally named "DownloadDataFile" instead of the requested basename.
    tmp = os.path.join(dest_dir, "DownloadDataFile")
    if not os.path.exists(out) and os.path.exists(tmp):
        tmp_size = os.path.getsize(tmp)
        if tmp_size == size:
            os.replace(tmp, out)
        else:
            print(f"  bad temp size {tmp_size} != {size}", flush=True)
            os.remove(tmp)
    if os.path.exists(out):
        print("  ok", os.path.getsize(out), out, flush=True)
    else:
        print("  MISSING", out, flush=True)
