import sys
import os
import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

owner, slug = sys.argv[1].split("/")
wanted = sys.argv[2] if len(sys.argv) > 2 else "submission.csv"
out_dir = sys.argv[3] if len(sys.argv) > 3 else "."

api = KaggleApi()
api.authenticate()
with api.build_kaggle_client() as kaggle:
    req = ApiListKernelSessionOutputRequest()
    req.user_name = owner
    req.kernel_slug = slug
    resp = kaggle.kernels.kernels_api_client.list_kernel_session_output(req)

print("files:")
for f in resp.files:
    print(f.file_name, getattr(f, "total_size", "?"))
    if f.file_name == wanted or f.file_name.endswith("/" + wanted):
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, wanted)
        r = requests.get(f.url, stream=True, timeout=120)
        r.raise_for_status()
        with open(path, "wb") as out:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    out.write(chunk)
        print("downloaded", path, os.path.getsize(path))

if getattr(resp, "log", None):
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, slug + ".log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(resp.log)
    print("downloaded log", log_path, len(resp.log))
