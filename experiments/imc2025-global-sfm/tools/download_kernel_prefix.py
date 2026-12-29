import os
import sys
import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

owner, slug = sys.argv[1].split("/")
prefix = sys.argv[2]
out_dir = sys.argv[3]
os.makedirs(out_dir, exist_ok=True)

api = KaggleApi()
api.authenticate()
with api.build_kaggle_client() as kaggle:
    req = ApiListKernelSessionOutputRequest()
    req.user_name = owner
    req.kernel_slug = slug
    resp = kaggle.kernels.kernels_api_client.list_kernel_session_output(req)

for f in resp.files:
    if not f.file_name.startswith(prefix):
        continue
    path = os.path.join(out_dir, f.file_name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    r = requests.get(f.url, stream=True, timeout=120)
    r.raise_for_status()
    with open(path, "wb") as out:
        for chunk in r.iter_content(chunk_size=1024 * 256):
            out.write(chunk)
    print("downloaded", path, os.path.getsize(path))
