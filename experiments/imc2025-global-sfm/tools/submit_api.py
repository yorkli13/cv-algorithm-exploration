import sys
import traceback

from kaggle.api.kaggle_api_extended import KaggleApi

kernel = sys.argv[1]
version = int(sys.argv[2])
message = sys.argv[3] if len(sys.argv) > 3 else "CPU fallback"

api = KaggleApi()
api.authenticate()
try:
    result = api.competition_submit_code(
        file_name="submission.csv",
        message=message,
        competition="image-matching-challenge-2025-ongoing",
        kernel=kernel,
        kernel_version=version,
    )
    print("RESULT:", result)
except Exception as exc:
    print("EXC TYPE:", type(exc))
    print("EXC REPR:", repr(exc))
    print("EXC STR:", str(exc))
    for attr in ("response", "body", "status_code", "details", "message"):
        if hasattr(exc, attr):
            print(attr, "=>", repr(getattr(exc, attr)))
    traceback.print_exc()
