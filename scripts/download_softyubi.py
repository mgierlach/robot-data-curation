"""Download all non-video files of LuteCorp/soft-yubi-100h (PolyForm Noncommercial; research use only, no redistribution)."""
from huggingface_hub import snapshot_download

path = snapshot_download(
    "LuteCorp/soft-yubi-100h",
    repo_type="dataset",
    local_dir="data/soft-yubi-100h",
    ignore_patterns=["*/videos/*", "*.mp4"],
    max_workers=8,
)
print("done", path)
