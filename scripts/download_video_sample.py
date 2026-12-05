"""Download the first top-camera video file for a few tasks with a working top camera."""
import sys
from huggingface_hub import hf_hub_download
TASKS = sys.argv[1:] or ["sft/box", "sft/wire", "sft/zupa", "mid-train/candy_mamba", "mid-train/cereal_chocapic", "mid-train/glue"]
for t in TASKS:
    p = hf_hub_download("LuteCorp/soft-yubi-100h", f"{t}/videos/observation.images.top/chunk-000/file-000.mp4",
                        repo_type="dataset", local_dir="data/soft-yubi-100h")
    print(p, flush=True)
