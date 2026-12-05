from huggingface_hub import hf_hub_download
for t in ["sft/box", "sft/wire", "sft/zupa", "mid-train/candy_mamba", "mid-train/cereal_chocapic", "mid-train/glue"]:
    for cam in ["wrist_left", "wrist_right"]:
        print(hf_hub_download("LuteCorp/soft-yubi-100h", f"{t}/videos/observation.images.{cam}/chunk-000/file-000.mp4",
                              repo_type="dataset", local_dir="data/soft-yubi-100h"), flush=True)
