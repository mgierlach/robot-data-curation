import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from robot_data_curation.cli import dataset_main


def _write_dataset(root, episodes):
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    feats = {"action": {"dtype": "float32", "shape": [3]}, "observation.state": {"dtype": "float32", "shape": [3]}}
    (root / "meta" / "info.json").write_text(json.dumps({"fps": 30, "robot_type": "toy", "features": feats}))
    a = np.concatenate(episodes).astype(np.float32)
    ep = np.concatenate([np.full(len(e), i) for i, e in enumerate(episodes)])
    fi = np.concatenate([np.arange(len(e)) for e in episodes])
    col = pa.FixedSizeListArray.from_arrays(pa.array(a.ravel()), 3)
    pq.write_table(pa.table({"action": col, "observation.state": col, "episode_index": ep, "frame_index": fi}),
                   root / "data" / "chunk-000" / "file-000.parquet")


def test_curate_dataset_flags_known_defects(tmp_path):
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 120)[:, None]
    eps = [np.sin(2 * np.pi * (t + rng.uniform())) * [1, 0.5, 0.2] for _ in range(30)]
    eps.append(eps[3].copy())                    # 30: duplicate of 3
    spike = eps[5].copy(); spike[60] += 5.0       # 31: one-frame jump
    eps.append(spike)
    eps.append(eps[7][:10])                      # 32: truncated
    _write_dataset(tmp_path / "toy", eps)
    dataset_main([str(tmp_path / "toy"), "--out", str(tmp_path / "out")])
    s = json.loads((tmp_path / "out" / "toy" / "summary.json").read_text())
    import pandas as pd
    d = pd.read_csv(tmp_path / "out" / "toy" / "episodes.csv", index_col="episode")
    assert d.loc[30, "action"] == "drop" and "duplicate" in d.loc[30, "reasons"]
    assert "discontinuity" in d.loc[31, "reasons"]
    assert "too_short" in d.loc[32, "reasons"]
    assert s["drop"] == 1 and (d.iloc[:30].action == "keep").all()
