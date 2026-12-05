# Decisions log
- 2026-12-05 Download only the non-video files (2 GB of 720 GB). Video is sampled later, for OpenGVL only.
- 2026-12-05 The active hand is detected per episode (largest jaw range): the idle gripper reports a constant (~1.0).
- 2026-12-05 Grasp completeness = "jaw opens, then returns to rest". A zig-zag open/close/open pattern failed on thick objects, where the closing amplitude is small.
- 2026-12-05 Selectivity thresholds are set on the full natural distribution, not a pre-cleaned pool (avoids understating good-data rejection).
- 2026-12-05 The blacked top camera is documented in the card, so it is treated as metadata, not a defect. Duplicates are undocumented, so they are reported as a finding.
