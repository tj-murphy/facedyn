"""Every analysis choice, in one place.

All notebooks read their settings from here, so they always agree.
Changing a value here changes the settings "fingerprint" (see helpers.py),
and any saved results made with the old settings are then flagged as out of
date. The reasons for each choice are in ../analysis_plan.md.
"""

CONFIG = {
    # --- Which data (plan section 2.1) ---
    "conditions": ["posed", "spoken"],  # spoken2 stays locked until notebook 07
    "emotions": ["angry", "happy", "sad"],  # neutral dropped: posed has none
    "min_tracking_success": 0.90,  # a video needs a face found in at least 90% of frames
    # --- Cleaning the frames (plan section 2.2) ---
    "min_confidence": 0.90,  # frames the tracker was less sure about are filled in
    "target_fps": 25,  # every video is put on 25 frames per second
    "smoothing_window": 3,  # frames; matches Cuve et al. (2026)
    "n_time_points": 100,  # the stretched-to-equal-length copy (sensitivity check)
    # --- Cross-validation (plan section 4) ---
    "cv_n_splits": 5,  # people split into 5 groups
    "cv_n_repeats": 10,  # the split is reshuffled and repeated 10 times
    "random_state": 2026,  # the seed: makes every random step repeatable
    # --- NMF (plan section 3) ---
    "nmf_rank": 3,  # fixed in advance: the rank Cuve et al. (2026) chose for this dataset
    "nmf_rank_grid": list(range(2, 11)),  # ranks shown in the descriptive sweep (notebook 01)
    "nmf_sweep_replicates": 5,  # held-out masks per rank in the sweep
    "nmf_cophenetic_frames": 2000,  # frames sampled for the cophenetic check (its cost grows with n squared)
    "nmf_cophenetic_runs": 20,  # NMF restarts per rank for the cophenetic check
}
