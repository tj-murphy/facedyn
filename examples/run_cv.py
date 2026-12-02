"""Run a long cross-validation one fold at a time, saving each fold as it ends.

Why: one fold of the full facedyn pipeline (with Boruta) takes about 45
minutes, and Q1 needs 100 of them. Run as a single call, a crash, a sleeping
laptop or a closed notebook would lose everything. Here each fold is saved to
cache/<name>_<settings fingerprint>/ the moment it finishes; running again
skips the folds already saved, so the run picks up where it stopped.

The folds are exactly those of notebook 00 (results/cv_folds.csv), and every
fold calls facedyn's cross_validate_pipeline, so the result is the same as
one big call; it is just saved in pieces.

Run from a terminal (recommended for long runs, plugged in):

    cd analysis
    caffeinate -i python run_cv.py q1            # 6 folds at a time
    caffeinate -i python run_cv.py q1 --workers 4

`caffeinate -i` stops the Mac from sleeping while it runs. A progress bar
shows folds done, time left and the expected finish time; the same lines go
to progress.log in the run's folder, so you can check from another window:

    tail -f cache/q1_*/progress.log

Notebook 02 only loads the saved folds (seconds). If some are missing it
stops and says how far the run has got, so a notebook can never start a
second copy of a run that is already going in a terminal.
"""

import argparse
import json
import os
import time
import warnings
from datetime import datetime, timedelta

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm.auto import tqdm

from facedyn import CVPipelineResult, cross_validate_pipeline
from facedyn.splitting import RepeatedStratifiedGroupKFold
from helpers import CACHE, RESULTS, config_hash, load_cache
from settings import CONFIG

DEFAULT_WORKERS = 6  # MacBook Air M2: 4 fast + 4 slow cores; 6 leaves room to use the laptop


class FixedSplit:
    """A cross-validator that yields one given (train, test) split."""

    def __init__(self, train, test):
        self.train, self.test = np.asarray(train), np.asarray(test)

    def split(self, X=None, y=None, groups=None):
        yield self.train, self.test

    def get_n_splits(self, X=None, y=None, groups=None):
        return 1


def fold_plan(videos, condition):
    """(repeat, fold, test videos) for each fold, exactly as notebook 00 made them."""
    cv = RepeatedStratifiedGroupKFold(
        n_splits=CONFIG["cv_n_splits"],
        n_repeats=CONFIG["cv_n_repeats"],
        random_state=CONFIG["random_state"],
    )
    v = videos[videos["condition"] == condition].reset_index()
    for i, (_, test) in enumerate(cv.split(v, v["emotion"], v["participant"])):
        yield (i // CONFIG["cv_n_splits"], i % CONFIG["cv_n_splits"],
               v["video_filename"].iloc[test].tolist())


def check_folds_match_00(plan_rows):
    """Stop if the folds differ from the ones notebook 00 saved."""
    saved = pd.read_csv(RESULTS / "cv_folds.csv").set_index(["condition", "repeat", "fold"])
    for condition, repeat, fold, n_test in plan_rows:
        expected = saved.loc[(condition, repeat, fold), "test_videos"]
        if n_test != expected:
            raise RuntimeError(f"Fold {condition} r{repeat} f{fold} has {n_test} test videos; "
                               f"notebook 00 saved {expected}. Re-run 00_prepare_data.")


def _relabel(result, repeat, fold):
    """A one-fold result is labelled repeat 0, fold 0; give it its real numbers."""
    for table in (result.oof, result.selected_aus, result.selected_features):
        table["repeat"], table["fold"] = repeat, fold
    result.scores = result.scores.reset_index().assign(repeat=repeat, fold=fold) \
        .set_index(["repeat", "fold"])
    result.nmf_bases = {(repeat, fold): b for b in result.nmf_bases.values()}
    result.fold_models = {(repeat, fold): m for m in result.fold_models.values()}
    return result


def run_one_fold(frames, labels, groups, test_videos, repeat, fold, path, pipeline_kwargs):
    """Fit the pipeline on one fold and save the result to `path`."""
    start = time.perf_counter()
    order = pd.Index(pd.unique(frames["video_filename"]))  # the order facedyn uses
    is_test = order.isin(test_videos)
    cv = FixedSplit(np.flatnonzero(~is_test), np.flatnonzero(is_test))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        result = cross_validate_pipeline(
            frames, labels=labels, groups=groups, cv=cv, smoother=False,
            random_state=CONFIG["random_state"], keep_bases=True, keep_models=True,
            **pipeline_kwargs,
        )
    result = _relabel(result, repeat, fold)
    tmp = path.with_suffix(".tmp")
    joblib.dump(result, tmp, compress=3)
    os.replace(tmp, path)  # only a complete file ever gets the final name
    return path.name, time.perf_counter() - start


def run_folds(name, jobs, n_workers=DEFAULT_WORKERS, seconds_per_fold=None):
    """Run every job not yet saved, n_workers at a time, with a progress bar.

    jobs: list of dicts with keys `key` (file stem), and the arguments of
    run_one_fold except `path`. Returns the run folder.
    """
    folder = CACHE / f"{name}_{config_hash()}"
    folder.mkdir(exist_ok=True)
    log_path = folder / "progress.log"

    def log(message):
        line = f"{datetime.now():%d %b %H:%M}  {message}"
        with open(log_path, "a") as f:
            f.write(line + "\n")
        return line

    pending = [j for j in jobs if not (folder / f"{j['key']}.joblib").exists()]
    done = len(jobs) - len(pending)
    if not pending:
        print(f"{name}: all {len(jobs)} folds already saved in {folder.name}/")
        return folder

    workers = min(n_workers, len(pending))
    msg = f"{name}: {done}/{len(jobs)} folds saved; running {len(pending)} on {workers} workers."
    if seconds_per_fold:
        # A first guess before any fold has finished. Running several folds at
        # once slows each one a little, and the slow cores are about half
        # speed, so assume ~70% of ideal parallel speed-up.
        hours = len(pending) * seconds_per_fold / (workers * 0.7) / 3600
        finish = datetime.now() + timedelta(hours=hours)
        msg += f" First guess: about {hours:.1f} h, finishing around {finish:%a %H:%M}."
    print(log(msg))

    calls = (
        delayed(run_one_fold)(
            j["frames"], j["labels"], j["groups"], j["test_videos"], j["repeat"], j["fold"],
            folder / f"{j['key']}.joblib", j["pipeline_kwargs"],
        )
        for j in pending
    )
    start = time.time()
    bar = tqdm(total=len(jobs), initial=done, desc=name, unit="fold", smoothing=0)
    finished_now = 0
    for key, seconds in Parallel(n_jobs=workers, return_as="generator_unordered")(calls):
        finished_now += 1
        bar.update(1)
        # Time left = remaining folds x average wall time per fold so far.
        per_fold = (time.time() - start) / finished_now
        left = (len(pending) - finished_now) * per_fold
        finish = datetime.now() + timedelta(seconds=left)
        bar.set_postfix_str(f"finish ≈ {finish:%a %H:%M}")
        log(f"{key} done in {seconds / 60:.0f} min; {done + finished_now}/{len(jobs)}; "
            f"about {left / 3600:.1f} h left (finish ≈ {finish:%a %H:%M})")
    bar.close()
    print(log(f"{name}: finished all {len(jobs)} folds."))
    return folder


def load_folds(folder, keys):
    """Combine the saved one-fold results into one CVPipelineResult."""
    parts = [joblib.load(folder / f"{k}.joblib") for k in keys]
    return CVPipelineResult(
        oof=pd.concat([p.oof for p in parts], ignore_index=True),
        scores=pd.concat([p.scores for p in parts]).sort_index(),
        selected_aus=pd.concat([p.selected_aus for p in parts], ignore_index=True),
        selected_features=pd.concat([p.selected_features for p in parts], ignore_index=True),
        classes=parts[0].classes,
        nmf_bases={k: v for p in parts for k, v in p.nmf_bases.items()},
        fold_models={k: v for p in parts for k, v in p.fold_models.items()},
    )


# --------------------------------------------------------------------------
# Q1 (notebook 02)
# --------------------------------------------------------------------------

def _analyses():
    """Each long run: which conditions, and what differs from facedyn defaults."""
    return {
        # The full default pipeline within each condition.
        "q1": {"conditions": CONFIG["conditions"], "pipeline_kwargs": {}},
    }


ANALYSES = ["q1"]


def q1_jobs(frames, videos, conditions=None, max_repeat=None, pipeline_kwargs=None):
    """One job per (condition, repeat, fold), ordered repeat by repeat.

    Ordering by repeat means a partly finished run already holds complete
    repeats for both conditions.
    """
    conditions = conditions or CONFIG["conditions"]
    pipeline_kwargs = pipeline_kwargs or {}  # {} = facedyn defaults throughout (incl. Boruta)
    smth_cols = [c for c in frames.columns if c.startswith("smth_AU")]
    per_condition, checks = {}, []
    for condition in conditions:
        f = frames.loc[frames["condition"] == condition, ["video_filename", "frame", *smth_cols]]
        v = videos[videos["condition"] == condition].set_index("video_filename")
        for repeat, fold, test in fold_plan(videos, condition):
            checks.append((condition, repeat, fold, len(test)))
            if max_repeat is not None and repeat > max_repeat:
                continue
            per_condition.setdefault(condition, []).append({
                "key": f"{condition}_r{repeat}_f{fold}",
                "condition": condition, "repeat": repeat, "fold": fold,
                "frames": f, "labels": v["emotion"], "groups": v["participant"],
                "test_videos": test,
                "pipeline_kwargs": pipeline_kwargs,
            })
    check_folds_match_00(checks)
    # Interleave: posed r0, spoken r0, posed r1, ...
    jobs = [j for group in zip(*per_condition.values()) for j in group]
    return jobs


def run_analysis(name="q1", n_workers=DEFAULT_WORKERS, conditions=None, max_repeat=None):
    """Run (or resume) one long analysis; returns the run folder and its jobs."""
    spec = _analyses()[name]
    frames = load_cache("frames_clean")
    videos = load_cache("videos")
    conditions = [c for c in (conditions or spec["conditions"]) if c in spec["conditions"]]
    jobs = q1_jobs(frames, videos, conditions, max_repeat, spec["pipeline_kwargs"])
    timing = json.loads((RESULTS / "timing.json").read_text())
    folder = run_folds(name, jobs, n_workers, seconds_per_fold=timing["seconds_per_fit_posed"])
    return folder, jobs


def run_q1(n_workers=DEFAULT_WORKERS, conditions=None, max_repeat=None):
    """Run (or resume) Q1 (kept for older calls; same as run_analysis("q1"))."""
    return run_analysis("q1", n_workers, conditions, max_repeat)


def run_folder(name="q1"):
    """Where an analysis's folds are saved (tied to the current settings)."""
    return CACHE / f"{name}_{config_hash()}"


def q1_folder():
    return run_folder("q1")


def load_run(name="q1", allow_partial=False, folder=None):
    """Load an analysis's saved folds as {condition: CVPipelineResult}.

    Stops with a progress report if folds are missing, unless allow_partial
    (then only complete repeats are used, and the results are preliminary).
    """
    folder = folder or run_folder(name)
    videos = load_cache("videos")
    results, missing = {}, 0
    for condition in _analyses()[name]["conditions"]:
        plan = [(r, f) for r, f, _ in fold_plan(videos, condition)]
        saved = {(r, f) for r, f in plan if (folder / f"{condition}_r{r}_f{f}.joblib").exists()}
        missing += len(plan) - len(saved)
        complete = [r for r in sorted({r for r, _ in plan})
                    if all((r, f) in saved for f in range(CONFIG["cv_n_splits"]))]
        if not allow_partial:
            complete = complete if len(saved) == len(plan) else []
        if complete:
            keys = [f"{condition}_r{r}_f{f}" for r in complete for f in range(CONFIG["cv_n_splits"])]
            results[condition] = load_folds(folder, keys)
    if missing and not allow_partial:
        log = folder / "progress.log"
        last = log.read_text().strip().splitlines()[-1] if log.exists() else "no run started"
        raise RuntimeError(
            f"{name} is not finished: {missing} folds still to run. Last progress line:\n  {last}\n"
            f"Start or resume it in a terminal:  cd analysis && caffeinate -i python run_cv.py {name}"
        )
    return results


def load_q1(allow_partial=False, folder=None):
    """Load Q1's saved folds (same as load_run("q1"))."""
    return load_run("q1", allow_partial, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("analysis", choices=ANALYSES)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--condition", choices=CONFIG["conditions"], default=None,
                        help="Run only this condition (default: all the analysis uses).")
    parser.add_argument("--max-repeat", type=int, default=None,
                        help="Only run repeats 0..N (for testing).")
    args = parser.parse_args()
    conds = [args.condition] if args.condition else None
    run_analysis(args.analysis, args.workers, conds, args.max_repeat)
