import numpy as np
import matplotlib.pyplot as plt
import math
import os
from pathlib import Path
import matplotlib.patches as mpatches
import pandas as pd
from scipy.stats import t as student_t
import model_core
import utilities
from utilities import UPRIGHT, UPSIDE_DOWN, is_congruent, summarize_rt_block

# Plot: Comparison between aCCE values, simulated from the model, and actual experimental data
# (Exp. 2 of Lohmann et al. 2019)

# 'consistent mapping' here taken as 'no drift' condition, 'variable mapping' as 'constant drift' condition

# Timesteps - rough equivalence
soa_exp_onset = "MovementOnset" # in the data
soa_exp_partway = "OneHalf"
t_model_onset = 0
t_model_partway = 50 #

exp_data_rts = "Data/experimental_Lohmannetal2019Exp2/RawVerbalRT.dat"
data_folder = "Exp-Data/"

# Readout settings in the saved RT files.
alpha_lr_base = 0.05
threshold_base = 0.9


def _safe_load_model_rts(testfolder, folder="Exp-Data/", alpha_lr=None, threshold=None, t_reach=None):
    """Load or compute RTs_seq for a given model testfolder using utilities.run_rts_over_time.

    Returns the RTs_seq numpy array (timesteps x 17) or None on error.
    """
    try:
        kwargs = {}
        if alpha_lr is not None:
            kwargs["alpha_lr"] = alpha_lr
        if threshold is not None:
            kwargs["threshold"] = threshold
        # Run it as long as reach for now?
        if t_reach is not None:
            kwargs["t_to_run"] = t_reach
        RTs_seq = utilities.run_rts_over_time(testfolder, folder=folder, **kwargs)
        return RTs_seq
    except Exception as e:
        print(f"Error loading RTs_seq for {testfolder}: {e}")
        return None


def model_acce_from_RTs_seq(RTs_seq, t_idx):
    """Read the legacy sequence means when replication-level RTs are unavailable."""
    if RTs_seq is None or not 0 <= t_idx < RTs_seq.shape[0]:
        return None

    # Columns 5 to 8 contain congruent upright/rotated, then incongruent upright/rotated.
    cong_u, cong_ud, incong_u, incong_ud = RTs_seq[t_idx, 5:9]
    upright = float(incong_u - cong_u)
    upsidedown = float(incong_ud - cong_ud)
    return {
        "upright": upright,
        "upsidedown": upsidedown,
        "overall": (upright + upsidedown) / 2,
    }


def model_run_path(filename):
    path = Path(data_folder) / filename
    if not path.name.lower().endswith(".npz"):
        path = path.with_name(path.name + ".npz")
    return path


def model_acce_from_saved_rts(filename, timestep):
    """Summarize contrasts by saved block, or by eight-trial replication for legacy runs."""
    path = model_run_path(filename)
    with np.load(path) as run:
        rows = run["rt_data"]
        if "res_data" in run.files and not np.all(run["res_data"][:, 0, 4] == timestep):
            raise ValueError(f"{path.name}: saved stimulus step does not match t={timestep}")

        block_ids = run["block_ids"] if "block_ids" in run else None
        trial_drifts = run["trial_drifts"] if block_ids is not None else None

    return summarize_model_rts(rows, timestep, path.name, block_ids=block_ids, trial_drifts=trial_drifts)


def summarize_model_rts(rows, timestep, source, *, replayed=False, block_ids=None, trial_drifts=None):
    if block_ids is not None:
        if block_ids.shape != (len(rows),) or trial_drifts.shape != block_ids.shape:
            raise ValueError(f"{source}: block replay requires the full trial-level archive")
        summaries = []
        for block in np.unique(block_ids):
            mask = block_ids == block
            stats = summarize_rt_block(rows[mask], timestep, trial_drifts[mask])
            summaries.append([stats[orientation]["acce"] for orientation in ("upright", "upsidedown", "overall")])
        values = np.asarray(summaries)
        complete = np.isfinite(values).all(axis=1)
        count = int(complete.sum())
        action = "replayed" if replayed else "loaded"
        print(f"t={timestep}: {action} {source} ({count}/{len(values)} usable blocks)")
        if not count:
            return None
        stats = {"n_replications": count}
        for label, sample in zip(("upright", "upsidedown", "overall"), values[complete].T):
            stats[label] = float(sample.mean())
            stats[f"se_{label}"] = float(sample.std(ddof=1) / math.sqrt(count)) if count > 1 else 0.0
        return stats

    trials_per_rep = 8
    if rows.ndim != 2 or rows.shape[1] != 4 or len(rows) % trials_per_rep:
        raise ValueError(f"{source}: expected RT data in complete eight-trial blocks")
    rt = rows[:, 0].reshape(-1, trials_per_rep) - timestep
    orientation = rows[:, 1].reshape(rt.shape)
    congruent = np.array([is_congruent(row[1:]) for row in rows], dtype=bool).reshape(rt.shape)
    valid = np.isfinite(rt) & (rt > 0)
    contrasts = {}
    complete = np.ones(len(rt), dtype=bool)
    for label, code in (("upright", UPRIGHT), ("upsidedown", UPSIDE_DOWN)):
        same = valid & (orientation == code)
        c_mask, i_mask = same & congruent, same & ~congruent
        complete &= (c_mask.sum(axis=1) == 2) & (i_mask.sum(axis=1) == 2)
        contrasts[label] = (np.where(i_mask, rt, 0).sum(axis=1)
                            - np.where(c_mask, rt, 0).sum(axis=1)) / 2
    count = int(complete.sum())
    action = "replayed" if replayed else "loaded"
    print(f"t={timestep}: {action} {source} ({count}/{len(rt)} complete replications)")
    if count == 0:
        if replayed:
            return None
        raise ValueError(f"{source}: no complete replications with valid RTs")

    contrasts["overall"] = (contrasts["upright"] + contrasts["upsidedown"]) / 2
    stats = {"n_replications": count}
    for label, values in contrasts.items():
        values = values[complete]
        stats[label] = float(values.mean())
        stats[f"se_{label}"] = float(values.std(ddof=1) / math.sqrt(count)) if count > 1 else 0.0
    return stats


def find_replay_trajectories(*filenames):
    """Prefer full trajectories over averaged trajectories for the same condition."""
    paths = [model_run_path(name) for name in filenames if name is not None]
    for path in paths:
        full = path if path.stem.endswith("_all") else path.with_name(path.stem + "_all.npz")
        if full.is_file():
            return full
    for path in paths:
        if path.is_file():
            return path
    raise FileNotFoundError(f"No saved model trajectories for {', '.join(path.name for path in paths)}")


def replay_model_rts(trajectories, timestep, alpha_lr, threshold, tail_steps):
    """Rerun the response accumulator on each saved focus trajectory."""
    core = model_core
    n_trials, n_steps, _ = trajectories.shape
    if not 0 <= timestep < n_steps:
        raise ValueError(f"Stimulation step {timestep} is outside the {n_steps}-step trajectory")
    trial = np.arange(n_trials)
    appearance = trajectories[:, 0, 3].astype(int)
    saved_stim = trajectories[:, 0, 4].astype(int)
    bottle = trajectories[trial, appearance, 0]
    finger, light = trajectories[trial, saved_stim, 1:3].T
    tactile = np.array([core.to_one_hot(value) for value in finger])
    distractor = np.array([core.to_one_hot(value) for value in light])
    matrices = np.stack([core.M_idle, core.M_reach, core.M_default, core.M_transport, core.M_putdown])
    targets = np.einsum("eij,nj->nei", matrices, distractor)
    grasp_targets = np.where((bottle == core.UPRIGHT)[:, None],
                             distractor @ core.M_upright.T, distractor @ core.M_upsidedown.T)
    initial_grasp = targets[:, 2].copy()

    evidence = np.full((n_trials, 2), 0.5)
    response = evidence.copy()
    crossed_at = np.full(n_trials, np.nan)
    for step in range(timestep, n_steps + tail_steps):
        # Optional late response window uses the final recorded allocation.
        focus = trajectories[:, min(step, n_steps - 1), -5:]
        targets[:, 2] = np.where((step >= appearance)[:, None], grasp_targets, initial_grasp)
        visual = np.einsum("ne,nei->ni", focus, targets)
        signal = core.W_vis * visual[:, None, :] + core.W_tac * tactile[:, None, :]
        signal /= signal.sum(axis=-1, keepdims=True)
        evidence += alpha_lr * signal.mean(axis=1)
        evidence /= evidence.sum(axis=1, keepdims=True)
        response += alpha_lr * evidence
        response /= response.sum(axis=1, keepdims=True)
        crossed_at[np.isnan(crossed_at) & (response.max(axis=1) >= threshold)] = step
        if np.isfinite(crossed_at).all():
            break
    return np.column_stack((crossed_at, bottle, finger, light))


def load_model_acce_by_timestep(replay_run, saved_files, timesteps, alpha_lr, threshold, t_reach,
                                *, replay_trajectories=None, replay_tail_steps=0):
    """Load base RTs when available, or replay trajectories for a custom readout."""
    results = {}
    replay_steps = []
    saved_files = saved_files or {}
    alpha_lr = alpha_lr_base if alpha_lr is None else alpha_lr
    threshold = threshold_base if threshold is None else threshold
    if (alpha_lr, threshold) != (alpha_lr_base, threshold_base):
        if not np.isfinite(alpha_lr) or alpha_lr <= 0 or not 0.5 < threshold < 1:
            raise ValueError("Replay needs alpha_lr > 0 and a response threshold between 0.5 and 1")
        if not isinstance(replay_tail_steps, (int, np.integer)) or replay_tail_steps < 0:
            raise ValueError("replay_tail_steps must be a nonnegative integer")
        trajectories_by_path = {}
        for timestep in timesteps:
            path = find_replay_trajectories(replay_trajectories, saved_files.get(timestep), replay_run)
            if path not in trajectories_by_path:
                with np.load(path) as run:
                    block_ids = run["block_ids"] if "block_ids" in run else None
                    trial_drifts = run["trial_drifts"] if block_ids is not None else None
                    trajectories_by_path[path] = run["res_data"], block_ids, trial_drifts
            trajectories, block_ids, trial_drifts = trajectories_by_path[path]
            rows = replay_model_rts(trajectories, timestep, alpha_lr, threshold, replay_tail_steps)
            late = np.count_nonzero(rows[:, 0] >= trajectories.shape[1])
            missing = np.count_nonzero(~np.isfinite(rows[:, 0]))
            print(f"t={timestep}: alpha_lr={alpha_lr}, threshold={threshold}, "
                  f"{late} late responses with final focus held, {missing} did not reach threshold")
            stats = summarize_model_rts(
                rows, timestep, path.name, replayed=True, block_ids=block_ids, trial_drifts=trial_drifts,
            )
            if stats is not None:
                stats["late_responses"] = late
            results[timestep] = stats
        return results

    for timestep in timesteps:
        filename = saved_files.get(timestep)
        if filename is not None:
            try:
                results[timestep] = model_acce_from_saved_rts(filename, timestep)
                continue
            except FileNotFoundError:
                print(f"t={timestep}: saved RT file not found: {filename}")
        replay_steps.append(timestep)

    if replay_steps:
        print(f"Using RT replay from {replay_run} for steps {replay_steps}")
        sequence = _safe_load_model_rts(
            replay_run, folder=data_folder, alpha_lr=alpha_lr, threshold=threshold, t_reach=t_reach,
        )
        for timestep in replay_steps:
            results[timestep] = model_acce_from_RTs_seq(sequence, timestep)
    return results


def is_congruent_exp_row(orient, light, tactile):
    """Return True if the trial (experimental row) is congruent according to the mapping described.

    Accepts orient: can be 'upright','upside-down', 1, -1, etc.; light: 'left'/'right' or numeric; tactile: 'thumb'/'index' or numeric.
    """
    # normalize inputs to simple strings when possible
    def norm(x):
        if x is None:
            return None
        if isinstance(x, str):
            return x.strip().lower()
        try:
            return int(x)
        except Exception:
            return x

    o = norm(orient)
    l = norm(light)
    t = norm(tactile)

    # interpret orientation
    upr = None
    if isinstance(o, int):
        upr = (o == 1)
    elif isinstance(o, str):
        upr = ('upr' in o) or (o == 'up')

    # interpret light and tactile
    left = None
    if isinstance(l, int):
        left = (l == 1)
    elif isinstance(l, str):
        left = ('left' in l)

    is_thumb = None
    if isinstance(t, int):
        is_thumb = (t == 1)
    elif isinstance(t, str):
        is_thumb = ('thumb' in t) or ('thal' in t)

    # apply congruency rules
    if upr is None or left is None or is_thumb is None:
        return False
    if upr:
        # congruent: left light + thumb OR right light + index
        if left and is_thumb:
            return True
        if (not left) and (not is_thumb):
            return True
        return False
    else:
        # upside-down: congruent is reversed
        if left and (not is_thumb):
            return True
        if (not left) and is_thumb:
            return True
        return False


def load_experiment_acce(path, soa_values=(soa_exp_onset, soa_exp_partway)):
    """Return {SOA: {mapping: {orientation: (mean, SEM, participant count)}}}."""
    try:
        df = pd.read_csv(path, sep=None, engine='python')
    except Exception as e:
        print(f"Could not read experimental data from {path}: {e}")
        return None

    # try to find column names in a case-insensitive way
    def find_col(prefixes):
        for p in prefixes:
            for c in df.columns:
                if p.lower() == c.lower():
                    return c
        return None

    col_rt = find_col(['RT', 'Rt', 'rt', 'ReactionTime'])
    col_orient = find_col(['BottleOrientation', 'Bottle', 'Orientation', 'bottleorientation'])
    col_light = find_col(['LightStimulation', 'Light', 'lightstimulation'])
    col_tac = find_col(['TactileStimulation', 'Tactile', 'tactilestimulation'])
    col_soa = find_col(['SOACondition', 'SOA', 'SoaCondition'])
    col_pid = find_col(['ParticipantID', 'Participant', 'PID'])
    col_map = find_col(['Mapping', 'mapping', 'Map', 'map', 'MappingCondition'])

    if None in (col_rt, col_orient, col_light, col_tac, col_soa, col_pid):
        print("Experimental file needs RT, bottle orientation, light, tactile, SOA and participant ID.")
        return None

    df[col_rt] = pd.to_numeric(df[col_rt], errors="coerce")
    df = df.loc[np.isfinite(df[col_rt]) & (df[col_rt] > 0) & df[col_pid].notna()].copy()
    results = {}
    for soa in soa_values:
        df_soa = df.loc[df[col_soa].astype(str) == str(soa)].copy()
        if df_soa.empty:
            df_soa = df.loc[df[col_soa].astype(str).str.contains(str(soa), case=False, na=False)].copy()
        if df_soa.empty:
            results[soa] = {}
            continue

        df_soa["is_congr"] = df_soa.apply(
            lambda row: is_congruent_exp_row(row[col_orient], row[col_light], row[col_tac]), axis=1
        )
        orient = df_soa[col_orient].astype(str).str.strip().str.lower()
        upright = orient.str.contains("upr") | orient.isin(["up", "1", "1.0"])
        df_soa["_orientation"] = np.where(upright, "upright", "upsidedown")
        df_soa["_mapping"] = df_soa[col_map].astype(str).str.strip().str.lower() if col_map else "all"

        by_mapping = {}
        for mapping, rows in df_soa.groupby("_mapping"):
            rt = rows.groupby([col_pid, "_orientation", "is_congr"])[col_rt].mean().unstack()
            rt = rt.reindex(columns=[False, True])
            contrasts = (rt[False] - rt[True]).unstack("_orientation")
            # Pair the orientations within participants for the mean bar.
            contrasts["overall"] = contrasts.mean(axis=1, skipna=False)
            summary = {}
            for orientation, values in contrasts.items():
                values = values.dropna()
                if not values.empty:
                    summary[orientation] = (float(values.mean()), float(values.sem()), len(values))
            by_mapping[mapping] = summary
        results[soa] = by_mapping
    return results


def error_bar_half_width(sem, count, error_bar_type):
    if count < 2:
        return 0.0
    if error_bar_type == "ci95":
        return sem * student_t.ppf(0.975, df=count - 1)
    return sem


def plot_compare(model_no_drift_folder, model_drift_folder, exp_table_path, alpha_lr=None, threshold=None, t_reach=None,
                 timesteps=(t_model_onset, t_model_partway), title_part=None, use_two_axes=True,
                 model_time_scale=None, use_e_bars=True, *, model_no_drift_files=None, model_drift_files=None,
                 model_no_drift_trajectories=None, model_drift_trajectories=None, replay_tail_steps=0,
                 error_bar_type="sem"):
    """Plot aCCE at the two probes with optional SEM or 95% confidence intervals."""
    if error_bar_type not in {"sem", "ci95"}:
        raise ValueError('error_bar_type must be "sem" or "ci95"')
    # load experimental
    exp_acce = load_experiment_acce(exp_table_path, soa_values=(soa_exp_onset, soa_exp_partway))
    if exp_acce is None:
        print("Failed to load experimental data - aborting plot")
        return

    # load models
    model_no = load_model_acce_by_timestep(
        model_no_drift_folder, model_no_drift_files, timesteps, alpha_lr, threshold, t_reach,
        replay_trajectories=model_no_drift_trajectories, replay_tail_steps=replay_tail_steps,
    )
    model_drift = load_model_acce_by_timestep(
        model_drift_folder, model_drift_files, timesteps, alpha_lr, threshold, t_reach,
        replay_trajectories=model_drift_trajectories, replay_tail_steps=replay_tail_steps,
    )

    # compute global y-limits for experiment and model so both panels use same scales
    orientations = ("upright", "upsidedown", "overall")
    clusters = ("Exp consistent", "Exp variable", "Model (no drift)", "Model (drift)")
    model_scale = float(model_time_scale) if model_time_scale is not None else 1.0

    def mapping_for_cluster(mapping_stats, names, index):
        for name in names:
            if name in mapping_stats:
                return mapping_stats[name]
        for key, stats in mapping_stats.items():
            if any(name in key for name in names):
                return stats
        return list(mapping_stats.values())[index] if len(mapping_stats) > index else {}

    panel_data = []
    missing_model_uncertainty = False
    for timestep, soa in zip(timesteps, (soa_exp_onset, soa_exp_partway)):
        mapping_stats = exp_acce.get(soa, {})
        experimental = (
            mapping_for_cluster(mapping_stats, ("consistent", "cons", "fix", "stable"), 0),
            mapping_for_cluster(mapping_stats, ("variable", "var", "rand", "instab"), 1),
        )
        values = np.full((len(clusters), len(orientations)), np.nan)
        errors = np.zeros_like(values)
        for cluster, stats in enumerate(experimental):
            for column, orientation in enumerate(orientations):
                if orientation in stats:
                    mean, sem, count = stats[orientation]
                    values[cluster, column] = mean
                    errors[cluster, column] = error_bar_half_width(sem, count, error_bar_type)

        for cluster, stats in enumerate((model_no[timestep], model_drift[timestep]), start=2):
            if stats is None:
                continue
            count = stats.get("n_replications", 0)
            missing_model_uncertainty |= count < 2
            for column, orientation in enumerate(orientations):
                values[cluster, column] = stats[orientation] * model_scale
                errors[cluster, column] = error_bar_half_width(
                    stats.get(f"se_{orientation}", 0.0), count, error_bar_type
                ) * model_scale
        panel_data.append((values, errors))
    if use_e_bars and missing_model_uncertainty:
        print("Model error bars require at least two complete replications of individual RTs.")

    exp_vals = np.concatenate([values[:2].ravel() for values, _ in panel_data])
    exp_errs = np.concatenate([errors[:2].ravel() for _, errors in panel_data])
    model_vals = np.concatenate([values[2:].ravel() for values, _ in panel_data])
    model_errs = np.concatenate([errors[2:].ravel() for _, errors in panel_data])

    def compute_limits(vals_list, errs_list=None, pad_fraction=0.1):
        # vals_list: list of floats; errs_list: optional list of sems of same length
        clean_vals = []
        clean_errs = []
        for i, v in enumerate(vals_list):
            if v is None:
                continue
            try:
                if isinstance(v, float) and math.isnan(v):
                    continue
            except Exception:
                pass
            clean_vals.append(float(v))
            if errs_list is not None and i < len(errs_list):
                try:
                    clean_errs.append(float(errs_list[i]))
                except Exception:
                    clean_errs.append(0.0)
            else:
                clean_errs.append(0.0)

        if len(clean_vals) == 0:
            return (-1.0, 1.0)

        # if errors provided and positive, expand limits to include error bars
        if errs_list is not None and any([e for e in clean_errs if (not (isinstance(e, float) and math.isnan(e))) and e != 0]):
            lowers = [v - e for v, e in zip(clean_vals, clean_errs)]
            uppers = [v + e for v, e in zip(clean_vals, clean_errs)]
            vmin = float(np.nanmin(lowers))
            vmax = float(np.nanmax(uppers))
        else:
            vmin = float(np.nanmin(clean_vals))
            vmax = float(np.nanmax(clean_vals))

        if vmin == vmax:
            v = abs(vmin) if vmin != 0 else 1.0
            return (-v, v)
        rng = vmax - vmin
        return (vmin - pad_fraction * rng, vmax + pad_fraction * rng)

    exp_ylim = compute_limits(exp_vals, exp_errs if use_e_bars else None)
    model_ylim = compute_limits(model_vals, model_errs if use_e_bars else None)

    # Ensure zero is included in both ranges (so we can align the zero point)
    def include_zero(lim):
        lo, hi = float(lim[0]), float(lim[1])
        if lo <= 0.0 <= hi:
            return (lo, hi)
        return (min(lo, 0.0), max(hi, 0.0))

    exp_ylim = include_zero(exp_ylim)
    model_ylim = include_zero(model_ylim)
    combined_errors = np.concatenate((exp_errs, model_errs)) if use_e_bars else None
    combined_ylim = include_zero(compute_limits(np.concatenate((exp_vals, model_vals)), combined_errors))

    # Align zero point: compute fraction f of zero in exp axis and expand model axis so zero has same fraction
    exp_lo, exp_hi = float(exp_ylim[0]), float(exp_ylim[1])
    model_lo, model_hi = float(model_ylim[0]), float(model_ylim[1])
    exp_span = exp_hi - exp_lo if (exp_hi - exp_lo) != 0 else 1.0
    model_span = model_hi - model_lo if (model_hi - model_lo) != 0 else 1.0

    # fraction of height where zero lies on experiment axis
    f = (0.0 - exp_lo) / exp_span
    # clamp f to avoid exact 0 or 1 which would cause division issues
    eps = 1e-6
    if f < eps:
        f = eps
    if f > 1.0 - eps:
        f = 1.0 - eps

    # Determine minimal model span needed to keep existing model_lo/model_hi while making zero at fraction f
    # Constraints: new_model_lo = -f * new_span <= model_lo  => new_span >= (-model_lo) / f
    #              new_model_hi = new_model_lo + new_span >= model_hi => new_span >= model_hi / (1-f)
    needed_span1 = (-model_lo) / f if f > 0 else float('inf')
    needed_span2 = model_hi / (1.0 - f) if (1.0 - f) > 0 else float('inf')
    needed_span = max(model_span, needed_span1, needed_span2)

    new_model_lo = -f * needed_span
    new_model_hi = new_model_lo + needed_span
    model_ylim = (new_model_lo, new_model_hi)

    if model_time_scale is not None and use_two_axes:
        exp_ylim = model_ylim = combined_ylim

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cluster_centers = np.arange(len(clusters))
    n_orient = len(orientations)
    for ax_idx, (timestep, soa) in enumerate(zip(timesteps, (soa_exp_onset, soa_exp_partway))):
        ax = axes[ax_idx]
        ax2 = ax.twinx() if use_two_axes else ax
        vals, errors = panel_data[ax_idx]

        # plotting: for each cluster, draw bars for upright, upside-down and mean
        total_width = 0.8
        bar_width = total_width / n_orient / 1.1  # spacing
        # centered offsets for n_orient bars
        orientation_offsets = np.linspace(-total_width/2 + bar_width/2, total_width/2 - bar_width/2, n_orient)
        cluster_spacing = 1.0

        # order of colors matches clusters above: last two are model no drift, model drift
        colors = ['#777777', '#bbbbbb', 'gold', 'orange']
        labels_cluster = ['Exp. (consistent)', 'Exp. (variable)', 'Model (no drift)', 'Model (drift)']

        for ci, center in enumerate(cluster_centers):
            for oi, orient in enumerate(orientations):
                x_pos = center + orientation_offsets[oi]
                v = vals[ci, oi]
                error = errors[ci, oi]
                # label the cluster only once (first orientation)
                label = labels_cluster[ci] if oi == 0 else None
                # slightly different alpha for orientation types: upright (0.95), upside-down (0.6), mean (0.85)
                alpha = 0.95 if orient == 'upright' else (0.6 if orient == 'upsidedown' else 0.85)
                # use edge for mean to make it visually distinct
                edge = 'k' if orient == 'overall' else None
                # choose axis: experiment clusters (0,1) -> left axis; model clusters (2,3) -> right axis
                target_ax = ax if ci < 2 else ax2
                # decide whether to show error bars
                yerr = [error] if use_e_bars and np.isfinite(error) and error > 0 else None
                target_ax.bar(x_pos, [v], width=bar_width, color=colors[ci], alpha=alpha,
                              yerr=yerr, capsize=4, label=label, edgecolor=edge)

        # set consistent y-limits across panels
        if use_two_axes:
            # experiment on left axis, model on right axis
            ax.set_ylim(exp_ylim)
            ax2.set_ylim(model_ylim)
            ax.set_ylabel('aCCE (experiment RTs)')
            if model_time_scale is not None:
                ax2.set_ylabel(f'aCCE (model units scaled, 1 timestep = {model_time_scale} ms)')
            else:
                ax2.set_ylabel('aCCE (model units)')
        else:
            ax.set_ylim(combined_ylim)
            ax.set_ylabel('aCCE in milliseconds (shared units)')

        ax.set_xticks(cluster_centers)
        ax.set_xticklabels(clusters)
        #ax.set_title(f'SOA / Timestep: {soa} / t={timestep}')
        ax.set_title(f'SOA: {soa} / Timestep: t={timestep}')
        # legend for clusters (conditions)
        handles_cluster = [mpatches.Patch(color=colors[i], label=labels_cluster[i]) for i in range(len(clusters))]
        leg1 = ax.legend(handles=handles_cluster, loc='upper left')
        ax.add_artist(leg1)
        # add orientation legend (alpha/hatch indicates upright vs upside-down and mean)
        patch_u = mpatches.Patch(color='gray', alpha=0.95, label='Upright')
        patch_ud = mpatches.Patch(color='gray', alpha=0.6, label='Upside-down')
        patch_mean = mpatches.Patch(color='gray', alpha=0.85, hatch='//', label='Mean (upr+ud)/2')
        ax.legend(handles=[patch_u, patch_ud, patch_mean], loc='upper right')

    notes = []
    # if use_e_bars:
    #     interval = "95% confidence intervals" if error_bar_type == "ci95" else "±1 SEM"
    #     notes.append(f"Error bars show {interval} across participants or simulation replications.")
    # if any(stats and stats.get("late_responses")
    #        for result in (model_no, model_drift) for stats in result.values()):
    #     notes.append("Replay held final focus fixed for responses after the recorded trajectory.")
    if notes:
        fig.text(0.5, 0.02, "\n".join(notes), ha="center", fontsize=9)
    plt.tight_layout(rect=(0, 0.03 * len(notes) + 0.02, 1, 1) if notes else None)
    # save plot
    savedir = "Plots/"
    os.makedirs(savedir, exist_ok=True)
    plotname = "compare_plot"
    if title_part is not None:
        plotname = plotname + "_" + title_part
    # If we already have a plot saved under this name, 'count up', with compare_plot_1.png, compare_plot_2.png etc.
    if os.path.exists(os.path.join(savedir, plotname + ".png")):
        i = 1
        while os.path.exists(os.path.join(savedir, f"{plotname}_{i}.png")):
            i += 1
        #plt.savefig(os.path.join(savedir, f"{plotname}_{i}.png"))
        plotname = f"{plotname}_{i}"
    plt.savefig(savedir + plotname + ".png", bbox_inches='tight', dpi=300)
    plt.show()


if __name__ == '__main__':

    # experimental file - try the path in this script first, otherwise ask user to place file there
    exp_file = exp_data_rts
    # Onset files also supply trajectories for the replay fallback.
    model_no = "basic_sampling_dlr0.03_prs0.01_div_0_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0"
    model_with = "basic_sampling_dlr0.03_prs0.1_div_0.1_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0"
    model_no_t50 = "basic_sampling_dlr0.03_prs0.01_div_0_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_50"
    model_with_t50 = "basic_sampling_dlr0.03_prs0.1_div_0.1_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_50"
    # At the base settings, use saved RTs at each probe. Set an entry to None for replay.
    model_no_rt_files = {
        t_model_onset: model_no,
        t_model_partway: model_no_t50,
    }
    model_drift_rt_files = {
        t_model_onset: model_with,
        t_model_partway: model_with_t50,
    }
    id_f = "base_t-100-100-100_t0_t50"
    alpha_lr = 0.05
    threshold = 0.9
    # Use the halfway file as a replay source when it contains individual trajectories.
    model_no_trajectories = model_no_rt_files[t_model_partway]
    model_drift_trajectories = model_drift_rt_files[t_model_partway]
    # Allow late responses with final focus held. Use 0 to stop at the end of the recordings.
    replay_tail_steps = 100
    t_reach = 100
    print('Using model folders:', model_no, model_with)
    print('Experimental data file:', exp_file)
    # Toggle: use two y-axes (experiment left, model right) or a single shared y-axis for both
    use_two_axes =  False #True  # set to False to plot both experiment and model on the same y-axis
    # Scale the model automatically? Set to a number (ms per model timestep) to scale model -> experiment units,
    # or None to keep model units as-is. If provided and use_two_axes=True, the model axis will use the same limits
    # as the experiment axis so bars look identical (right axis then for illustration).
    model_t_scale = 4.0
    id_f += f"_a{alpha_lr}_tr{threshold}"
    if model_t_scale is not None:
        id_f += f"_scale{model_t_scale}"
    use_e_bars = True
    error_bar_type = "sem"  # "sem" for one SEM or "ci95" for 95% confidence intervals
    if use_e_bars:
        id_f += f"_e_{error_bar_type}"
    plot_compare(model_no, model_with, exp_file, timesteps=(t_model_onset, t_model_partway), title_part=id_f,
                 threshold=threshold, alpha_lr=alpha_lr, t_reach=t_reach, use_two_axes=use_two_axes,
                 model_time_scale=model_t_scale, use_e_bars=use_e_bars, error_bar_type=error_bar_type,
                 model_no_drift_files=model_no_rt_files, model_drift_files=model_drift_rt_files,
                 model_no_drift_trajectories=model_no_trajectories, model_drift_trajectories=model_drift_trajectories,
                 replay_tail_steps=replay_tail_steps)
