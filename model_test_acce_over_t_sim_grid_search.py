# A grid search to determine the acce strength of the model with the given parameters,
# loading existing data

import os
import re
from copy import copy
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import model_core
import utilities
from further_plots import get_filenames


folder = "Exp-Data/"
img_folder = "Exp-Results-search/"


# Parameters used to construct dataset names when filenames is None.
test = "basic_"
mod = "sampling"

bins = 100
l_r = 0.01#[0.001,0.005,0.01,0.05,0.2] # 0.01
noise_base = 0.005

b = 3#[0.5,1,3,5] # 3
decay_par = 0.1
len_reps = 100
res = 1

sfn = 0.01
dlr = 0.03
prs = 0.01#[0.01, 0.1]
div = 0#[0, 0.1]

plot_sensitivity_grid = False # False runs the sequence, overlay and difference plots.
sensitivity_axes = ("b", "lr")  # Set the corresponding variables to the values to plot.
show_sensitivity_plots = True # False
pair_prs_and_div = True  # False crosses both lists in sequence mode.

timesteps_transport = 100
timesteps_reach_shorter = 100
timesteps_reach_longer = 100
timestep_bottle_appearance = 0
timesteps_stim_in_file = 0

# Manual filename presets can be used for targeted comparisons. Leave as None
# to build filenames from the parameter grid above.
filenames = None
manual_which_params = None
manual_which_params_values = None

# Optional labels and line styles for overlay plots.
plot_sequence = True # False
plot_rt_sequence = False  # Congruent/incongruent response times over stimulation time (as in Fig. A6B).
rt_sequence_as_latency = False  # Subtract stimulation time to plot response latency.
plot_several_acce_base = None
line_specs = None
# Difference plots compare adjacent groups of files when enabled.
diff_specs = None
diff_line_specs = None

# Ablation comparison (Fig. 9)
# filenames = [
#     "basic_sampling_dlr0.03_prs0.01_div_0_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
#     "basic_sampling_dlr0.03_prs0.1_div_0.1_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
#     "basic_no_fwd_sampling_dlr0.03_prs0.01_div_0_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
#     "basic_no_fwd_sampling_dlr0.03_prs0.1_div_0.1_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
#     "basic_thr_Inf_sampling_dlr0.03_prs0.01_div_0_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
#     "basic_thr_Inf_sampling_dlr0.03_prs0.1_div_0.1_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
#     "basic_no_fwd_thr_Inf_sampling_dlr0.03_prs0.01_div_0_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
#     "basic_no_fwd_thr_Inf_sampling_dlr0.03_prs0.1_div_0.1_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
# ]
# plot_several_acce_base = [
#     "no drift", "drift", "no fwd-model, no drift", "no fwd-model, drift",
#     "no motor uncertainty, no drift", "no motor uncertainty, drift",
#     "neither, no drift", "neither, drift",
# ]
# line_specs = ["k-", "k--", "m-", "m--", "g-", "g--", "c-", "c--"]
# diff_specs = (2, ["base model", "no fwd-model", "no motor uncertainty", "neither"])
# diff_line_specs = ["k-", "m-", "g-", "c-"]

# drift and drift prior comparison (Fig. 8B)
# filenames = [
#     "basic_sampling_dlr0.03_prs0.01_div_0_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
#     "basic_sampling_dlr0.03_prs0.05_div_0_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
#     "basic_sampling_dlr0.03_prs0.1_div_0_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
#     "basic_sampling_dlr0.03_prs0.01_div_0.1_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
#     "basic_sampling_dlr0.03_prs0.05_div_0.1_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
#     "basic_sampling_dlr0.03_prs0.1_div_0.1_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
#     "basic_sampling_dlr0.03_prs0.01_div_v0.1_2_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
#     "basic_sampling_dlr0.03_prs0.05_div_v0.1_2_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
#     "basic_sampling_dlr0.03_prs0.1_div_v0.1_2_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
# ]
# plot_several_acce_base = [
#     "no drift (prior sd 0.01)",  "no drift (prior sd 0.05)", "no drift (prior sd 0.1)",
#     "constant drift (prior sd 0.01)", "constant drift (prior sd 0.05)", "constant drift (prior sd 0.1)",
#     "random drift (prior sd 0.01)", "random drift (prior sd 0.05)", "random drift (prior sd 0.1)"
# ]
# line_specs = ["b-", "b--", "b:", "r-", "r--", "r:", "k-", "k--", "k:"]

# Comparison for baseline, constant drift and random drift conditions (here for Ablation A7B+C)
filenames = [
    "basic_sampling_ant_half_dlr0.03_prs0.01_div_0_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
    "basic_sampling_ant_half_dlr0.03_prs0.1_div_0.1_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0",
    "basic_sampling_ant_half_dlr0.03_prs0.1_div_v0.1_2_r_1_decay0.1_b3_100bins_t_lr_0.01_sfn_0.01_nb_0.005_t_reach_100_100_t_bottle_0_stim_0"
]
plot_several_acce_base = ["no drift", "constant drift", "random drift"]
line_specs = ["b-", "r-", "k-"]

font_size = 12
to_save_for_each = ["mean", "max", "min", 10, 20, 30, 50, 70]


def parse_alpha_lr(*sources):
    """Return an alpha learning rate encoded as _lra_<value>, if present."""
    for source in sources:
        if not source:
            continue
        match = re.search(r"(?:^|_)lra_([^_]+)", str(source))
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                pass
    return model_core.alpha_lr


def ensure_plot_dirs(testfolders):
    """Create output directories used by the summary and comparison plots."""
    os.makedirs(os.path.join(img_folder, "Plots"), exist_ok=True)
    for testfolder in testfolders:
        os.makedirs(os.path.join(img_folder, testfolder), exist_ok=True)


def configured_filename_options():
    return dict(
        test_base=test,
        res=res,
        decay_par=decay_par,
        b=b,
        bins=bins,
        l_r=l_r,
        noise=noise_base,
        timestep_bottle_appearance=timestep_bottle_appearance,
        reps=len_reps,
        timesteps_reach_shorter=timesteps_reach_shorter,
        timesteps_reach_longer=timesteps_reach_longer,
        timesteps_transport=timesteps_transport,
        mod=mod,
        div=div,
        sfn=sfn,
        dlr=dlr,
        prs=prs,
        timestep_stim=timesteps_stim_in_file,
    )


def paired_prior_and_drift(priors, drifts):
    """Pair list entries in order, or reuse a scalar for each entry of the other list."""
    priors = priors if isinstance(priors, list) else [priors]
    drifts = drifts if isinstance(drifts, list) else [drifts]
    count = max(len(priors), len(drifts))
    if len(priors) == 1:
        priors = priors * count
    if len(drifts) == 1:
        drifts = drifts * count
    if not priors or len(priors) != len(drifts):
        raise ValueError("prs and div must have the same number of entries when paired")
    return list(zip(priors, drifts))


def named_runs(options):
    generated, which_params, which_params_values = get_filenames(**options)
    which_params = which_params or []
    which_params_values = which_params_values or []
    param_combinations = product(*which_params_values)
    param_dicts = [dict(zip(which_params, combo)) for combo in param_combinations]
    return generated, which_params, which_params_values, param_dicts


def build_filenames():
    """Build filenames from the configured grid unless manual filenames are set."""
    if filenames:
        which_params = manual_which_params or []
        which_params_values = manual_which_params_values or []
        if which_params and which_params_values:
            param_dicts = [dict(zip(which_params, combo)) for combo in product(*which_params_values)]
        else:
            param_dicts = [{} for _ in filenames]
        return filenames, which_params, which_params_values, param_dicts

    options = configured_filename_options()
    if not pair_prs_and_div or not (isinstance(prs, list) and isinstance(div, list)):
        return named_runs(options)

    generated, param_dicts = [], []
    pairs = paired_prior_and_drift(prs, div)
    for prior, drift in pairs:
        runs, names, values, params = named_runs(dict(options, prs=prior, div=drift))
        generated.extend(runs)
        param_dicts.extend(dict(p, prs=prior, div=drift) for p in params)
    if len(set(d for _, d in pairs)) > 1:
        names.append("div")
        values.append(list(dict.fromkeys(d for _, d in pairs)))
    # A prior that varies only with drift belongs to the same comparison condition.
    # Keep it as a separate grouping factor if a drift value repeats at different priors.
    if len({p for p, _ in pairs}) > 1 and len({d for _, d in pairs}) < len(pairs):
        names.append("prs")
        values.append(list(dict.fromkeys(p for p, _ in pairs)))
    return generated, names, values, param_dicts


def compute_or_load_rt_sequence(testfolder):
    """Compute or load the RT sequence using the shared utility implementation."""
    alpha_lr = parse_alpha_lr(mod, testfolder)
    return utilities.run_rts_over_time(
        testfolder,
        folder=folder,
        alpha_lr=alpha_lr,
        threshold=model_core.threshold,
        return_info=True,
    )


def save_sequence_plot(testfolder, RTs_seq, t_stim_to_run, idx, compressed):
    """Save the per-dataset aCCE-over-time plot when plot_sequence is enabled."""
    plt.figure(figsize=(10, 6))
    if line_specs and idx < len(line_specs):
        plt.plot(t_stim_to_run, RTs_seq[:, 0], line_specs[idx], marker=".", label="Overall aCCE")
    else:
        plt.plot(t_stim_to_run, RTs_seq[:, 0], marker=".", label="Overall aCCE")
    plt.plot(t_stim_to_run, RTs_seq[:, 7] - RTs_seq[:, 5], color="yellow", label="aCCE Upright")
    plt.plot(t_stim_to_run, RTs_seq[:, 8] - RTs_seq[:, 6], color="orange", label="aCCE Upside-Down")
    plt.xlabel("Timestep of Stimulation")
    plt.ylabel("Simulated aCCE (Response Time difference)")
    #plt.ylim(0, 21)
    plt.legend()
    plt.tight_layout()
    suffix = "_compressed" if compressed else ""
    plt.savefig(os.path.join(img_folder, testfolder, f"plot_RTs_sequence_3_n{suffix}.png"), dpi=300)
    plt.close("all")


def save_rt_sequence_plot(testfolder, RTs_seq, t_stim_to_run, compressed, *, as_latency=False):
    """Plot the congruent and incongruent mean response times and their SDs."""
    stimulation_steps = np.asarray(t_stim_to_run)
    offset = stimulation_steps if as_latency else 0
    congruent = RTs_seq[:, 1] - offset
    incongruent = RTs_seq[:, 2] - offset
    std_congruent = RTs_seq[:, 9]
    std_incongruent = RTs_seq[:, 10]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(stimulation_steps, congruent, marker=".", color="green", label="Mean RT Congruent")
    ax.plot(stimulation_steps, incongruent, marker=".", color="red", label="Mean RT Incongruent")
    ax.fill_between(stimulation_steps, congruent - std_congruent, congruent + std_congruent,
                    color="green", alpha=0.3, label="Std Dev Congruent")
    ax.fill_between(stimulation_steps, incongruent - std_incongruent, incongruent + std_incongruent,
                    color="red", alpha=0.3, label="Std Dev Incongruent")
    ax.fill_between(stimulation_steps, congruent, incongruent, color="gray", alpha=0.5, label="aCCE (area)")
    ax.set_xlabel("Timestep of Stimulation")
    ax.set_ylabel("Response latency (timesteps)" if as_latency else "Response timestep")
    ax.legend()
    fig.tight_layout()

    name = "plot_RTs_over_t_latency" if as_latency else "plot_RTs_over_t"
    suffix = "_compressed" if compressed else ""
    path = os.path.join(img_folder, testfolder, f"{name}{suffix}.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def summarize_sequence(testfolder, RTs_seq, current_params, which_params):
    """Collect scalar summaries and selected timesteps from an RT sequence."""
    overall = RTs_seq[:, 0]
    entry = {"testfolder": testfolder}
    for key in to_save_for_each:
        if key == "mean":
            entry["mean"] = float(np.nanmean(overall))
        elif key == "max":
            entry["max"] = float(np.nanmax(overall))
        elif key == "min":
            entry["min"] = float(np.nanmin(overall))
        else:
            entry[str(key)] = float(overall[int(key)]) if int(key) < overall.shape[0] else np.nan

    for pname in which_params:
        entry[pname] = current_params.get(pname, np.nan)
    return entry


def unique_path(path):
    """Append a numeric suffix if a file already exists."""
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    suffix = 1
    candidate = f"{stem}_{suffix}{ext}"
    while os.path.exists(candidate):
        suffix += 1
        candidate = f"{stem}_{suffix}{ext}"
    return candidate


def save_summary(summary_rows, testfolders, which_params):
    """Save the summary table in the first and last dataset result folders."""
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df)
    if not testfolders:
        return

    ps_name = "".join(f"_{par_name}" for par_name in which_params)
    filename = unique_path(os.path.join(img_folder, testfolders[0], f"acce_summary_{ps_name}.csv"))
    summary_df.to_csv(filename, index=False)

    last_path = os.path.join(img_folder, testfolders[-1], os.path.basename(filename))
    if last_path != filename:
        try:
            summary_df.to_csv(last_path, index=False)
        except OSError:
            pass


def plot_overlay(testfolders, res_files_used, t_stim_to_run, current_params, which_params):
    """Plot multiple aCCE curves together when labels are configured."""
    if len(testfolders) <= 1 or plot_several_acce_base is None:
        return

    plt.subplots(figsize=(10, 6))
    for idx, filename in enumerate(res_files_used):
        RTs_seq = np.loadtxt(filename, delimiter="\t", ndmin=2)
        label = plot_several_acce_base[idx]
        if line_specs is not None and idx < len(line_specs):
            plt.plot(t_stim_to_run, RTs_seq[:, 0], line_specs[idx], label=label)
        else:
            plt.plot(t_stim_to_run, RTs_seq[:, 0], marker=".", label=label)

    plt.xlabel("Timestep of Stimulation")
    plt.ylabel("Simulated aCCE (Response Time difference)")
    plt.legend(title=None if line_specs else "Drift")
    plt.tight_layout()
    plt.savefig(os.path.join(img_folder, testfolders[0], f"acce_several_{len(plot_several_acce_base)}.png"), dpi=300)
    plt.savefig(os.path.join(img_folder, testfolders[-1], f"acce_several_{len(plot_several_acce_base)}.png"), dpi=300)

    param_part = "_".join(f"{p}_{current_params.get(p, 'nan')}" for p in which_params)
    plot_name = f"acce_{len(plot_several_acce_base)}_{mod}_{param_part}.png"
    plt.savefig(os.path.join(img_folder, "Plots", plot_name), dpi=300)
    plt.show()
    plt.close("all")


def plot_pairwise_differences(testfolders, res_files_used, t_stim_to_run):
    """Plot configured differences between adjacent groups of RT-sequence files."""
    if len(testfolders) <= 1 or diff_specs is None or len(diff_specs) < 2:
        return

    diff_val, labels_diff = diff_specs
    plt.figure(figsize=(10, 6))
    for i, label in enumerate(labels_diff):
        files = [res_files_used[i * diff_val], res_files_used[i * diff_val + 1]]
        RTs_seq_0 = np.loadtxt(files[0], delimiter="\t", ndmin=2)
        RTs_seq_1 = np.loadtxt(files[1], delimiter="\t", ndmin=2)
        diff_acce = RTs_seq_0[:, 0] - RTs_seq_1[:, 0]
        if diff_line_specs and i < len(diff_line_specs):
            plt.plot(t_stim_to_run, diff_acce, diff_line_specs[i], label=label)
        else:
            plt.plot(t_stim_to_run, diff_acce, label=label)

    plt.xlabel("Timestep of Stimulation")
    plt.ylabel("Difference in Simulated aCCE (Response Time difference)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(img_folder, testfolders[0], f"acce_diff_{len(diff_specs[1])}.png"), dpi=300)
    plt.savefig(os.path.join(img_folder, testfolders[-1], f"acce_diff_{len(diff_specs[1])}.png"), dpi=300)
    plt.savefig(os.path.join(img_folder, "Plots", f"acce_diff_{len(diff_specs[1])}.png"), dpi=300)
    plt.show()
    plt.close("all")


def sort_div_values(values):
    """Order numeric drift values before dynamic string-coded drift values."""
    if not any(isinstance(value, str) for value in values):
        return sorted(values, key=lambda value: abs(value))

    static_divs = sorted([value for value in values if not isinstance(value, str)], key=lambda value: abs(value))
    dynamic_divs = [value for value in values if isinstance(value, str) and "_" not in value]
    dynamic_divs = sorted(dynamic_divs, key=lambda value: abs(float(value.replace("v", ""))))
    dynamic_variable_divs = [value for value in values if isinstance(value, str) and "_" in value]
    dynamic_variable_divs = sorted(
        dynamic_variable_divs,
        key=lambda value: abs(float(value.replace("v", "").split("_")[0])),
    )
    return static_divs + dynamic_divs + dynamic_variable_divs


def plot_div_curves(present_divs, mapping, overall_rts, t_stim_to_run, ps_name):
    """Plot all aCCE curves when div is the only varying parameter."""
    plt.figure(figsize=(10, 6))
    for div_value in present_divs:
        file_idx = mapping[("all",)][div_value]
        plt.plot(t_stim_to_run, overall_rts[file_idx, :], marker=".", label=f"div={div_value}")
    plt.xlabel("Timestep of Stimulation")
    plt.ylabel("Simulated aCCE (Response Time difference)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(img_folder, "Plots", f"acce_by_div_{ps_name}.png"), dpi=300)
    plt.close("all")


def collect_div_differences(mapping, div_min_by_zero, div_max, overall_rts):
    """Collect max-minus-min-div aCCE curves for each non-div parameter combination."""
    diffs = {}
    diffs_min = {}
    for other_key, div_dict in mapping.items():
        if div_min_by_zero in div_dict and div_max in div_dict:
            idx_min = div_dict[div_min_by_zero]
            idx_max = div_dict[div_max]
            curve_min = overall_rts[idx_min, :]
            curve_max = overall_rts[idx_max, :]
            length = min(curve_min.shape[0], curve_max.shape[0])
            diffs[other_key] = curve_max[:length] - curve_min[:length]
            diffs_min[other_key] = curve_min[:length]
    return diffs, diffs_min


def sort_mixed(values):
    """Sort numeric values numerically and fall back to string sorting."""
    def keyfn(value):
        try:
            return 0, float(value)
        except (TypeError, ValueError):
            return 1, str(value)

    return sorted(values, key=keyfn)


def plot_div_difference_matrix(diffs, other_varying_params, ps_name, div_min_by_zero, div_max):
    """Plot mean drift-difference effects as a heatmap for two other parameters."""
    p1_vals = sort_mixed({key[0] for key in diffs.keys()})
    p2_vals = sort_mixed({key[1] for key in diffs.keys()})
    grid = np.full((len(p1_vals), len(p2_vals)), np.nan)

    for other_key, curve in diffs.items():
        grid[p1_vals.index(other_key[0]), p2_vals.index(other_key[1])] = np.nanmean(curve)

    fig, ax = plt.subplots(figsize=(1.5 * len(p2_vals) + 2, 1.5 * len(p1_vals) + 2))
    im = ax.imshow(grid, aspect="auto", origin="lower", cmap="RdBu", interpolation="nearest")
    ax.set_xticks(np.arange(len(p2_vals)))
    ax.set_yticks(np.arange(len(p1_vals)))
    ax.set_xticklabels([str(value) for value in p2_vals])
    ax.set_yticklabels([str(value) for value in p1_vals])
    ax.set_xlabel(other_varying_params[1])
    ax.set_ylabel(other_varying_params[0])
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean aCCE difference (max - min div)")

    for i in range(len(p1_vals)):
        for j in range(len(p2_vals)):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", color="black", fontsize=8)

    plt.title(f"Mean difference over t (div {div_min_by_zero} -> {div_max})")
    plt.tight_layout()
    filename = f"diff_div_matrix_{ps_name}_{div_min_by_zero}_to_{div_max}.png"
    plt.savefig(os.path.join(img_folder, "Plots", filename), dpi=300)
    plt.show()
    plt.close(fig)


def ordered_present_values(diffs, which_params, which_params_values, other_varying_params):
    """Keep subplot rows and columns in the configured parameter-grid order."""
    try:
        idx1 = which_params.index(other_varying_params[0])
        idx2 = which_params.index(other_varying_params[1])
        all_vals1 = list(which_params_values[idx1])
        all_vals2 = list(which_params_values[idx2])
    except (ValueError, IndexError):
        all_vals1 = [key[0] for key in diffs.keys()]
        all_vals2 = [key[1] for key in diffs.keys()]

    present1 = [value for value in all_vals1 if any(key[0] == value for key in diffs.keys())]
    present2 = [value for value in all_vals2 if any(key[1] == value for key in diffs.keys())]
    if not present1:
        present1 = sorted({key[0] for key in diffs.keys()}, key=str)
    if not present2:
        present2 = sorted({key[1] for key in diffs.keys()}, key=str)
    return present1, present2


def add_difference_curve(ax, x, curve, min_curve):
    """Plot an aCCE difference curve with the proportional change on a second axis."""
    ax.plot(x, curve, marker=".", linewidth=1)
    t50 = 50
    if t50 < curve.shape[0]:
        val50 = curve[t50]
        ax.axvline(t50, color="gray", linestyle="--", linewidth=0.8)
        ax.scatter(t50, val50, color="black", s=20)
        ax.text(t50 + 1, val50, f"{val50:.2f}", fontsize=8, va="center")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("aCCE diff")

    ax2 = ax.twinx()
    if min_curve is not None:
        denom = np.where(np.abs(min_curve) > 1e-8, min_curve, np.nan)
        prop_curve = curve / denom
    else:
        prop_curve = np.full_like(curve, np.nan, dtype=float)
    ax2.plot(x, prop_curve, color="tab:orange", linestyle="--", linewidth=1)
    ax2.set_ylabel("Proportion (diff / aCCE at min div)", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")


def plot_div_difference_subplots(diffs, diffs_min, other_varying_params, which_params,
                                 which_params_values, ps_name, div_min_by_zero, div_max):
    """Plot drift-difference curves in subplots for each non-div parameter combination."""
    if len(other_varying_params) == 2:
        p1_vals, p2_vals = ordered_present_values(diffs, which_params, which_params_values, other_varying_params)
        fig, axes = plt.subplots(
            len(p1_vals),
            len(p2_vals),
            figsize=(max(8.0, 2.0 * len(p2_vals) + 2.0), max(6.0, 1.5 * len(p1_vals) + 2.0)),
            sharey=True,
        )
        axes = np.atleast_2d(axes)
        for i_row, p1_value in enumerate(p1_vals):
            for j_col, p2_value in enumerate(p2_vals):
                ax = axes[i_row, j_col]
                key = (p1_value, p2_value)
                if key not in diffs:
                    ax.set_visible(False)
                    continue
                curve = diffs[key]
                add_difference_curve(ax, np.arange(curve.shape[0]), curve, diffs_min.get(key))
                ax.set_title(f"{other_varying_params[0]}={p1_value}, {other_varying_params[1]}={p2_value}", fontsize=10)

        filename = f"diff_div_subplots_2_{ps_name}_{div_min_by_zero}_to_{div_max}.png"
    else:
        n_plots = len(diffs)
        ncols = min(4, n_plots)
        nrows = int(np.ceil(n_plots / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(max(20, 6 * ncols), max(16, 5 * nrows)), sharey="all")
        axes_flat = axes.flatten() if hasattr(axes, "flatten") else np.array([axes])
        for ax in axes_flat[n_plots:]:
            ax.set_visible(False)

        for i, (other_key, curve) in enumerate(sorted(diffs.items(), key=lambda item: tuple(str(e) for e in item[0]))):
            ax = axes_flat[i]
            add_difference_curve(ax, np.arange(curve.shape[0]), curve, diffs_min.get(other_key))
            if other_key == ("all",):
                label = "all"
            else:
                label = ", ".join(f"{name}={value}" for name, value in zip(other_varying_params, other_key))
            ax.set_title(label, fontsize=8)

        filename = f"diff_div_subplots_2_{ps_name}_div_{div_min_by_zero}_to_{div_max}.png"

    plt.tight_layout()
    plt.savefig(os.path.join(img_folder, "Plots", filename), dpi=300)
    plt.show()
    plt.close(fig)


def plot_div_t50_bars(diffs, other_varying_params, ps_name, div_min_by_zero, div_max):
    """Plot the t=50 drift-difference value for each non-div parameter combination."""
    labels = []
    vals_t50 = []
    for other_key, curve in sorted(diffs.items(), key=lambda item: tuple(str(e) for e in item[0])):
        if other_key == ("all",):
            label = "all"
        else:
            label = ", ".join(f"{name}={value}" for name, value in zip(other_varying_params, other_key))
        labels.append(label)
        vals_t50.append(float(curve[50]) if 50 < curve.shape[0] else np.nan)

    fig, ax = plt.subplots(figsize=(float(max(6, 0.5 * len(labels))), 4.0))
    ax.bar(range(len(vals_t50)), vals_t50, color="tab:blue")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("aCCE difference at t=50")
    ax.set_title(f"Difference (div {div_min_by_zero} -> {div_max}) at t=50")
    plt.tight_layout()
    filename = f"diff_div_t50_{ps_name}_div_{div_min_by_zero}_to_{div_max}.png"
    plt.savefig(os.path.join(img_folder, "Plots", filename), dpi=300)
    plt.show()
    plt.close(fig)


def plot_div_differences(which_params, which_params_values, param_combinations, overall_rts, t_stim_to_run):
    """Create additional comparisons between the smallest and largest div settings."""
    other_varying_params = [param for param in which_params if param != "div"]
    if "div" not in which_params or len(other_varying_params) > 2:
        return

    idx_div = which_params.index("div")
    mapping = {}
    for file_idx, combo in enumerate(param_combinations):
        other_key = tuple(combo[i] for i in range(len(combo)) if i != idx_div) if len(combo) > 1 else ("all",)
        mapping.setdefault(other_key, {})[combo[idx_div]] = file_idx

    present_divs = sort_div_values({combo[idx_div] for combo in param_combinations})
    ps_name = mod if mod is not None and "mod" not in which_params else ""
    ps_name += "".join(f"_{param}" for param in which_params if param != "div")

    if len(other_varying_params) == 0:
        plot_div_curves(present_divs, mapping, overall_rts, t_stim_to_run, ps_name)

    if len(present_divs) < 2:
        print("Not enough different `div` values present to compute min/max differences.")
        return

    div_min_by_zero = present_divs[0]
    div_max = present_divs[-1]
    diffs, diffs_min = collect_div_differences(mapping, div_min_by_zero, div_max, overall_rts)
    if not diffs:
        print("No matching pairs of min/max div found for the existing parameter combinations.")
        return

    if len(other_varying_params) == 2:
        plot_div_difference_matrix(diffs, other_varying_params, ps_name, div_min_by_zero, div_max)
    elif len(other_varying_params) == 1:
        fig, ax = plt.subplots(figsize=(8, 5))
        for other_key, curve in sorted(diffs.items(), key=lambda item: tuple(str(e) for e in item[0])):
            label = str(other_key[0]) if other_key != ("all",) else "all"
            ax.plot(np.arange(curve.shape[0]), curve, label=label)
        ax.set_xlabel("Timestep of Stimulation")
        ax.set_ylabel(f"aCCE difference (div {div_min_by_zero} -> {div_max})")
        ax.legend(title=other_varying_params[0])
        plt.tight_layout()
        filename = unique_path(os.path.join(img_folder, "Plots", f"diff_div_lines_{ps_name}_{div_min_by_zero}_to_{div_max}.png"))
        plt.savefig(filename, dpi=300)
        plt.show()
        plt.close(fig)

    plot_div_difference_subplots(
        diffs,
        diffs_min,
        other_varying_params,
        which_params,
        which_params_values,
        ps_name,
        div_min_by_zero,
        div_max,
    )
    plot_div_t50_bars(diffs, other_varying_params, ps_name, div_min_by_zero, div_max)
    print("Saved diff plots to", os.path.join(img_folder, "Plots"))


HEATMAP_AXIS_PARAMETERS = (
    "b", "l_r", "dlr", "res", "decay_par", "bins", "sfn", "noise",
    "reps",
)
HEATMAP_PARAMETER_ALIASES = {"lr": "l_r", "noise_base": "noise", "len_reps": "reps"}


def heatmap_param_label(name):
    return "lr" if name == "l_r" else name


def heatmap_axis_label(name):
    return r"$\lambda$" if name == "l_r" else heatmap_param_label(name)


def plot_timecourse_grid(curves, rows, columns, color_label, colors):
    """Draw one time strip per parameter pair on a common color scale."""
    row_param, row_values = rows
    col_param, col_values = columns
    fig, axes = plt.subplots(
        len(row_values), len(col_values), figsize=(max(8, 3.6 * len(col_values)),
                                                  max(4, 1.3 * len(row_values) + 0.8)),
        sharex=True, squeeze=False, constrained_layout=True,
    )
    last_step = curves.shape[-1] - 1
    for (i, j), ax in np.ndenumerate(axes):
        curve = curves[i, j]
        im = ax.imshow(curve[np.newaxis, :], aspect="auto", interpolation="nearest", **colors)
        ax.set_yticks([])
        ax.tick_params(axis="x", length=3, labelsize=9)
        if i == 0:
            ax.set_title(f"{heatmap_axis_label(col_param)} = {col_values[j]:g}")
        if j == 0:
            ax.set_ylabel(f"{heatmap_axis_label(row_param)} = {row_values[i]:g}",
                          rotation=0, labelpad=24, va="center")
        if not np.isfinite(curve).any():
            ax.text(0.5, 0.5, "n/a", transform=ax.transAxes, ha="center", va="center")

    axes[-1, 0].set_xticks([*range(0, last_step, 25), last_step])
    fig.supxlabel("Stimulation step")
    fig.colorbar(im, ax=axes.ravel(), label=color_label)
    return fig


def plot_sensitivity_heatmaps(data_dir, output_dir, *, rows=None, columns=None,
                              fixed=None, study=None, show=False):
    """Compare baseline and constant drift over two configurable parameter axes."""
    settings = configured_filename_options()
    fixed = fixed or {}
    settings.update(fixed)
    if study is not None:
        settings["mod"] = study
    axis_names = tuple(HEATMAP_PARAMETER_ALIASES.get(name, name) for name in sensitivity_axes)

    def configured_axis(name):
        if name not in HEATMAP_AXIS_PARAMETERS:
            raise ValueError(f"{name!r} cannot be used as a sensitivity axis")
        values = settings[name]
        return name, tuple(values) if isinstance(values, list) else (values,)

    rows = rows if rows is not None else configured_axis(axis_names[0])
    columns = columns if columns is not None else configured_axis(axis_names[1])
    row_param, row_values = rows
    col_param, col_values = columns
    if row_param == col_param or {row_param, col_param} & fixed.keys():
        raise ValueError("Sensitivity axes must be different and cannot also be fixed")
    pairs = paired_prior_and_drift(settings.pop("prs"), settings.pop("div"))
    if len(pairs) != 2 or pairs[0] == pairs[1]:
        raise ValueError("Set prs and div to describe two distinct conditions in sensitivity mode")
    for name in settings.keys() - {row_param, col_param}:
        if isinstance(settings[name], list):
            if len(settings[name]) != 1:
                raise ValueError(f"Set {name} to one value or use it as a sensitivity axis")
            settings[name] = settings[name][0]

    row_label, col_label = map(heatmap_param_label, (row_param, col_param))
    row_axis_label, col_axis_label = map(heatmap_axis_label, (row_param, col_param))
    reach_steps = min(settings["timesteps_reach_shorter"], settings["timesteps_reach_longer"])
    study = settings["mod"]
    rates = [p for p in ("l_r", "dlr") if p not in (row_param, col_param)]
    row_tag = "-".join(map(str, row_values))
    col_tag = "-".join(map(str, col_values))
    fixed_tag = "".join(f"_{heatmap_param_label(p)}_{settings[p]}" for p in sorted(set(rates) | fixed.keys()))
    stem = f"acce_sensitivity_{study}_{row_label}_{row_tag}_by_{col_label}_{col_tag}{fixed_tag}"
    data_dir = Path(data_dir)
    data_folder = f"{data_dir.as_posix()}/"
    cache_dir = data_dir / "RTs_sequence"
    output_dir = Path(output_dir)
    grid_shape = (len(row_values), len(col_values))
    is_constant_drift = isinstance(pairs[1][1], (int, float)) and pairs[1][1] != 0
    comparison_label = "Constant drift" if is_constant_drift else "Comparison"
    conditions = [(label, prior, drift)
                  for label, (prior, drift) in zip(("Baseline", comparison_label), pairs)]
    curves = np.full((len(conditions), *grid_shape, reach_steps), np.nan)

    for condition_idx, (label, prior, drift) in enumerate(conditions):
        for i, j in np.ndindex(grid_shape):
            params = {**settings, row_param: row_values[i], col_param: col_values[j]}
            (run,), _, _ = get_filenames(prs=prior, div=drift, **params)
            data_path = data_dir / run
            if not any(path.is_file() for path in (
                Path(f"{data_path}.npz"),
                Path(f"{data_path}_all.npz"),
                cache_dir / f"{run}_RTs_seq_all.csv",
                cache_dir / f"{run}_RTs_seq_c.csv",
            )):
                print(f"Missing {label}: {row_label}={row_values[i]}, {col_label}={col_values[j]} ({run})")
                continue
            sequence = utilities.run_rts_over_time(
                run, folder=data_folder, alpha_lr=parse_alpha_lr(run),
                threshold=model_core.threshold, t_to_run=reach_steps,
            )
            if sequence.shape[0] < reach_steps:
                raise ValueError(f"{run}: expected {reach_steps} stimulation steps")
            curves[condition_idx, i, j] = sequence[:reach_steps, 0]

    if not np.isfinite(curves).any():
        raise FileNotFoundError(f"No matching {study} aCCE runs in {data_dir}")

    baseline, constant_drift = curves
    difference = baseline - constant_drift
    panels = [baseline, constant_drift, difference]
    titles = [f"{label} (prior SD {prior}, drift {drift})" for label, prior, drift in conditions]
    titles.append(f"Baseline minus {comparison_label.lower()}")
    aCCE_min, aCCE_max = np.nanmin(curves), np.nanmax(curves)
    aCCE_cmap = "viridis"
    aCCE_limits = (0, max(aCCE_max, 1e-9))
    if aCCE_min < 0:
        aCCE_cmap = "RdBu_r"
        bounds = max(abs(aCCE_min), abs(aCCE_max))
        aCCE_limits = (-bounds, bounds)
    diff_bound = max(np.max(np.abs(difference[np.isfinite(difference)]), initial=0), 1e-9)
    palettes = [copy(plt.get_cmap(name)) for name in (aCCE_cmap, "RdBu_r")]
    palettes[0].set_bad("#e2e2e2")
    palettes[1].set_bad("#e2e2e2")
    limits = [aCCE_limits, (-diff_bound, diff_bound)]

    summary, summary_axes = plt.subplots(3, 3, figsize=(13, 10), constrained_layout=True)
    timeline, time_axes = plt.subplots(1, 3, figsize=(14, 6.5), sharey=True, constrained_layout=True)
    time_labels = [f"{r:g} / {c:g}" for r, c in product(row_values, col_values)]
    summary_images = []
    time_images = []
    figures = [(summary, "summary"), (timeline, "over_time")]
    grid_names = ["baseline", "constant_drift" if is_constant_drift else "comparison", "difference"]
    for row, (panel, title) in enumerate(zip(panels, titles)):
        scale = int(row == 2)
        colors = dict(cmap=palettes[scale], vmin=limits[scale][0], vmax=limits[scale][1])
        color_label = "aCCE difference (steps)" if row == 2 else "aCCE (steps)"
        time_grid = plot_timecourse_grid(panel, rows, columns, color_label, colors)
        figures.append((time_grid, f"over_time_grid_{grid_names[row]}"))
        step_50 = panel[:, :, 50] if reach_steps > 50 else np.full(grid_shape, np.nan)
        metrics = [(panel.mean(axis=-1), f"Reach mean (steps 0–{reach_steps - 1})"),
                   (panel[:, :, 0], "Stimulation at step 0"),
                   (step_50, "Stimulation at step 50")]
        for ax, (values, metric) in zip(summary_axes[row], metrics):
            im = ax.imshow(values, origin="lower", aspect="auto", interpolation="nearest", **colors)
            ax.set_title(f"{title}\n{metric}", fontsize=10)
            ax.set_xticks(range(len(col_values)), labels=[f"{v:g}" for v in col_values])
            ax.set_yticks(range(len(row_values)), labels=[f"{v:g}" for v in row_values])
            ax.set(xlabel=col_axis_label, ylabel=row_axis_label)
            for (i, j), value in np.ndenumerate(values):
                color = "black"
                label = "n/a"
                if np.isfinite(value):
                    rgb = im.cmap(im.norm(value))[:3]
                    color = "black" if np.dot(rgb, (0.2126, 0.7152, 0.0722)) > 0.53 else "white"
                    label = f"{value:.2f}"
                ax.text(j, i, label, ha="center", va="center", color=color, fontsize=9)
        summary_images.append(im)

        ax = time_axes[row]
        time_curves = panel.reshape(-1, reach_steps)
        time_images.append(ax.imshow(time_curves, aspect="auto", interpolation="nearest", **colors))
        ax.set(title=title, xlabel="Stimulation step")
        for group_edge in range(len(col_values), len(time_labels), len(col_values)):
            ax.axhline(group_edge - 0.5, color="#344054", lw=0.6)
        for line_idx in np.flatnonzero(~np.isfinite(time_curves).any(axis=1)):
            ax.text((reach_steps - 1) / 2, line_idx, "n/a", ha="center", va="center", fontsize=9)

    time_axes[0].set_yticks(range(len(time_labels)), labels=time_labels)
    time_axes[0].set_ylabel(f"{row_axis_label} / {col_axis_label}")
    summary.colorbar(summary_images[0], ax=summary_axes[:2].ravel(), label="aCCE (steps)", shrink=0.8)
    summary.colorbar(summary_images[2], ax=summary_axes[2].ravel(), label="aCCE difference (steps)")
    timeline.colorbar(time_images[0], ax=time_axes[:2], label="aCCE (steps)", orientation="horizontal")
    timeline.colorbar(time_images[2], ax=time_axes[2], label="aCCE difference (steps)", orientation="horizontal")
    output_dir.mkdir(parents=True, exist_ok=True)
    for fig, suffix in figures:
        path = output_dir / f"{stem}_{suffix}.png"
        fig.savefig(path, dpi=220)
        print(f"Saved {path}")
    if show:
        plt.show()
    for fig, _ in figures:
        plt.close(fig)


def main():
    """Run the configured grid and save summary/comparison outputs."""
    plt.rcParams.update({"font.size": font_size})
    if plot_sensitivity_grid:
        plot_sensitivity_heatmaps(folder, Path(img_folder) / "Plots", show=show_sensitivity_plots)
        return

    testfolders, which_params, which_params_values, current_param_dicts = build_filenames()
    ensure_plot_dirs(testfolders)

    param_combinations = [tuple(params[name] for name in which_params) for params in current_param_dicts]
    summary_rows = []
    res_files_used = []
    overall_rts = None
    last_params = {}
    t_stim_to_run = range(100)

    for idx, testfolder in enumerate(testfolders):
        print("Processing folder: " + testfolder)
        current_params = current_param_dicts[idx] if idx < len(current_param_dicts) else {}
        print("current params: ", current_params)

        RTs_seq, res_file, compressed = compute_or_load_rt_sequence(testfolder)
        t_stim_to_run = range(RTs_seq.shape[0])
        res_files_used.append(res_file)

        if overall_rts is None:
            overall_rts = np.zeros((len(testfolders), RTs_seq.shape[0]))
        overall_rts[idx, :] = RTs_seq[:, 0]

        if plot_sequence:
            save_sequence_plot(testfolder, RTs_seq, t_stim_to_run, idx, compressed)
        if plot_rt_sequence:
            save_rt_sequence_plot(testfolder, RTs_seq, t_stim_to_run, compressed,
                                  as_latency=rt_sequence_as_latency)

        summary_rows.append(summarize_sequence(testfolder, RTs_seq, current_params, which_params))
        last_params = current_params

    save_summary(summary_rows, testfolders, which_params)
    plot_overlay(testfolders, res_files_used, t_stim_to_run, last_params, which_params)
    plot_pairwise_differences(testfolders, res_files_used, t_stim_to_run)

    if overall_rts is not None:
        plot_div_differences(which_params, which_params_values, param_combinations, overall_rts, t_stim_to_run)


if __name__ == "__main__":
    main()
