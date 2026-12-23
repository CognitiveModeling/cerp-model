# Command-line grid search for the cleaned aCCE model.

import argparse
import os
from itertools import product

import matplotlib.pyplot as plt
import numpy as np

import model_core
import utilities


LEFT = 1
RIGHT = 2
THUMB = 1
INDEX = 2
UPRIGHT = 1
UPSIDE_DOWN = -1


def _parse_value(value):
    if value in {"None", "none", "null"}:
        return None
    try:
        if any(char in value for char in [".", "e", "E"]):
            return float(value)
        return int(value)
    except ValueError:
        return value


def _parse_list(value):
    if isinstance(value, list):
        return value
    return [_parse_value(part.strip()) for part in str(value).split(",") if part.strip()]


def _mod_piece(value):
    if value is None:
        return None
    value = str(value).strip("_")
    if value in {"", "None", "none", "null"}:
        return None
    return value


def _build_mod(mod_stub, mod_extra, allocation, mod_override, no_fwd, no_motor_uncertainty_planning):
    if mod_override is not None:
        return None if mod_override == "None" else mod_override

    pieces = []
    stub = _mod_piece(mod_stub)
    if stub:
        pieces.append(stub)

    for extra in mod_extra:
        extra = _mod_piece(extra)
        if extra:
            pieces.append(extra)
    if no_fwd:
        pieces.append("no_fwd")
    if no_motor_uncertainty_planning:
        pieces.append("thr_Inf")

    if allocation == "direct":
        return "_".join(pieces) if pieces else None
    pieces.append(allocation)
    return "_".join(pieces)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the cleaned aCCE model grid search with command-line parameters."
    )
    parser.add_argument("--test", default="basic_", help="Base test name prefix.")
    parser.add_argument("--mod-stub", default="", help="Base mod name before allocation mode.")
    parser.add_argument(
        "--mod-extra",
        action="append",
        default=[],
        help="Additional mod option to insert between stub and allocation. Can be repeated.",
    )
    parser.add_argument("--mod", default=None, help="Override all switches that build the mod string.")
    parser.add_argument("--no-fwd", action="store_true", help="Add no_fwd to the generated mod string.")
    parser.add_argument(
        "--no-motor-uncertainty-planning",
        action="store_true",
        help="Add thr_Inf to the generated mod string.",
    )
    parser.add_argument(
        "--allocation",
        choices=["direct", "sample_each_step", "sampling", "sampling_full"],
        default="sampling",
        help="Allocation/update mode to encode in mod.",
    )

    parser.add_argument("--folder", default="Exp-Results-search/", help="Folder for figures and RT summaries.")
    parser.add_argument("--data-folder", default="Exp-Data/", help="Folder for saved .npz data.")
    extra_trial_plots = parser.add_mutually_exclusive_group()
    extra_trial_plots.add_argument("--extra-trial-plots", dest="extra_trial_plots", action="store_true")
    extra_trial_plots.add_argument("--no-extra-trial-plots", dest="extra_trial_plots", action="store_false")
    parser.set_defaults(extra_trial_plots=True)

    save_uncompressed = parser.add_mutually_exclusive_group()
    save_uncompressed.add_argument("--save-uncompressed", dest="save_uncompressed", action="store_true")
    save_uncompressed.add_argument("--no-save-uncompressed", dest="save_uncompressed", action="store_false")
    parser.set_defaults(save_uncompressed=False)

    parser.add_argument("--dlr", type=_parse_list, default=[0.03], help="Comma-separated drift learning rates.")
    parser.add_argument("--prs", type=_parse_list, default=[0.01, 0.1], help="Comma-separated drift prior SDs.")
    parser.add_argument("--bins", type=_parse_list, default=[100], help="Comma-separated bin counts.")
    parser.add_argument("--l-r", dest="l_r", type=_parse_list, default=[0.01], help="Comma-separated learning rates.")
    parser.add_argument("--noise", type=_parse_list, default=[0.005], help="Comma-separated observation noise values.")
    parser.add_argument("--b", type=_parse_list, default=[3], help="Comma-separated entropy softmax bases.")
    parser.add_argument("--decay-par", type=_parse_list, default=[0.1], help="Comma-separated decay parameters.")
    parser.add_argument("--reps", dest="len_reps", type=_parse_list, default=[100], help="Comma-separated repetitions.")
    parser.add_argument("--res", type=_parse_list, default=[1], help="Comma-separated resource budgets.")
    parser.add_argument("--sfn", type=_parse_list, default=[0.01], help="Comma-separated forward-noise values.")
    parser.add_argument("--div", type=_parse_list, default=[0, 0.1, "v0.1_2"], help="Comma-separated drift values.")

    parser.add_argument("--timestep-bottle-appearance", type=_parse_list, default=[0])
    parser.add_argument("--timestep-stim", type=_parse_list, default=[0])
    parser.add_argument("--timesteps-transport", type=int, default=100)
    parser.add_argument("--timesteps-reach-shorter", type=_parse_list, default=[100])
    parser.add_argument("--timesteps-reach-longer", type=_parse_list, default=[100])
    return parser.parse_args()


def _grid_parameters(args):
    params = {
        "bins": args.bins,
        "l_r": args.l_r,
        "noise": args.noise,
        "b": args.b,
        "decay_par": args.decay_par,
        "r": args.res,
        "sfn": args.sfn,
        "div": args.div,
        "timesteps_reach_shorter": args.timesteps_reach_shorter,
        "timesteps_reach_longer": args.timesteps_reach_longer,
        "timestep_bottle_appearance": args.timestep_bottle_appearance,
        "timestep_stim": args.timestep_stim,
        "len_reps": args.len_reps,
        "dlr": args.dlr,
        "prs": args.prs,
    }

    list_param_names = [name for name, value in params.items() if isinstance(value, list)]
    if list_param_names:
        print(f"Grid search detected for parameters: {list_param_names}")
        combinations = list(product(*[params[name] for name in list_param_names]))
        print(f"Total combinations to test: {len(combinations)}")
    else:
        print("Single parameter set mode")
        combinations = [()]

    return params, list_param_names, combinations


def _current_params(params, list_param_names, combo, combo_idx, total):
    if list_param_names:
        current = params.copy()
        current.update(dict(zip(list_param_names, combo)))
        print(f"Running combination {combo_idx + 1}/{total}: {dict(zip(list_param_names, combo))}")
        return current

    print("Running single parameter configuration")
    return params


def _save_rt_summary(figures_folder, RTs):
    RTs = RTs[RTs[:, 0] != 0]
    RTs = RTs[~np.isnan(RTs[:, 0])]

    is_congr = np.array([model_core.is_congruent(trial) for trial in RTs[:, 1:]], dtype=bool)
    congr_upright = (RTs[:, 1] == UPRIGHT) & is_congr
    congr_upsidedown = (RTs[:, 1] == UPSIDE_DOWN) & is_congr
    incongr_upright = (RTs[:, 1] == UPRIGHT) & ~is_congr
    incongr_upsidedown = (RTs[:, 1] == UPSIDE_DOWN) & ~is_congr

    print("Mean RTs for congruent and incongruent trials: ", np.mean(RTs[:, 0][is_congr]), np.mean(RTs[:, 0][~is_congr]))
    np.savetxt(figures_folder + "RTs.csv", RTs, delimiter=",")
    with open(figures_folder + "RTs.txt", "w") as f:
        f.write("Mean RTs per bottle orientation: " + str(np.mean(RTs[:, 0][RTs[:, 1] == UPRIGHT])) + ", " + str(np.mean(RTs[:, 0][RTs[:, 1] == UPSIDE_DOWN])) + "\n")
        f.write("Mean RTs per stimulated finger: " + str(np.mean(RTs[:, 0][RTs[:, 2] == THUMB])) + ", " + str(np.mean(RTs[:, 0][RTs[:, 2] == INDEX])) + "\n")
        f.write("Mean RTs per distractor side: " + str(np.mean(RTs[:, 0][RTs[:, 3] == LEFT])) + ", " + str(np.mean(RTs[:, 0][RTs[:, 3] == RIGHT])) + "\n")
        f.write("Mean RTs for congruent and incongruent trials: " + str(np.mean(RTs[:, 0][is_congr])) + ", " + str(np.mean(RTs[:, 0][~is_congr])) + "\n")
        f.write("Mean RTs for congruent upright and upside-down trials: " + str(np.mean(RTs[:, 0][congr_upright])) \
                + ", " + str(np.mean(RTs[:, 0][congr_upsidedown])) + "\n")
        f.write("Mean RTs for incongruent upright and upside-down trials: " + str(np.mean(RTs[:, 0][incongr_upright])) \
                + ", " + str(np.mean(RTs[:, 0][incongr_upsidedown])) + "\n")
        acce = np.mean(RTs[:, 0][~is_congr]) - np.mean(RTs[:, 0][is_congr])
        f.write(f"Overall aCCE (mean incongruent RT minus mean congruent RT): {acce}\n")

    mean_rt_congruent = np.mean(RTs[:, 0][is_congr])
    mean_rt_incongruent = np.mean(RTs[:, 0][~is_congr])
    mean_rt_congruent_upright = np.mean(RTs[:, 0][congr_upright])
    mean_rt_congruent_upsidedown = np.mean(RTs[:, 0][congr_upsidedown])
    mean_rt_incongruent_upright = np.mean(RTs[:, 0][incongr_upright])
    mean_rt_incongruent_upsidedown = np.mean(RTs[:, 0][incongr_upsidedown])

    std_congruent_upright = np.std(RTs[:, 0][congr_upright])
    std_congruent_upsidedown = np.std(RTs[:, 0][congr_upsidedown])
    std_incongruent_upright = np.std(RTs[:, 0][incongr_upright])
    std_incongruent_upsidedown = np.std(RTs[:, 0][incongr_upsidedown])

    plt.figure(figsize=(4.5, 3), tight_layout=True)
    plt.errorbar([0.15, 0.85], [mean_rt_congruent_upright, mean_rt_incongruent_upright],
                 yerr=[std_congruent_upright, std_incongruent_upright], color="green", label="upright", fmt="d-")
    plt.errorbar([0.15, 0.85], [mean_rt_congruent_upsidedown, mean_rt_incongruent_upsidedown],
                 yerr=[std_congruent_upsidedown, std_incongruent_upsidedown], color="red", label="upside-down", fmt="d-")
    plt.xticks([0.15, 0.85], ["congruent", "incongruent"])
    plt.legend(title="Bottle orientation")
    plt.xlim(0, 1)
    plt.ylabel("RTs")
    plt.savefig(figures_folder + "RTs_plot_1.png")
    plt.close()

    plt.figure(figsize=(4.5, 3), tight_layout=True)
    plt.errorbar([0.15, 0.85], [mean_rt_congruent, mean_rt_incongruent],
                 yerr=[np.std(RTs[:, 0][is_congr]), np.std(RTs[:, 0][~is_congr])], color="black", fmt="d-")
    plt.xticks([0.15, 0.85], ["congruent", "incongruent"])
    plt.xlim(0, 1)
    plt.ylabel("Simulated RTs")
    plt.savefig(figures_folder + "RTs_plot2.png")
    plt.close()


def run_grid_search(args):
    mod = _build_mod(
        args.mod_stub,
        args.mod_extra,
        args.allocation,
        args.mod,
        args.no_fwd,
        args.no_motor_uncertainty_planning,
    )
    test = args.test
    if mod is not None:
        test += mod + "_"

    idxes_plot = [0, 4] if args.extra_trial_plots else []
    params, list_param_names, combinations = _grid_parameters(args)

    for combo_idx, combo in enumerate(combinations):
        current = _current_params(params, list_param_names, combo, combo_idx, len(combinations))

        test_curr = utilities.get_file_name(
            test,
            current["dlr"],
            current["prs"],
            current["div"],
            current["r"],
            current["decay_par"],
            current["b"],
            current["bins"],
            current["l_r"],
            current["sfn"],
            current["noise"],
            current["timesteps_reach_shorter"],
            current["timesteps_reach_longer"],
            current["timestep_bottle_appearance"],
            current["timestep_stim"],
            current["len_reps"],
            args.timesteps_transport,
        )

        figures_folder = os.path.join(args.folder, test_curr, "")
        os.makedirs(figures_folder, exist_ok=True)
        os.makedirs(args.data_folder, exist_ok=True)
        print("figures_folder: ", figures_folder)

        RTs, trial_datasets, entropies_all = model_core.run_trials(
            l_r=current["l_r"],
            noise=current["noise"],
            num_trials=current["len_reps"],
            bins=current["bins"],
            b_entropies=current["b"],
            timesteps_reach_shorter=current["timesteps_reach_shorter"],
            timesteps_reach_longer=current["timesteps_reach_longer"],
            decay_par=current["decay_par"],
            timestep_bottle_appearance=current["timestep_bottle_appearance"],
            timestep_stim=current["timestep_stim"],
            res=current["r"],
            mod=mod,
            sfn=current["sfn"],
            div=current["div"],
            dlr=current["dlr"],
            prs=current["prs"],
            figures_folder=figures_folder,
            idxes_plot=idxes_plot,
            timesteps_transport=args.timesteps_transport,
        )

        if trial_datasets.shape[0] > 8 and args.save_uncompressed:
            path = os.path.join(args.data_folder, test_curr + "_all.npz")
            np.savez(path, rt_data=RTs, res_data=trial_datasets, entropies=entropies_all)
        if trial_datasets.shape[0] > 8:
            trial_datasets = utilities.get_means_datasets(trial_datasets)
        if entropies_all.shape[0] > 8:
            entropies_all = utilities.get_means_entropies(entropies_all)
        path = os.path.join(args.data_folder, test_curr + ".npz")
        np.savez(path, rt_data=RTs, res_data=trial_datasets, entropies=entropies_all)

        if args.extra_trial_plots:
            from plotting import plot_focus_twos
            fig = plot_focus_twos(trial_datasets, font_size=8)
            fig.savefig(figures_folder + "plot_focus_twos.png", dpi=300)
            plt.close(fig)

        _save_rt_summary(figures_folder, RTs)


if __name__ == "__main__":
    run_grid_search(parse_args())
