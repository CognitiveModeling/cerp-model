
# Further plots
# including some used in the Shiny app as well

import numpy as np
import matplotlib.pyplot as plt
from itertools import product
import os

import utilities
import plotting
import model_core_new as model_core


# some constants and indices
congr_upright_indices = [0, 3]
congr_updown_indices = [5, 6]
incongr_upright_indices = [1, 2]
incongr_updown_indices = [4, 7]


# make a comparison plot of two datasets, showing the reaction times for both
def compare_rt_plots(rt_data1, rt_data2, title1="Dataset 1", title2="Dataset 2"):
    # Extracting the reaction time data
    data1 = utilities.get_rt_df_(rt_data1)
    data2 = utilities.get_rt_df_(rt_data2)

    fig, axs = plt.subplots(1, 2, figsize=(12, 6), sharey=True)

    # Plot for the first dataset
    axs[0].errorbar(
        [0.2, 0.8],
        [np.mean(data1[data1["Condition"] == "Congruent Upright"]["RT"]),
         np.mean(data1[data1["Condition"] == "Incongruent Upright"]["RT"])],
        yerr=[np.std(data1[data1["Condition"] == "Congruent Upright"]["RT"]),
              np.std(data1[data1["Condition"] == "Incongruent Upright"]["RT"])],
        fmt='d-', label="Upright"
    )
    axs[0].errorbar(
        [0.203, 0.803],
        [np.mean(data1[data1["Condition"] == "Congruent Upside-Down"]["RT"]),
         np.mean(data1[data1["Condition"] == "Incongruent Upside-Down"]["RT"])],
        yerr=[np.std(data1[data1["Condition"] == "Congruent Upside-Down"]["RT"]),
              np.std(data1[data1["Condition"] == "Incongruent Upside-Down"]["RT"])],
        fmt='d-', label="Upside-Down"
    )
    axs[0].set_title(title1)
    axs[0].set_ylabel("RT")
    axs[0].set_xticks([0.2, 0.8])
    axs[0].set_xlim(0, 1)
    axs[0].set_xticklabels(["Congruent", "Incongruent"])
    axs[0].legend(title="Bottle Orientation")

    # Plot for the second dataset
    axs[1].errorbar(
        [0.2, 0.8],
        [np.mean(data2[data2["Condition"] == "Congruent Upright"]["RT"]),
         np.mean(data2[data2["Condition"] == "Incongruent Upright"]["RT"])],
        yerr=[np.std(data2[data2["Condition"] == "Congruent Upright"]["RT"]),
              np.std(data2[data2["Condition"] == "Incongruent Upright"]["RT"])],
        fmt='d-', label="Upright"
    )
    axs[1].errorbar(
        [0.203, 0.803],
        [np.mean(data2[data2["Condition"] == "Congruent Upside-Down"]["RT"]),
         np.mean(data2[data2["Condition"] == "Incongruent Upside-Down"]["RT"])],
        yerr=[np.std(data2[data2["Condition"] == "Congruent Upside-Down"]["RT"]),
              np.std(data2[data2["Condition"] == "Incongruent Upside-Down"]["RT"])],
        fmt='d-', label="Upside-Down"
    )
    axs[1].set_title(title2)
    axs[1].set_xticks([0.2, 0.8])
    axs[1].set_xlim(0,1)
    axs[1].set_xticklabels(["Congruent", "Incongruent"])
    axs[1].legend(title="Bottle Orientation")

    plt.tight_layout()
    return fig


# a plot with four subplots for congruent/incongruent, upright/upside-down trials, focus
def plot_focus_fours(trials_data):
    # getting parts here depending on the indices
    congr_up_data = utilities.get_means_further_trials(trials_data[congr_upright_indices])
    incongr_up_data = utilities.get_means_further_trials(trials_data[incongr_upright_indices])
    congr_down_data = utilities.get_means_further_trials(trials_data[congr_updown_indices])
    incongr_down_data = utilities.get_means_further_trials(trials_data[incongr_updown_indices])

    # see if there are different timesteps_reach values or not, decide whether to share x row-wise or total
    t_reachs = trials_data[:,0,5]
    sharex = True if np.all(t_reachs == t_reachs[0]) else 'row'

    fig, axs = plt.subplots(2, 2, figsize=(12, 10), sharex=sharex, sharey=True)

    # helper function to plot the focus values
    def plot_focus_subplot(ax, data, title):
        timesteps_reach = int(data[0, 5])
        F = data[:(timesteps_reach + model_core.timesteps_transport), 19:24]
        ax.plot(F[:, 1], label="F[1] (reach)", alpha=0.7)
        ax.plot(F[:, 2], label="F[2] (grasp)", alpha=0.7)
        ax.plot(F[:, 3], label="F[3] (transp.)", alpha=0.7)
        ax.plot(F[:, 4], label="F[4] (put-d.)", alpha=0.7)
        ax.plot(F[:, 0], label="F[0] (idle)", alpha=0.7)
        ax.axvline(timesteps_reach, color='grey', alpha=0.5)
        ax.set_xlim(0, timesteps_reach + model_core.timesteps_transport)
        ax.set_title(title)
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Focus value")

    # Single subplots for each condition
    plot_focus_subplot(axs[0, 0], congr_up_data, "Congruent Upright")
    axs[0, 0].legend()

    plot_focus_subplot(axs[0, 1], incongr_up_data, "Incongruent Upright")

    plot_focus_subplot(axs[1, 0], congr_down_data, "Congruent Upside-Down")

    plot_focus_subplot(axs[1, 1], incongr_down_data, "Incongruent Upside-Down")

    # Layout
    plt.tight_layout()
    return fig

# same with inf_event instead of focus
def plot_inf_event_fours(trials_data):
    # getting parts here depending on the indices
    congr_up_data = utilities.get_means_further_trials(trials_data[congr_upright_indices])
    incongr_up_data = utilities.get_means_further_trials(trials_data[incongr_upright_indices])
    congr_down_data = utilities.get_means_further_trials(trials_data[congr_updown_indices])
    incongr_down_data = utilities.get_means_further_trials(trials_data[incongr_updown_indices])

    # see if there are different timesteps_reach values or not, decide whether to share x row-wise or total
    t_reachs = trials_data[:,0,5]
    sharex = True if np.all(t_reachs == t_reachs[0]) else 'row'

    fig, axs = plt.subplots(2, 2, figsize=(12, 10), sharex=sharex, sharey=True)

    # helper function to plot the inferred event values
    def plot_inf_event_subplot(ax, data, title):
        timesteps_reach = int(data[0, 5])
        ax.plot(data[:(timesteps_reach + model_core.timesteps_transport), 18], label="inferred event", color="black")
        ax.axhline(0, color="lightblue", linestyle="dotted")
        ax.axhline(1, color="blue", linestyle="dotted")
        ax.axhline(2, color="orange", linestyle="dotted")
        ax.axhline(3, color="green", linestyle="dotted")
        ax.axhline(4, color="purple", linestyle="dotted")
        ax.set_xlabel("Timestep")
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_yticklabels(["idle", "reach", "grasp", "transport", "put-down"], rotation=45)
        ax.axvline(timesteps_reach, color='grey', alpha=0.5)
        ax.set_title(title)

    # Single subplots for each condition
    plot_inf_event_subplot(axs[0, 0], congr_up_data, "Congruent Upright")

    plot_inf_event_subplot(axs[0, 1], incongr_up_data, "Incongruent Upright")

    plot_inf_event_subplot(axs[1, 0], congr_down_data, "Congruent Upside-Down")

    plot_inf_event_subplot(axs[1, 1], incongr_down_data, "Incongruent Upside-Down")

    # Layout
    plt.tight_layout()
    return fig


# Load a single dataset
def load_dataset(filename=None, test_base=None,
                 e_tr=None, res=None, decay_par=None, b=None, epb=None,
                 bins=None, l_r=None, no_transition_probs=None,
                 noise=None, extra_noise_r=None, extra_noise_uni=None,
                 timesteps_reach_shorter=None, timesteps_reach_longer=None,
                 timestep_bottle_appearance=None, timestep_stim=None, reps=None,
                 file_path_data="Experiments-Data"):
    # check if either filename or others, construct filename from the rest if not
    if filename is None:
        if test_base is None or e_tr is None or res is None or decay_par is None or b is None or epb is None \
                or bins is None or l_r is None or no_transition_probs is None or noise is None:
            raise ValueError("Either filename must be provided, or all parameters to construct it.")
        filename = test_base
        filename += f"_e_{e_tr}_r_{res}_decay{decay_par}_b{b}_epb{epb}_{bins}bins_t_lr_{str(l_r)}_ntp_{str(no_transition_probs)}_"
        filename += f"nb_{str(noise)}_"
        if extra_noise_r is not None:
            filename += f"r_{str(extra_noise_r)}_"
        if extra_noise_uni is not None:
            filename += f"uni_{str(extra_noise_uni)}_"
        if timesteps_reach_shorter != 100 or timesteps_reach_longer != 120:
            filename += f"t_reach_{timesteps_reach_shorter}_{timesteps_reach_longer}_"
        filename += f"t_bottle_{timestep_bottle_appearance}_stim_{timestep_stim}"
        if reps != 100:
            filename += f"_reps_{reps}"

    file_path = f"{file_path_data}/{filename}.npz"
    #file_path_figs = f"Experiments-Results-gridsearch/{filename}/"
    data = np.load(file_path, allow_pickle=True)
    rt_data = data['rt_data']
    res_data = data['res_data']
    ent_data = data['entropies']

    return rt_data, res_data, ent_data

def load_multiple_datasets(filenames=None, test_base=None,
                           e_tr=None, res=None, decay_par=None, b=None, epb=None,
                           bins=None, l_r=None, no_transition_probs=None,
                           noise=None, extra_noise_r=None, extra_noise_uni=None,
                           timesteps_reach_shorter=None, timesteps_reach_longer= None,
                           timestep_bottle_appearance=None, timestep_stim=None,
                           reps=None, file_path_data="Experiments-Data"):
    datasets = []

    # If filenames are provided, load those datasets directly
    if filenames is not None:
        for filename in filenames:
            datasets.append(load_dataset(filename=filename))
        return datasets

    # Check if one of the parameters is a list, if so, create combinations
    param_lists = [e_tr, res, decay_par, b, epb, bins, l_r, no_transition_probs, noise, extra_noise_r, extra_noise_uni]
    if any(isinstance(param, list) for param in param_lists):

        param_names = ['e_tr', 'res', 'decay_par', 'b', 'epb', 'bins', 'l_r', 'no_transition_probs', 'noise',
                       'extra_noise_r', 'extra_noise_uni']
        param_values = [e_tr, res, decay_par, b, epb, bins, l_r, no_transition_probs, noise, extra_noise_r,
                        extra_noise_uni]

        # Get all combinations of the parameters
        param_combinations = product(*[p if isinstance(p, list) else [p] for p in param_values])

        for combination in param_combinations:
            params = dict(zip(param_names, combination))
            datasets.append(load_dataset(test_base=test_base, **params,
                                         timestep_bottle_appearance=timestep_bottle_appearance,
                                         timestep_stim=timestep_stim, reps=reps,
                                         timesteps_reach_shorter=timesteps_reach_shorter,
                                         timesteps_reach_longer=timesteps_reach_longer,
                                         file_path_data=file_path_data))
    else:
        # If there are no lists, just load the dataset with the provided parameters
        datasets.append(load_dataset(test_base=test_base, e_tr=e_tr, res=res, decay_par=decay_par, b=b, epb=epb,
                                      bins=bins, l_r=l_r, no_transition_probs=no_transition_probs, noise=noise,
                                      extra_noise_r=extra_noise_r, extra_noise_uni=extra_noise_uni,
                                      timestep_bottle_appearance=timestep_bottle_appearance,
                                      timestep_stim=timestep_stim, reps=reps,
                                      timesteps_reach_shorter=timesteps_reach_shorter,
                                      timesteps_reach_longer=timesteps_reach_longer,
                                      file_path_data=file_path_data))

    print(len(datasets), "datasets loaded.")
    return datasets

# same, getting the filenames for the datasets
def get_filenames(test_base=None, e_tr=None, res=None, decay_par=None, b=None, epb=None,
                    bins=None, l_r=None, no_transition_probs=None,
                    noise=None, extra_noise_r=None, extra_noise_uni=None,
                    timesteps_reach_shorter=100, timesteps_reach_longer=120,
                    timestep_bottle_appearance=None, timestep_stim=None, reps=100):
    if test_base is None or e_tr is None or res is None or decay_par is None or b is None or epb is None \
                or bins is None or l_r is None or no_transition_probs is None or noise is None:
        raise ValueError("All parameters must be provided to construct the filename.")
    # get various combinations, if at least one of the parameters is a list
    param_lists = [e_tr, res, decay_par, b, epb, bins, l_r, no_transition_probs, noise, extra_noise_r, extra_noise_uni]
    if any(isinstance(param, list) for param in param_lists):
        # create a list of all parameters with lists
        param_names = ['e_tr', 'res', 'decay_par', 'b', 'epb', 'bins', 'l_r', 'no_transition_probs', 'noise',
                       'extra_noise_r', 'extra_noise_uni']
        param_values = [e_tr, res, decay_par, b, epb, bins, l_r, no_transition_probs, noise, extra_noise_r,
                        extra_noise_uni]

        # create all combinations of the parameters
        param_combinations = product(*[p if isinstance(p, list) else [p] for p in param_values])

        filenames = []
        for combination in param_combinations:
            params = dict(zip(param_names, combination))
            filename = f"{test_base}_e_{params['e_tr']}_r_{params['res']}_decay{params['decay_par']}_b{params['b']}" + \
                       f"_epb{params['epb']}_{params['bins']}bins_t_lr_{str(params['l_r'])}" + \
                       f"_ntp_{str(params['no_transition_probs'])}_nb_{str(params['noise'])}"
            if params['extra_noise_r'] is not None:
                filename += f"_r_{str(params['extra_noise_r'])}"
            if params['extra_noise_uni'] is not None:
                filename += f"_uni_{str(params['extra_noise_uni'])}"
            if timesteps_reach_shorter != 100 or timesteps_reach_longer != 120:
                filename += f"_t_reach_{timesteps_reach_shorter}_{timesteps_reach_longer}"
            filename += f"_t_bottle_{timestep_bottle_appearance}_stim_{timestep_stim}"
            if reps != 100:
                filename += f"_reps_{reps}"
            filenames.append(filename)
        # also return which parameters were a list
        which_params = [name for name, value in zip(param_names, param_values) if isinstance(value, list)]
        which_params_values = [value for value in param_values if isinstance(value, list)]
    else:
        # if no lists, just construct the filename
        filename = f"{test_base}_e_{e_tr}_r_{res}_decay{decay_par}_b{b}_epb{epb}_{bins}bins_t_lr_{str(l_r)}" + \
                     f"_ntp_{str(no_transition_probs)}_nb_{str(noise)}"
        if extra_noise_r is not None:
            filename += f"_r_{str(extra_noise_r)}"
        if extra_noise_uni is not None:
            filename += f"_uni_{str(extra_noise_uni)}"
        if timestep_reach_shorter != 100 or timestep_reach_longer != 120:
                filename += f"_t_reach_{timestep_reach_shorter}_{timestep_reach_longer}"
        filename += f"_t_bottle_{timestep_bottle_appearance}_stim_{timestep_stim}"
        if reps != 100:
            filename += f"_reps_{reps}"
        filenames = [filename]
        which_params = None
        which_params_values = None

    return filenames, which_params, which_params_values



if __name__ == "__main__":

    # parameters, including some default presets
    l_r = 0.05 # 0.1
    timestep_bottle_appearance = 0
    timestep_stim = 20

    bins = 100
    e_tr = 0.0001
    res = 1
    decay_par = 0.1

    b = 1.0 # 0.1
    epb = 0.1
    no_transition_probs = 0.95
    noise = [0.1,0.2]
    extra_noise_r = None
    extra_noise_uni = None

    timesteps_reach_shorter = 100
    timesteps_reach_longer = 120

    reps = 100

    file_path_data = "Experiments-Data"
    file_path_figs = "Experiments-Results-gridsearch"

    test_base = f"t_71_t3_all_"

    # data, rts, ent = load_dataset(test_base=test_base, e_tr=e_tr, res=res, decay_par=decay_par, b=b, epb=epb,
    #                              bins=bins, l_r=l_r, no_transition_probs=no_transition_probs,
    #                              noise=noise, extra_noise_r = extra_noise_r, extra_noise_uni=extra_noise_uni,
    #                               timestep_bottle_appearance=timestep_bottle_appearance,
    #                              timestep_stim=timestep_stim)

    # loading multiple datasets - function returns tuples of datasets
    datasets = load_multiple_datasets(test_base=test_base, e_tr=e_tr, res=res, decay_par=decay_par, b=b, epb=epb,
                                      bins=bins, l_r=l_r, no_transition_probs=no_transition_probs, noise=noise,
                                      extra_noise_r=extra_noise_r, extra_noise_uni=extra_noise_uni,
                                      timestep_bottle_appearance=timestep_bottle_appearance,
                                      timestep_stim=timestep_stim,
                                      timesteps_reach_shorter=timesteps_reach_shorter,
                                      timesteps_reach_longer=timesteps_reach_longer,
                                      reps=reps, file_path_data=file_path_data)

    # get all res_data (first entry in the tuples)
    res_data_ = [data[0] for data in datasets]

    # for now, try plotting the first dataset
    rt_data, res_data, ent_data = datasets[0]

    prog_trial_mean = plotting.plot_trial_progression(res_data[0])
    # save (below) or show
    plt.show()


    # RT plots of two datasets
    if len(datasets) >= 2:
        fig = compare_rt_plots(datasets[0][0], datasets[1][0], title1 = "Base", title2 = "Extra Noise")
        filenames, which_params, which_params_values = get_filenames(test_base=test_base, e_tr=e_tr, res=res, decay_par=decay_par, b=b,
                                          epb=epb, bins=bins, l_r=l_r, no_transition_probs=no_transition_probs, noise=noise,
                                          extra_noise_r=extra_noise_r, extra_noise_uni=extra_noise_uni,
                                          timestep_bottle_appearance=timestep_bottle_appearance,
                                          timestep_stim=timestep_stim, reps=reps,
                                          timesteps_reach_shorter=timesteps_reach_shorter,
                                          timesteps_reach_longer=timesteps_reach_longer)

        # get a name for this and save it in every folder that is included here
        print(which_params)
        print(which_params_values)
        fig_file_name = f"rt_comparison_{test_base}_"
        for param in which_params:
            fig_file_name += f"{param}_"
        for value in which_params_values:
            if isinstance(value, list):
                fig_file_name += "_".join(map(str, value))
            else:
                fig_file_name += str(value)
        fig_file_name += ".png"
        for filename in filenames:
            if not os.path.exists(file_path_figs + f"/{filename}"):
                os.makedirs(file_path_figs + f"/{filename}")
            fig.savefig(f"{file_path_figs}/{filename}/{fig_file_name}")
            print(f"Saved figure to {filename}/{fig_file_name}")
        plt.show()


    # plot several focus/inf event plots

    # plot the focus for combinations, etc.
    fig = plot_focus_fours(res_data)
    plt.show()

    # save in the specific folder
    fig_file_name = f"{test_base}_{e_tr}_{res}_{decay_par}_{b}_{epb}_{bins}bins_t_lr_{l_r}_ntp_{no_transition_probs}_nb_{noise}"
    if extra_noise_r is not None:
        fig_file_name += f"_r_{extra_noise_r}"
    if extra_noise_uni is not None:
        fig_file_name += f"_uni_{extra_noise_uni}"
    fig_file_name += f"_t_bottle_{timestep_bottle_appearance}_stim_{timestep_stim}"
    if reps != 100:
        fig_file_name += f"_reps_{reps}"
    #fig_file_name += f".png"
    fig.savefig(f"{file_path_figs}/Plots/plot_focus_fours_{fig_file_name}.png")

    # same with inf event
    fig = plot_inf_event_fours(res_data)
    fig.savefig(f"{file_path_figs}/Plots/plot_inf_event_fours_{fig_file_name}.png")
    plt.show()

    prog_trial_mean.savefig(f"{file_path_figs}/Plots/plot_trial_progression_{fig_file_name}.png")
    # try:
    #    prog_trial_mean.savefig(f"{file_path_figs}/{filenames[0]}/{fig_file_name}")
    # except:
    #    prog_trial_mean.savefig(f"{file_path_figs}/{filename}/{fig_file_name}")

    # other plots?
    # ...

