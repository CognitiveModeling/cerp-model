
# A grid search to run the acce model with given parameters

import numpy as np
import matplotlib.pyplot as plt
import os

import utilities
import model_core

from itertools import product

LEFT = 1
RIGHT = 2
THUMB = 1
INDEX = 2 
UPRIGHT = 1
UPSIDE_DOWN = -1

#folder = "Experiments-Results-gridsearch/"
folder = "Exp-Results-search/"

test = "basic_"

mod = "sampling"

if mod is not None:
    test += mod + "_"

extra_trial_plots = False# True # plots with the mean of the trial datasets for each configuration
idxes_plot = [0,4] if extra_trial_plots else None

# potentially save all data instead of (in addition to) just means
save_uncompressed = True # False

dlr = [0.03] # drift learning rate
prs = [0.01, 0.1] # drift estimation prior standard deviation

bins = 100 # number of bins for the binned distributions
l_r = [0.01] # learning rate
noise_base = [0.005] # noise (on observation, all hand dimensions)

b = [3] # softmax gain parameter (for entropies in determining the focus weights)
decay_par = 0.1 # decay parameter (for all distributions)

len_reps = 100#1  # number of trials to run (for each configuration)
res = 1 # resource budget

sfn = [0.01] # forward model noise level

# drift
div = [0, 0.1, 'v0.1_2']

# timesteps for bottle appearance and stimulation
timestep_bottle_appearance = 0
timestep_stim = 0
# timesteps for reaching and transport - may be longer for reach to upside-down bottle
timesteps_transport = 100
timesteps_reach_shorter = 100
timesteps_reach_longer = 100

# A grid search - if one or some of these parameters are lists
param_lists = [bins, l_r, noise_base, b, decay_par, res, sfn, div,
               timesteps_reach_shorter, timesteps_reach_longer, timestep_bottle_appearance, timestep_stim, len_reps, dlr, prs]
param_names = ['bins', 'l_r', 'noise_base', 'b', 'decay_par', 'r', 'sfn', 'div',
               'timesteps_reach_shorter', 'timesteps_reach_longer', 'timestep_bottle_appearance', 'timestep_stim',
               'len_reps', 'dlr', 'prs']

# Check if any parameters are lists for grid search
if any(isinstance(param, list) for param in param_lists):
    # Grid search mode
    list_params = []
    list_param_names = []
    for i, param in enumerate(param_lists):
        if isinstance(param, list):
            list_params.append(param)
            list_param_names.append(param_names[i])
    
    print(f"Grid search detected for parameters: {list_param_names}")
    param_combinations = list(product(*list_params))
    print(f"Total combinations to test: {len(param_combinations)}")
else:
    # Single parameter set mode
    print("Single parameter set mode")
    param_combinations = [None]  # Single iteration

for combo_idx, combo in enumerate(param_combinations):
    # Set current parameter values
    if combo is not None:
        # Grid search: update parameters with current combination
        current_params = dict(zip(list_param_names, combo))
        print(f"Running combination {combo_idx + 1}/{len(param_combinations)}: {current_params}")
        
        bins_curr = current_params.get('bins', bins)
        l_r_curr = current_params.get('l_r', l_r)
        noise_base_curr = current_params.get('noise_base', noise_base)
        b_curr = current_params.get('b', b)
        decay_par_curr = current_params.get('decay_par', decay_par)
        r_curr = current_params.get('r', res)
        timesteps_reach_shorter_curr = current_params.get('timesteps_reach_shorter', timesteps_reach_shorter)
        timesteps_reach_longer_curr = current_params.get('timesteps_reach_longer', timesteps_reach_longer)
        timestep_bottle_appearance_curr = current_params.get('timestep_bottle_appearance', timestep_bottle_appearance)
        timestep_stim_curr = current_params.get('timestep_stim', timestep_stim)
        len_reps_curr = current_params.get('len_reps', len_reps)
        sfn_curr = current_params.get('sfn', sfn)
        div_curr = current_params.get('div', div)
        dlr_curr = current_params.get('dlr', dlr)
        prs_curr = current_params.get('prs', prs)
    else:
        # Single parameter set: use original values
        print("Running single parameter configuration")
        bins_curr, l_r_curr, noise_base_curr = bins, l_r, noise_base
        b_curr = b
        decay_par_curr, r_curr = decay_par, res
        timesteps_reach_shorter_curr, timesteps_reach_longer_curr = timesteps_reach_shorter, timesteps_reach_longer
        timestep_bottle_appearance_curr, timestep_stim_curr = timestep_bottle_appearance, timestep_stim
        len_reps_curr = len_reps
        sfn_curr = sfn
        div_curr = div
        dlr_curr = dlr
        prs_curr = prs

    # Update derived variables
    noise_curr = noise_base_curr

    # Create test name (to save results and figures)
    test_curr = utilities.get_file_name(test, dlr_curr, prs_curr, div_curr, r_curr,
                                        decay_par_curr, b_curr, bins_curr, l_r_curr,
                                        sfn_curr, noise_curr, timesteps_reach_shorter_curr,
                                        timesteps_reach_longer_curr,
                                        timestep_bottle_appearance_curr, timestep_stim_curr,
                                        len_reps_curr, timesteps_transport)

    # Create folders
    figures_folder = os.path.join(folder, test_curr, "")
    os.makedirs(figures_folder, exist_ok=True)

    print("figures_folder: ", figures_folder)

    # Run the model
    RTs, trial_datasets, entropies_all = model_core.run_trials(
        l_r=l_r_curr,
        noise=noise_curr,
        num_trials=len_reps_curr,
        bins=bins_curr,
        b_entropies=b_curr,
        timesteps_reach_shorter=timesteps_reach_shorter_curr,
        timesteps_reach_longer=timesteps_reach_longer_curr,
        decay_par=decay_par_curr,
        timestep_bottle_appearance=timestep_bottle_appearance_curr,
        timestep_stim=timestep_stim_curr,
        res=r_curr,
        mod=mod,
        sfn=sfn_curr,
        div=div_curr,
        dlr=dlr_curr,
        prs=prs_curr,
        figures_folder=figures_folder,
        idxes_plot=idxes_plot,
        timesteps_transport=timesteps_transport
    )

    # Save the results
    save_data_folder = "Exp-Data/" #"Experiments-Data/"
    os.makedirs(save_data_folder, exist_ok=True)
    # Uncompressed data, if this is required
    if trial_datasets.shape[0] > 8 and save_uncompressed:
        filename_data_1 = os.path.join(save_data_folder, test_curr + "_all.npz")
        np.savez(filename_data_1, rt_data=RTs, res_data=trial_datasets, entropies=entropies_all)
    # first condense the data, if necessary
    if trial_datasets.shape[0] > 8:
            trial_datasets = utilities.get_means_datasets(trial_datasets)
    if entropies_all.shape[0] > 8:
            entropies_all = utilities.get_means_entropies(entropies_all)
    filename_data = os.path.join(save_data_folder, test_curr + ".npz")
    np.savez(filename_data, rt_data=RTs, res_data=trial_datasets, entropies=entropies_all)
    if extra_trial_plots:
        from plotting import plot_focus_twos
        fig = plot_focus_twos(trial_datasets, font_size=8)
        fig.savefig(figures_folder + "plot_focus_twos.png", dpi=300)

    RTs = RTs[RTs[:,0] != 0]
    RTs = RTs[~np.isnan(RTs[:,0])]

    is_congr = np.array([model_core.is_congruent(trial) for trial in RTs[:,1:]])
    congr_upright = (RTs[:,1] == UPRIGHT) & is_congr
    congr_upsidedown = (RTs[:,1] == UPSIDE_DOWN) & is_congr
    incongr_upright = (RTs[:,1] == UPRIGHT) & ~is_congr
    incongr_upsidedown = (RTs[:,1] == UPSIDE_DOWN) & ~is_congr
    print("Mean RTs for congruent and incongruent trials: ", np.mean(RTs[:,0][is_congr]), np.mean(RTs[:,0][~is_congr]))
    np.savetxt(figures_folder + "RTs.csv", RTs, delimiter=",")
    with open(figures_folder + "RTs.txt", "w") as f:
        f.write("Mean RTs per bottle orientation: " + str(np.mean(RTs[:,0][RTs[:,1] == UPRIGHT])) + ", " + str(np.mean(RTs[:,0][RTs[:,1] == UPSIDE_DOWN])) + "\n")
        f.write("Mean RTs per stimulated finger: " + str(np.mean(RTs[:,0][RTs[:,2] == THUMB])) + ", " + str(np.mean(RTs[:,0][RTs[:,2] == INDEX])) + "\n")
        f.write("Mean RTs per distractor side: " + str(np.mean(RTs[:,0][RTs[:,3] == LEFT])) + ", " + str(np.mean(RTs[:,0][RTs[:,3] == RIGHT])) + "\n")
        f.write("Mean RTs for congruent and incongruent trials: " + str(np.mean(RTs[:,0][is_congr])) + ", " + str(np.mean(RTs[:,0][~is_congr])) + "\n")
        f.write("Mean RTs for congruent upright and upside-down trials: " + str(np.mean(RTs[:,0][congr_upright])) \
                + ", " + str(np.mean(RTs[:,0][congr_upsidedown])) + "\n")
        f.write("Mean RTs for incongruent upright and upside-down trials: " + str(np.mean(RTs[:,0][incongr_upright])) \
                + ", " + str(np.mean(RTs[:,0][incongr_upsidedown])) + "\n")
        acce = np.mean(RTs[:, 0][~is_congr]) - np.mean(RTs[:, 0][is_congr])
        f.write(f"Overall aCCE (mean incongruent RT minus mean congruent RT): {acce}\n")

    # plot for these RT data, for congruent and incongruent with upright and upside-down bottle orientation
    mean_rt_congruent = np.mean(RTs[:,0][is_congr])
    mean_rt_incongruent = np.mean(RTs[:,0][~is_congr])
    mean_rt_congruent_upright = np.mean(RTs[:,0][congr_upright])
    mean_rt_congruent_upsidedown = np.mean(RTs[:,0][congr_upsidedown])
    mean_rt_incongruent_upright = np.mean(RTs[:,0][incongr_upright])
    mean_rt_incongruent_upsidedown = np.mean(RTs[:,0][incongr_upsidedown])

    std_congruent_upright = np.std(RTs[:,0][congr_upright])
    std_congruent_upsidedown = np.std(RTs[:,0][congr_upsidedown])
    std_incongruent_upright = np.std(RTs[:,0][incongr_upright])
    std_incongruent_upsidedown = np.std(RTs[:,0][incongr_upsidedown])

    plt.figure(figsize=(4.5,3), tight_layout=True)

    plt.errorbar([0.15,0.85], [mean_rt_congruent_upright, mean_rt_incongruent_upright],
                yerr=[std_congruent_upright,std_incongruent_upright], color="green", label="upright", fmt="d-")
    plt.errorbar([0.15,0.85], [mean_rt_congruent_upsidedown, mean_rt_incongruent_upsidedown],
                yerr=[std_congruent_upsidedown,std_incongruent_upsidedown], color="red", label="upside-down", fmt="d-")
    plt.xticks([0.15,0.85], ["congruent", "incongruent"])
    plt.legend(title="Bottle orientation")
    plt.xlim(0,1)
    plt.ylabel("RTs")

    plt.savefig(figures_folder + "RTs_plot_1.png")
    plt.close()

    # simpler plot with only the overall RT values for congruent and incongruent trials, with error bars
    plt.figure(figsize=(4.5,3), tight_layout=True)
    plt.errorbar([0.15,0.85], [mean_rt_congruent, mean_rt_incongruent],
                yerr=[np.std(RTs[:,0][is_congr]),np.std(RTs[:,0][~is_congr])], color="black", fmt="d-")
    plt.xticks([0.15,0.85], ["congruent", "incongruent"])
    plt.xlim(0,1)
    #plt.ylim(85,115)
    plt.ylabel("Simulated RTs")
    plt.savefig(figures_folder + "RTs_plot2.png")
    plt.close()



