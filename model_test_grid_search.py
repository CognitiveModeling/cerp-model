
# A grid search to run the acce model with given parameters

import numpy as np
import scipy.stats as stats
import random
import matplotlib.pyplot as plt
import os
from pathlib import Path

import utilities
import model_core_new as model_core
import model_core_ablations as model_core
from itertools import product


# constants and functions from before
OFF = 0 
LEFT = 1
RIGHT = 2
THUMB = 1
INDEX = 2 
UPRIGHT = 1
UPSIDE_DOWN = -1

def is_congruent(trial):
    if trial[0] == UPRIGHT:
        if trial[1] == THUMB:
            return trial[2] == LEFT
        else:
            return trial[2] == RIGHT
    else: # bottle is upside down -> underhand grip
        if trial[1] == THUMB:
            return trial[2] == RIGHT
        else:
            return trial[2] == LEFT


# plot trial progression, focus and inferred events, for each trial (of eight combinations)
def plot_progress_focus_efe_(trial_data,
                            bottle_orient_now, stimulation_now, distractor_now,
                            show=True, save=True, timestep_bottle_appearance=10, timesteps_reach=100,
                            timestep_stim=20, figures_folder="Experiments/", f_add = ""):

    # base/progression plot
    if not timesteps_reach or timesteps_reach is None:
        timesteps_reach = int(trial_data[0,5])
    # cut the data to the relevant timesteps
    trial_data = trial_data[:(int(timesteps_reach)+timesteps_transport),:]
    # other data points
    x = trial_data[:,12] # position/distance
    orient = trial_data[:,11] # orientation
    if not timestep_bottle_appearance or timestep_bottle_appearance is None:
        timestep_bottle_appearance = int(trial_data[0,3])
    if not timestep_stim or timestep_stim is None:
        timestep_stim = int(trial_data[0,4])
    if trial_data[timestep_stim,1] == THUMB:
        if trial_data[timestep_stim,2] == LEFT:
            color = 'yellow'
        else:
            color = 'orange'
    else:
        if trial_data[timestep_stim,2] == LEFT:
            color = 'red'
        else:
            color = 'purple'

    fig, ax = plt.subplots()
    ax.plot(x, color="black", label="Position/Distance")
    ax.plot(orient, color="lightblue", linestyle="solid", label="Orientation")
    ax.axvline(timestep_bottle_appearance, 0, 1, color='green',
               linestyle='dashed' if trial_data[timestep_bottle_appearance,0] == UPRIGHT else 'dotted',
               label="Bottle Appearance")
    ax.axvline(timestep_stim, color=color, linestyle='dashed', label="Stimulation/Distractor")
    try:
        plt.axvline(np.where(trial_data[:,10] != 0)[0][0], color='purple', label="Response") # response
    except:
        pass
    ax.plot(trial_data[:,6:8], color='grey', linestyle='dashed', label="Response density") # P_S
    ax.plot(trial_data[:,8:10], color='grey', linestyle='dotted', label="Response-side density") # P_R
    ax.set_xlabel("Timestep")
    ax.axvline(timesteps_reach, color='grey', alpha=0.5, label="Object contact")
    #ax.legend()

    # # title/labels etc: bottle orientation, stimulation, distractor
    str_bottle = "upright" if bottle_orient_now == UPRIGHT else "upside-down"
    str_stim = "thumb" if stimulation_now == THUMB else "index"
    str_distr = "left" if distractor_now == LEFT else "right"
    trial_str = [bottle_orient_now, stimulation_now, distractor_now]
    plt.title("Bottle: " + str_bottle + ", Stimulation: " + str_stim + ", Distractor: " + str_distr, color="green" if is_congruent(trial_str) else "red")

    if save:
        plt.savefig(figures_folder + "trial_plot_" + f_add + str(bottle_orient_now) + "_" + str(stimulation_now) + "_" + str(distractor_now) + ".png")
    if show:
        plt.show()
    else:
        plt.close()


    # plot for the inferred event
    timesteps_reach = trial_data[0,5]
    fig, ax = plt.subplots()
    ax.plot(trial_data[:(int(timesteps_reach)+timesteps_transport),18], label="inferred event", color="black") 
    ax.axhline(0, color="lightblue", linestyle="dotted")
    ax.axhline(1, color="blue", linestyle="dotted")
    ax.axhline(2, color="orange", linestyle="dotted")
    ax.axhline(3, color="green", linestyle="dotted")
    ax.axhline(4, color="purple", linestyle="dotted")
    ax.set_xlabel("Timestep")
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_yticklabels(["idle", "reach", "grasp", "transport", "put-down"], rotation=45)
    ax.axvline(timesteps_reach, color='grey', alpha=0.5)
    plt.title("Bottle: " + str_bottle + ", Stimulation: " + str_stim + ", Distractor: " + str_distr, color="green" if is_congruent(trial_str) else "red")
    if save:
        plt.savefig(figures_folder + "inferred_event_plot_" + f_add + str(bottle_orient_now) + "_" + str(stimulation_now) + "_" + str(distractor_now) + ".png")
    if show:
        plt.show()
    else:
        plt.close()


    # # Plot the focus
    timesteps_reach = trial_data[0,5]
    F = trial_data[:(int(timesteps_reach)+timesteps_transport),19:24]

    fig, ax = plt.subplots()
    ax.plot(F[:,1], label="F[1] (reach)")
    ax.plot(F[:,2], label="F[2] (grasp)")
    ax.plot(F[:,3], label="F[3] (transp.)")
    ax.plot(F[:,4], label="F[4] (put-d.)")
    ax.plot(F[:,0], label="F[0] (idle)")
    ax.legend()
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Focus value")
    ax.axvline(timesteps_reach, color='grey', alpha=0.5)
    plt.title("Bottle: " + str_bottle + ", Stimulation: " + str_stim + ", Distractor: " + str_distr, color="green" if is_congruent(trial_str) else "red")
    if save:
        plt.savefig(figures_folder + "focus_plot_" + f_add + str(bottle_orient_now) + "_" + str(stimulation_now) + "_" + str(distractor_now) + ".png")
    if show:
        plt.show()
    else:
        plt.close()




folder = "Experiments-Results-gridsearch/"

mod = None

test = "t_71_t3_all_"
if mod is not None:
    test += mod + "_"

extra_trial_plots = True # plots with the mean of the trial datasets for each configuration

bins = 100 # number of bins for the binned distributions
l_r = 0.05 # learning rate
noise_base = 0.1 # noise (on observation, all hand dimensions)
no_transition_probs = 0.9 # no-transition prior for transition matrix

b = 1.0 # softmax base parameter (for entropies in determining the focus weights)
epb = 0.1 # softmax base parameter for determining inferred event (HMM)
decay_par = 0.1 # decay parameter (for all distributions)

len_reps = 10 # number of trials to run (for each configuration)
e_tr = 0.0001 # epsilon, for transition matrix (to avoid zero probabilities)
res = 1 # resource budget

# timesteps for bottle appearance and stimulation
timestep_bottle_appearance = 0
timestep_stim = 20
# timesteps for reaching and transport - longer for reach to upside-down bottle (by default)
timesteps_transport = 100 
timesteps_reach_shorter = 100
timesteps_reach_longer = 120
timesteps = max(timesteps_reach_shorter, timesteps_reach_longer) + timesteps_transport
timesteps_base = timesteps

noise = noise_base
# noise: extra on just trajectory, either random normal or in only one direction
extra_noise_random, extra_noise_uni = None, None
#extra_noise =  None # 
extra_noise = [extra_noise_random, extra_noise_uni] if extra_noise_random is not None or extra_noise_uni is not None else None

# A grid search - if one or some of these parameters are lists
param_lists = [bins, l_r, noise_base, extra_noise_random, extra_noise_uni, no_transition_probs, b, epb, decay_par, e_tr, res,
               timesteps_reach_shorter, timesteps_reach_longer, timestep_bottle_appearance, timestep_stim, len_reps]
param_names = ['bins', 'l_r', 'noise_base', 'extra_noise_random', 'extra_noise_uni', 'no_transition_probs', 'b', 'epb', 'decay_par', 'e_tr', 'r',
               'timesteps_reach_shorter', 'timesteps_reach_longer', 'timestep_bottle_appearance', 'timestep_stim', 'len_reps']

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
        extra_noise_random_curr = current_params.get('extra_noise_random', extra_noise_random)
        extra_noise_uni_curr = current_params.get('extra_noise_uni', extra_noise_uni)
        no_transition_probs_curr = current_params.get('no_transition_probs', no_transition_probs)
        b_curr = current_params.get('b', b)
        epb_curr = current_params.get('epb', epb)
        decay_par_curr = current_params.get('decay_par', decay_par)
        e_tr_curr = current_params.get('e_tr', e_tr)
        r_curr = current_params.get('r', res)
        timesteps_reach_shorter_curr = current_params.get('timesteps_reach_shorter', timesteps_reach_shorter)
        timesteps_reach_longer_curr = current_params.get('timesteps_reach_longer', timesteps_reach_longer)
        timestep_bottle_appearance_curr = current_params.get('timestep_bottle_appearance', timestep_bottle_appearance)
        timestep_stim_curr = current_params.get('timestep_stim', timestep_stim)
        len_reps_curr = current_params.get('len_reps', len_reps)
    else:
        # Single parameter set: use original values
        print("Running single parameter configuration")
        bins_curr, l_r_curr, noise_base_curr = bins, l_r, noise_base
        extra_noise_random_curr, extra_noise_uni_curr = extra_noise_random, extra_noise_uni
        no_transition_probs_curr, b_curr, epb_curr = no_transition_probs, b, epb
        decay_par_curr, e_tr_curr, r_curr = decay_par, e_tr, res
        timesteps_reach_shorter_curr, timesteps_reach_longer_curr = timesteps_reach_shorter, timesteps_reach_longer
        timestep_bottle_appearance_curr, timestep_stim_curr = timestep_bottle_appearance, timestep_stim
        len_reps_curr = len_reps

    # Update derived variables
    noise_curr = noise_base_curr
    extra_noise_curr = [extra_noise_random_curr, extra_noise_uni_curr] if extra_noise_random_curr is not None or extra_noise_uni_curr is not None else None

    # Create test name (to save results and figures)
    test_curr = test
    test_curr += f"_e_{e_tr_curr}_r_{r_curr}_decay{decay_par_curr}_b{b_curr}_epb{epb_curr}_{bins_curr}bins_t_lr_{str(l_r_curr)}_ntp_{str(no_transition_probs_curr)}_"
    if not isinstance(noise_curr, list):
        test_curr += f"nb_{str(noise_curr)}_"
    else:
        test_curr += f"nb_{str(noise_curr[0])}_"
    if extra_noise_curr is not None:
        if isinstance(extra_noise_curr, list):
            if extra_noise_curr[0] is not None:
                test_curr += f"r_{str(extra_noise_curr[0])}_"
            if extra_noise_curr[1] is not None:
                test_curr += f"uni_{str(extra_noise_curr[1])}_"
        else:
            test_curr += f"extra_{str(extra_noise_curr)}_"
    elif isinstance(noise_curr, list):
        if noise_curr[1] is not None:
            test_curr += f"r_{str(noise_curr[1])}_"
        if noise_curr[2] is not None:
            test_curr += f"uni_{str(noise_curr[2])}_"
    if timesteps_reach_shorter_curr != 100 or timesteps_reach_longer_curr != 120:
        test_curr += f"t_reach_{timesteps_reach_shorter_curr}_{timesteps_reach_longer_curr}_"
    test_curr += f"t_bottle_{timestep_bottle_appearance_curr}_stim_{timestep_stim_curr}"
    if len_reps_curr != 100:
        test_curr += f"_reps_{len_reps_curr}"


   # Create folders
    figures_folder = folder + test_curr + "/"
    script_folder = Path(folder) / test_curr
    if not os.path.exists(figures_folder):
        os.makedirs(figures_folder)

    # Run the model
    try:
        RTs, trial_datasets, entropies_all = model_core.run_trials(
            l_r=l_r_curr,
            noise=noise_curr,
            extra_noise=extra_noise_curr,
            no_transition_probs=no_transition_probs_curr,
            num_trials=len_reps_curr,
            bins=bins_curr,
            b_entropies=b_curr,
            b_emprobs= epb_curr,
            timesteps_reach_shorter=timesteps_reach_shorter_curr,
            timesteps_reach_longer=timesteps_reach_longer_curr,
            decay_par=decay_par_curr,
            timestep_bottle_appearance=timestep_bottle_appearance_curr,
            timestep_stim=timestep_stim_curr,
            res=r_curr,
            e_tr=e_tr_curr,
            mod=mod
        )
    except:
        RTs, trial_datasets, entropies_all = model_core.run_trials(
            l_r=l_r_curr,
            noise=noise_curr,
            extra_noise=extra_noise_curr,
            no_transition_probs=no_transition_probs_curr,
            num_trials=len_reps_curr,
            bins=bins_curr,
            b_entropies=b_curr,
            b_emprobs= epb_curr,
            timesteps_reach_shorter=timesteps_reach_shorter_curr,
            timesteps_reach_longer=timesteps_reach_longer_curr,
            decay_par=decay_par_curr,
            timestep_bottle_appearance=timestep_bottle_appearance_curr,
            timestep_stim=timestep_stim_curr,
            res=r_curr,
            e_tr=e_tr_curr
        )

    # Plot means of trial-datasets with same configuration
    if extra_trial_plots:
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    tr = [i * 4 + j * 2 + k + r*8 for r in range(len_reps_curr)]
                    trial_data_ = trial_datasets[tr,:,:]
                    if i == 0:
                        trial_data_ = trial_data_[:,:(timesteps_reach_shorter_curr+timesteps_transport),:]
                    trial_data = np.mean(trial_data_, axis=0)
                    bottle_orient = UPRIGHT if i == 0 else UPSIDE_DOWN
                    stim = THUMB if j == 0 else INDEX
                    distr = LEFT if k == 0 else RIGHT
                    response_starts = [np.where(trial_data_[tri,:,10] != 0)[0] for tri in range(len_reps_curr)]
                    response_starts = [resp_starts for resp_starts in response_starts if resp_starts.size != 0]
                    response_starts = [responses[0] for responses in response_starts]
                    resp = np.mean(response_starts)
                    trial_data[:,10] = 0
                    try:
                        trial_data[int(np.round(resp)),10] = 1 
                    except:
                        trial_data[0,10] = 1
                    plot_progress_focus_efe_(trial_data, bottle_orient, stim, distr, show=False, save=True, f_add="mean_",
                                            figures_folder=figures_folder,
                                            timestep_bottle_appearance=timestep_bottle_appearance_curr, timestep_stim=timestep_stim_curr,
                                            timesteps_reach=timesteps_reach_shorter_curr if i == 0 else timesteps_reach_longer_curr)

    # Save the results
    # first condense the data, if necessary
    if trial_datasets.shape[0] > 8:
            trial_datasets = utilities.get_means_datasets(trial_datasets)
    if entropies_all.shape[0] > 8:
            entropies_all = utilities.get_means_entropies(entropies_all)
    save_data_folder = "Experiments-Data/"
    filename_data = save_data_folder + test_curr + ".npz"
    np.savez(filename_data, rt_data=RTs, res_data=trial_datasets, entropies=entropies_all)

    # response times, over trials
    for i in range(2):
        for j in range(2):
            for k in range(2):
                str_bottle = "upright" if i == 0 else "upside-down"
                str_stim = "thumb" if j == 0 else "index"
                str_distr = "left" if k == 0 else "right"
                rts = np.zeros(len_reps)
                for r in range(len_reps):
                    rts[r] = RTs[r*8+ i*4 + j*2 + k,0] 
                rts = rts[rts != 0]

    RTs = RTs[RTs[:,0] != 0]
    RTs = RTs[~np.isnan(RTs[:,0])]

    is_congr = np.array([is_congruent(trial) for trial in RTs[:,1:]])
    print("Mean RTs for congruent and incongruent trials: ", np.mean(RTs[:,0][is_congr]), np.mean(RTs[:,0][~is_congr]))
    np.savetxt(figures_folder + "RTs.csv", RTs, delimiter=",")
    f = open(figures_folder + "RTs.txt", "w")
    f.write("Mean RTs per bottle orientation: " + str(np.mean(RTs[:,0][RTs[:,1] == UPRIGHT])) + ", " + str(np.mean(RTs[:,0][RTs[:,1] == UPSIDE_DOWN])) + "\n")
    f.write("Mean RTs per stimulated finger: " + str(np.mean(RTs[:,0][RTs[:,2] == THUMB])) + ", " + str(np.mean(RTs[:,0][RTs[:,2] == INDEX])) + "\n")
    f.write("Mean RTs per distractor side: " + str(np.mean(RTs[:,0][RTs[:,3] == LEFT])) + ", " + str(np.mean(RTs[:,0][RTs[:,3] == RIGHT])) + "\n")
    f.write("Mean RTs for congruent and incongruent trials: " + str(np.mean(RTs[:,0][is_congr])) + ", " + str(np.mean(RTs[:,0][~is_congr])) + "\n")
    f.write("Mean RTs for congruent upright and upside-down trials: " + str(np.mean(RTs[:,0][[(RTs[:,1] == UPRIGHT)[i] and is_congr[i] for i in range(len(RTs))]])) \
            + ", " + str(np.mean(RTs[:,0][[(RTs[:,1] == UPSIDE_DOWN)[i] and is_congr[i] for i in range(len(RTs))]])) + "\n")
    f.write("Mean RTs for incongruent upright and upside-down trials: " + str(np.mean(RTs[:,0][[(RTs[:,1] == UPRIGHT)[i] and ~is_congr[i] for i in range(len(RTs))]])) \
            + ", " + str(np.mean(RTs[:,0][[(RTs[:,1] == UPSIDE_DOWN)[i] and ~is_congr[i] for i in range(len(RTs))]])) + "\n")
    f.write("Overall mean RT difference for congruent and incongruent trials (acce?): " + str(np.mean(RTs[:,0][is_congr]) - np.mean(RTs[:,0][~is_congr])) + "\n")
    f.close()

    # plot for these RT data, for congruent and incongruent with upright and upside-down bottle orientation
    mean_rt_upright = np.mean(RTs[:,0][RTs[:,1] == UPRIGHT])
    mean_rt_upsidedown = np.mean(RTs[:,0][RTs[:,1] == UPSIDE_DOWN])
    mean_rt_congruent = np.mean(RTs[:,0][is_congr])
    mean_rt_incongruent = np.mean(RTs[:,0][~is_congr])
    mean_rt_congruent_upright = np.mean(RTs[:,0][[(RTs[:,1] == UPRIGHT)[i] and is_congr[i] for i in range(len(RTs))]])
    mean_rt_congruent_upsidedown = np.mean(RTs[:,0][[(RTs[:,1] == UPSIDE_DOWN)[i] and is_congr[i] for i in range(len(RTs))]])
    mean_rt_incongruent_upright = np.mean(RTs[:,0][[(RTs[:,1] == UPRIGHT)[i] and ~is_congr[i] for i in range(len(RTs))]])
    mean_rt_incongruent_upsidedown = np.mean(RTs[:,0][[(RTs[:,1] == UPSIDE_DOWN)[i] and ~is_congr[i] for i in range(len(RTs))]])

    std_congruent_upright = np.std(RTs[:,0][[(RTs[:,1] == UPRIGHT)[i] and is_congr[i] for i in range(len(RTs))]])
    std_congruent_upsidedown = np.std(RTs[:,0][[(RTs[:,1] == UPSIDE_DOWN)[i] and is_congr[i] for i in range(len(RTs))]])
    std_incongruent_upright = np.std(RTs[:,0][[(RTs[:,1] == UPRIGHT)[i] and ~is_congr[i] for i in range(len(RTs))]])
    std_incongruent_upsidedown = np.std(RTs[:,0][[(RTs[:,1] == UPSIDE_DOWN)[i] and ~is_congr[i] for i in range(len(RTs))]])

    fig, ax = plt.subplots(figsize=(4.5,3), tight_layout=True)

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
    fig, ax = plt.subplots(figsize=(4.5,3), tight_layout=True)
    plt.errorbar([0.15,0.85], [mean_rt_congruent, mean_rt_incongruent],
                yerr=[np.std(RTs[:,0][is_congr]),np.std(RTs[:,0][~is_congr])], color="black", fmt="d-")
    plt.xticks([0.15,0.85], ["congruent", "incongruent"])
    plt.xlim(0,1)
    #plt.ylim(85,115)
    plt.ylabel("Simulated RTs")
    plt.savefig(figures_folder + "RTs_plot2.png")
    plt.close()



