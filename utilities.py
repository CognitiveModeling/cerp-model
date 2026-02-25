
# Some utility functions, for the Shiny app and other analyses

import numpy as np
import pandas as pd

# constants

OFF = 0 #
LEFT = 1
RIGHT = 2 #
THUMB = 1
INDEX = 2
UPRIGHT = 1
UPSIDE_DOWN = -1

timesteps_transport = 100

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

def get_rt_df_(RTs):
    is_congr = np.array([is_congruent(trial) for trial in RTs[:,1:]])
    # congruent and incongruent trials, etc.
    congruent_upright_rts = RTs[:,0][is_congr & (RTs[:,1] == UPRIGHT)]
    incongruent_upright_rts = RTs[:,0][~is_congr & (RTs[:,1] == UPRIGHT)]
    congruent_upside_down_rts = RTs[:,0][is_congr & (RTs[:,1] == UPSIDE_DOWN)]
    incongruent_upside_down_rts = RTs[:,0][~is_congr & (RTs[:,1] == UPSIDE_DOWN)]
    rts_table = pd.DataFrame({
            "Condition": ["Congruent Upright"] * len(congruent_upright_rts) + ["Incongruent Upright"] * len(incongruent_upright_rts) +
                         ["Congruent Upside-Down"] * len(congruent_upside_down_rts) + ["Incongruent Upside-Down"] * len(incongruent_upside_down_rts),
            "RT": np.concatenate([congruent_upright_rts, incongruent_upright_rts, congruent_upside_down_rts, incongruent_upside_down_rts])
    })
    return rts_table


# with more trials, get the mean first
def get_means_datasets(trial_datasets):
    # get the means of the datasets
    datasets = np.zeros((8, trial_datasets.shape[1], trial_datasets.shape[2]))
    # (how many trials runs?)
    num_runs = trial_datasets.shape[0] // 8

    for i in range(2):
        for j in range(2):
            for k in range(2):
                tr = [i * 4 + j * 2 + k + r*8 for r in range(num_runs)] #(?)
                trial_data_ = trial_datasets[tr,:,:]
                trial_data = np.mean(trial_data_, axis=0)
                # actually get the mean value of the responses
                response_starts = [np.where(trial_data_[tri,:,10] != 0)[0] for tri in range(len(trial_data_))]
                response_starts = [resp_starts for resp_starts in response_starts if resp_starts.size != 0]
                response_starts = [responses[0] for responses in response_starts]
                resp = np.mean(response_starts)
                # set that to the response column in the trial data
                trial_data[:,10] = 0 
                try:
                    trial_data[int(np.round(resp)),10] = 1 
                except:
                    trial_data[0,10] = 1

                # save
                datasets[i*4+j*2+k,:,:] = trial_data

    return datasets

# the means of entropies as well
def get_means_entropies(entropies):
    # get the means of the datasets
    datasets = np.zeros((8, entropies.shape[1], entropies.shape[2], entropies.shape[3]))
    # (how many trials runs?)
    num_runs = entropies.shape[0] // 8

    for i in range(2):
        for j in range(2):
            for k in range(2):
                tr = [i * 4 + j * 2 + k + r*8 for r in range(num_runs)] #(?)
                trial_data_ = entropies[tr,:,:,:]
                trial_data = np.mean(trial_data_, axis=0)
                datasets[i*4+j*2+k,:,:,:] = trial_data

    return datasets


# also get the means of several already aggregated trials
def get_means_further_trials(trial_datasets):
    dataset = np.zeros((8, trial_datasets.shape[1], trial_datasets.shape[2]))
    trial_data = np.mean(trial_datasets, axis=0)
    # means of the response starts
    response_starts = [np.where(trial_datasets[tri,:,10] != 0)[0] for tri in range(len(trial_datasets))]
    response_starts = [resp_starts for resp_starts in response_starts if resp_starts.size != 0] 
    response_starts = [responses[0] for responses in response_starts]
    resp = np.mean(response_starts)
    # set that to the response column in the trial data
    trial_data[:,10] = 0
    try:
        trial_data[int(np.round(resp)),10] = 1
    except:
        trial_data[0,10] = 1
    return trial_data

# getting the filename to use given parameters for configurations
def get_file_name(test, dlr_curr, prs_curr, div_curr, r_curr, decay_par_curr, b_curr, epb_curr,
                    bins_curr, l_r_curr, no_transition_probs_curr, sfn_curr, noise_curr,
                    timesteps_reach_shorter_curr, timesteps_reach_longer_curr, timestep_bottle_appearance_curr,
                    timestep_stim_curr, len_reps_curr
):
    test_curr = test
    test_curr += f"dlr{dlr_curr}_"
    test_curr += (f"prs{prs_curr}_" if prs_curr != 'noprs' else f"noprs_")
    test_curr += f"div_{div_curr}_r_{r_curr}_decay{decay_par_curr}_b{b_curr}_epb{epb_curr}_{bins_curr}bins_t_" + \
        f"lr_{str(l_r_curr)}_ntp_{str(no_transition_probs_curr)}_sfn_{str(sfn_curr)}_"
    if not isinstance(noise_curr, list):
        test_curr += f"nb_{str(noise_curr)}_"
    else:
        test_curr += f"nb_{str(noise_curr[0])}_"
    if isinstance(noise_curr, list):
        if noise_curr[1] is not None:
            test_curr += f"r_{str(noise_curr[1])}_"
        if noise_curr[2] is not None:
            test_curr += f"uni_{str(noise_curr[2])}_"
    if timesteps_reach_shorter_curr != 100 or timesteps_reach_longer_curr != 120:
        test_curr += f"t_reach_{timesteps_reach_shorter_curr}_{timesteps_reach_longer_curr}_"
    test_curr += f"t_bottle_{timestep_bottle_appearance_curr}_stim_{timestep_stim_curr}"
    if len_reps_curr != 100:
        test_curr += f"_reps_{len_reps_curr}"
    return test_curr



