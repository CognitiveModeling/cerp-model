import numpy as np
import os

import model_core_fwd_new_4 as model_core
from utilities import is_congruent


# New function: Run acce over time calculations, or load data, and save it if necessary (?)
def run_rts_over_time(testfolder, folder="Exp-Data/"):

    res_folder = folder + "RTs_sequence/"
    # ensure folder exists
    if not os.path.exists(res_folder):
        os.makedirs(res_folder, exist_ok=True)

    res_file_name_base = res_folder + testfolder + "_RTs_seq"
    res_file_name_compr = res_file_name_base + "_c.csv"
    res_file_name_uncompr = res_file_name_base + "_all.csv"

    if os.path.exists(res_file_name_uncompr):
        RTs_seq = np.loadtxt(res_file_name_uncompr, delimiter="\t")
        t_stim_to_run = range(RTs_seq.shape[0])
        print("Loaded existing RTs_seq data (uncompressed)")
        compressed = False
    elif os.path.exists(res_file_name_compr):
        RTs_seq = np.loadtxt(res_file_name_compr, delimiter="\t")
        t_stim_to_run = range(RTs_seq.shape[0])
        print("Loaded existing RTs_seq data (compressed)")
        compressed = True
    else:

        t_stim_to_run = range(100) #(?)
        RTs_seq = np.zeros((len(t_stim_to_run), 17))
        # Load data from the model
        filename_uncompressed = folder + testfolder + "_all.npz"
        try:
            all_data = np.load(filename_uncompressed, allow_pickle=True)
            compressed = False
        except:
            all_data = np.load(folder + testfolder + ".npz", allow_pickle=True)
            compressed = True
        trial_datasets = all_data["res_data"]
        if len(trial_datasets) == 8:
            compressed = False # For now: rep 1 means it's always uncompressed

        RTs_seq_all = np.zeros((len(t_stim_to_run), len(trial_datasets)))


        orig_rt_data = all_data["rt_data"]
        compressed_data = len(trial_datasets) < len(orig_rt_data)
        if compressed_data:
            orig_rt_data = orig_rt_data[0:8,:]
        is_congr = [is_congruent(trial) for trial in orig_rt_data[:,1:]]
        is_upright = orig_rt_data[:,1] == model_core.UPRIGHT
        is_thumb = orig_rt_data[:,2] == model_core.THUMB
        is_left = orig_rt_data[:,3] == model_core.LEFT
        is_congr_idxes = [i for i in range(len(is_congr)) if is_congr[i] == True]
        is_incongr_idxes =  [i for i in range(len(is_congr)) if is_congr[i] == False]
        is_upright_idxes = [i for i in range(len(is_upright)) if is_upright[i] == True]
        is_updown_idxes = [i for i in range(len(is_upright)) if is_upright[i] == False]
        is_upr_congr_idxes = [i for i in range(len(is_upright)) if (is_upright[i] == True and is_congr[i] == True)]
        is_upr_incongr_idxes = [i for i in range(len(is_upright)) if (is_upright[i] == True and is_congr[i] == False)]
        is_updown_congr_idxes = [i for i in range(len(is_upright)) if (is_upright[i] == False and is_congr[i] == True)]
        is_updown_incongr_idxes = [i for i in range(len(is_upright)) if (is_upright[i] == False and is_congr[i] == False)]


        for timestep_stim in t_stim_to_run:

            for trial_idx in range(len(trial_datasets)):

                trial_data = trial_datasets[trial_idx,:,:]
                # Focus values?
                F_all = trial_data[:,-5:] # (?)
                t_bottle = int(trial_data[0,3])
                # From starting point, go through timesteps and update response-side and response densities, etc.? ...
                done = False
                t = 0# timestep_stim
                M_grasp = model_core.M_default
                # inititalizing distributions
                P_S = np.array([0.5,0.5])
                P_R = np.array([0.5,0.5])
                distractor = np.array([0,0])
                #stimulation = model_core.OFF # (todo: ?)
                stimulation = model_core.to_one_hot(model_core.OFF)
                t_stim_orig_data = int(trial_data[0,4])
                stimulation_value = trial_data[t_stim_orig_data,1]
                distractor_value = trial_data[t_stim_orig_data,2]
                while not done:
                    if t == t_bottle:
                        bottle = trial_data[t_bottle,0]
                        M_grasp = model_core.M_upsidedown if bottle == model_core.UPSIDE_DOWN else model_core.M_upright
                    if t == timestep_stim:
                        stimulation = model_core.to_one_hot(stimulation_value)
                        distractor = model_core.to_one_hot(distractor_value)
                    # Run through the updates
                    V_in = 0
                    M = [model_core.M_idle, model_core.M_reach, M_grasp, model_core.M_transport, model_core.M_putdown]
                    F = F_all[t]
                    for i in range(len(M)):
                        V_in = V_in + F[i] * M[i] @ distractor
                    T_in = stimulation
                    # integration and update response side/response densities to get reaction time
                    MP = model_core.normalize(model_core.W_vis * V_in + model_core.W_tac * T_in)
                    G_S = np.array(np.mean(MP, axis=0))
                    P_S = P_S + model_core.alpha_lr * G_S
                    P_S = P_S/sum(P_S)
                    G_R = P_S
                    P_R = P_R + model_core.alpha_lr * G_R
                    P_R = P_R/sum(P_R)
                    # if response density crossed the threshold, generate a response
                    if np.max(P_R) >= model_core.threshold:
                        done = True
                        # find if the response is closer to INDEX or THUMB
                        response = np.argmax(P_R)+1 #(+ 1, so it fits with the constants)
                        # store RTs
                        RTs_seq_all[timestep_stim, trial_idx] = t
                    t = t + 1
            # plot for these RT data, for congruent and incongruent with upright and upside-down bottle orientation
            RTs_cur = RTs_seq_all[timestep_stim]
            mean_rt_upright = np.mean(RTs_cur[is_upright_idxes])
            mean_rt_upsidedown = np.mean(RTs_cur[is_updown_idxes])
            mean_rt_congruent = np.mean(RTs_cur[is_congr_idxes])
            mean_rt_incongruent = np.mean(RTs_cur[is_incongr_idxes])

            mean_rt_congruent_upright = np.mean(RTs_cur[is_upr_congr_idxes])
            mean_rt_congruent_upsidedown = np.mean(RTs_cur[is_updown_congr_idxes])
            mean_rt_incongruent_upright = np.mean(RTs_cur[is_upr_incongr_idxes])
            mean_rt_incongruent_upsidedown = np.mean(RTs_cur[is_updown_incongr_idxes])

            std_congruent_upright = np.std(RTs_cur[is_upr_congr_idxes])
            std_congruent_upsidedown = np.std(RTs_cur[is_updown_congr_idxes])
            std_incongruent_upright = np.std(RTs_cur[is_upr_incongr_idxes])
            std_incongruent_upsidedown = np.std(RTs_cur[is_updown_incongr_idxes])
            #
            std_congruent = np.std(RTs_cur[is_congr_idxes])
            std_incongruent = np.std(RTs_cur[is_incongr_idxes])
            std_upright = np.std(RTs_cur[is_upright_idxes])
            std_upsidedown = np.std(RTs_cur[is_updown_congr_idxes])

            # save these
            # overall acce first (?):
            #RTs_seq[timestep_stim,0] = np.abs(mean_rt_congruent - mean_rt_incongruent)
            RTs_seq[timestep_stim,0] = mean_rt_incongruent - mean_rt_congruent
            # RTs
            RTs_seq[timestep_stim,1] = mean_rt_congruent
            RTs_seq[timestep_stim,2] = mean_rt_incongruent
            RTs_seq[timestep_stim,3] = mean_rt_upright
            RTs_seq[timestep_stim,4] = mean_rt_upsidedown
            RTs_seq[timestep_stim,5] = mean_rt_congruent_upright
            RTs_seq[timestep_stim,6] = mean_rt_congruent_upsidedown
            RTs_seq[timestep_stim,7] = mean_rt_incongruent_upright
            RTs_seq[timestep_stim,8] = mean_rt_incongruent_upsidedown
            # # stds
            RTs_seq[timestep_stim,9] = std_congruent
            RTs_seq[timestep_stim,10] = std_incongruent
            RTs_seq[timestep_stim,11] = std_upright
            RTs_seq[timestep_stim,12] = std_upsidedown
            RTs_seq[timestep_stim,13] = std_congruent_upright
            RTs_seq[timestep_stim,14] = std_congruent_upsidedown
            RTs_seq[timestep_stim,15] = std_incongruent_upright
            RTs_seq[timestep_stim,16] = std_incongruent_upsidedown

            print("Finished timestep_stim = ", timestep_stim, "(acce = ", RTs_seq[timestep_stim,0], ")")

        # save the RTs_seq data
        if compressed:
            np.savetxt(res_file_name_compr, RTs_seq, delimiter="\t")
        else:
            np.savetxt(res_file_name_uncompr, RTs_seq, delimiter="\t")

    return RTs_seq
