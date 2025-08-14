
# Some utility functions basically copied from the Shiny app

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

#
# # trial plotting functions
# def plot_focus(trial_data):
#     # get relevant parts from the input data
#     timesteps_reach = trial_data[0,5]
#     # cut here, depending on timesteps_reach, etc.
#     F = trial_data[:(int(timesteps_reachtimesteps_transport),19:24] #(?)
#
#     fig, ax = plt.subplots()
#     ax.plot(F[:,1], label="F[1] (reach)")
#     ax.plot(F[:,2], label="F[2] (grasp)")
#     ax.plot(F[:,3], label="F[3] (transp.)")
#     ax.plot(F[:,4], label="F[4] (put-d.)")
#     ax.plot(F[:,0], label="F[0] (idle)")
#     ax.legend()
#     ax.set_xlabel("Timestep")
#     ax.set_ylabel("Focus value")
#     ax.axvline(timesteps_reach, color='grey', alpha=0.5)
#     return fig
#
# def plot_inf_event(trial_data):
#     timesteps_reach = trial_data[0,5]
#     fig, ax = plt.subplots()
#     ax.plot(trial_data[:(int(timesteps_reach)+model_core.timesteps_transport),18], label="inferred event", color="black")  # inferred event
#     ax.axhline(0, color="lightblue", linestyle="dotted")
#     ax.axhline(1, color="blue", linestyle="dotted")
#     ax.axhline(2, color="orange", linestyle="dotted")
#     ax.axhline(3, color="green", linestyle="dotted")
#     ax.axhline(4, color="purple", linestyle="dotted")
#     ax.set_xlabel("Timestep")
#     ax.set_yticks([0, 1, 2, 3, 4])
#     ax.set_yticklabels(["idle", "reach", "grasp", "transport", "put-down"], rotation=45)
#     ax.axvline(timesteps_reach, color='grey', alpha=0.5)
#     return fig
#
# # also plot the basic progress of the trial
# def plot_base(trial_data, timestep_bottle_appearance=None, timestep_stim=None, timesteps_reach=None):
#     if not timesteps_reach or timesteps_reach is None:
#         timesteps_reach = int(trial_data[0,5])
#     # possibly cut the data to the relevant timesteps?
#     trial_data = trial_data[:(int(timesteps_reach)+model_core.timesteps_transport),:]
#     # other data points
#     x = trial_data[:,12] # position/distance
#     orient = trial_data[:,11] # orientation
#     if not timestep_bottle_appearance or timestep_bottle_appearance is None:
#         timestep_bottle_appearance = int(trial_data[0,3])
#     if not timestep_stim or timestep_stim is None:
#         timestep_stim = int(trial_data[0,4])
#     if trial_data[timestep_stim,1] == model_core.THUMB:
#         if trial_data[timestep_stim,2] == model_core.LEFT:
#             color = 'yellow'
#         else:
#             color = 'orange'
#     else:
#         if trial_data[timestep_stim,2] == model_core.LEFT:
#             color = 'red'
#         else:
#             color = 'purple'
#
#     fig, ax = plt.subplots()
#     ax.plot(x, color="black", label="Position/Distance")
#     ax.plot(orient, color="lightblue", linestyle="solid", label="Orientation")
#     ax.axvline(timestep_bottle_appearance, 0, 1, color='green',
#                linestyle='dashed' if trial_data[timestep_bottle_appearance,0] == model_core.UPRIGHT else 'dotted',
#                label="Bottle Appearance")
#     ax.axvline(timestep_stim, color=color, linestyle='dashed', label="Stimulation/Distractor")
#     try:
#         plt.axvline(np.where(trial_data[:,10] != 0)[0][0], color='purple', label="Response") # response
#     except:
#         pass
#     ax.plot(trial_data[:,6:8], color='grey', linestyle='dashed', label="Response density") # P_S
#     ax.plot(trial_data[:,8:10], color='grey', linestyle='dotted', label="Response-side density") # P_R
#     ax.set_xlabel("Timestep")
#     ax.axvline(timesteps_reach, color='grey', alpha=0.5, label="Object contact")
#     #ax.legend()
#     return fig
#
# # also plot entropies; with events and the three components in three subplots, horizontally?
# def plot_entropies(entropies, timesteps_reach=100):
#     # should be a 3D array of shape (timesteps, 5, 3)
#     entropies = entropies[:(timesteps_reach+model_core.timesteps_transport),:,:] # cut to the right size
#     # visualize
#     fig, axs = plt.subplots(1, 3)#, figsize=(15, 5))
#     for j in range(3):
#         axs[j].plot(entropies[:,1,j], label="Reach")
#         axs[j].plot(entropies[:,2,j], label="Grasp")
#         axs[j].plot(entropies[:,3,j], label="Transport")
#         axs[j].plot(entropies[:,4,j], label="Put-down")
#         axs[j].plot(entropies[:,0,j], label="Idle")
#         axs[j].set_xlabel("Timestep")
#         axs[j].legend()
#     axs[0].set_ylabel("Entropy value")
#     axs[0].set_title("Initiator")
#     axs[1].set_title("Dynamics")
#     axs[2].set_title("Outcome")
#     # tight layout
#     plt.tight_layout()
#     return fig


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







