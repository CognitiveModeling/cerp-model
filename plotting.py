
# Plots for use in the App and beyond

import numpy as np
import matplotlib.pyplot as plt
import utilities
import model_core_new as model_core

# trial plotting functions
def plot_focus(trial_data):
    # get relevant parts from the input data
    timesteps_reach = trial_data[0,5]
    # cut here, depending on timesteps_reach, etc.
    F = trial_data[:(int(timesteps_reach+model_core.timesteps_transport)),19:24] #(?)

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
    return fig

def plot_inf_event(trial_data):
    timesteps_reach = trial_data[0,5]
    fig, ax = plt.subplots()
    ax.plot(trial_data[:(int(timesteps_reach)+model_core.timesteps_transport),18], label="inferred event", color="black")
    ax.axhline(0, color="lightblue", linestyle="dotted")
    ax.axhline(1, color="blue", linestyle="dotted")
    ax.axhline(2, color="orange", linestyle="dotted")
    ax.axhline(3, color="green", linestyle="dotted")
    ax.axhline(4, color="purple", linestyle="dotted")
    ax.set_xlabel("Timestep")
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_yticklabels(["idle", "reach", "grasp", "transport", "put-down"], rotation=45)
    ax.axvline(timesteps_reach, color='grey', alpha=0.5)
    return fig

# also plot the basic progress of the trial
def plot_base(trial_data, timestep_bottle_appearance=None, timestep_stim=None, timesteps_reach=None):
    if not timesteps_reach or timesteps_reach is None:
        timesteps_reach = int(trial_data[0,5])
    # possibly cut the data to the relevant timesteps
    trial_data = trial_data[:(int(timesteps_reach)+model_core.timesteps_transport),:]
    # other data points
    x = trial_data[:,12] # position/distance
    orient = trial_data[:,11] # orientation
    if not timestep_bottle_appearance or timestep_bottle_appearance is None:
        timestep_bottle_appearance = int(trial_data[0,3])
    if not timestep_stim or timestep_stim is None:
        timestep_stim = int(trial_data[0,4])
    if trial_data[timestep_stim,1] == utilities.THUMB:
        if trial_data[timestep_stim,2] == utilities.LEFT:
            color = 'yellow'
        else:
            color = 'orange'
    else:
        if trial_data[timestep_stim,2] == utilities.LEFT:
            color = 'red'
        else:
            color = 'purple'

    fig, ax = plt.subplots()
    ax.plot(x, color="black", label="Position/Distance")
    ax.plot(orient, color="lightblue", linestyle="solid", label="Orientation")
    ax.axvline(timestep_bottle_appearance, 0, 1, color='green',
               linestyle='dashed' if trial_data[timestep_bottle_appearance,0] == utilities.UPRIGHT else 'dotted',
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
    return fig

def plot_trial_progression(trial_data, timestep_bottle_appearance=None, timestep_stim=None, timesteps_reach=None):
    if not timesteps_reach or timesteps_reach is None:
        timesteps_reach = int(trial_data[0,5])
    # possibly cut the data to the relevant timesteps
    trial_data = trial_data[:(int(timesteps_reach)+model_core.timesteps_transport),:]
    # other data points
    x = trial_data[:,12] # position/distance
    orient = trial_data[:,11] # orientation
    if not timestep_bottle_appearance or timestep_bottle_appearance is None:
        timestep_bottle_appearance = int(trial_data[0,3])
    if not timestep_stim or timestep_stim is None:
        timestep_stim = int(trial_data[0,4])
    if trial_data[timestep_stim,1] == utilities.THUMB:
        if trial_data[timestep_stim,2] == utilities.LEFT:
            color = 'yellow'
        else:
            color = 'orange'
    else:
        if trial_data[timestep_stim,2] == utilities.LEFT:
            color = 'red'
        else:
            color = 'purple'

    fig, ax = plt.subplots()
    ax.plot(x, color="black", label="Position/Distance")
    ax.plot(orient, color="lightblue", linestyle="solid", label="Orientation")
    ax.axvline(timestep_bottle_appearance, 0, 1, color='green',
               linestyle='dashed' if trial_data[timestep_bottle_appearance,0] == utilities.UPRIGHT else 'dotted',
               label="Bottle Appearance")
    ax.axvline(timestep_stim, color=color, linestyle='dashed', label="Stimulation/Distractor")
    try:
        plt.axvline(np.where(trial_data[:,10] != 0)[0][0], color='purple', label="Response") # response
    except:
        pass
    ax.plot(trial_data[:,6], color='grey', linestyle='dashed', label="Response-side density") # P_S
    ax.plot(trial_data[:,7], color='grey', linestyle='dashed') # P_S
    ax.plot(trial_data[:,8], color='grey', linestyle='dotted', label="Response density") # P_R
    ax.plot(trial_data[:,9], color='grey', linestyle='dotted') # P_R
    ax.set_xlabel("Timestep")
    ax.axvline(timesteps_reach, color='grey', alpha=0.5, label="Object contact")
    ax.legend()
    return fig

# also plot entropies; with events and the three components in three subplots, horizontally
def plot_entropies(entropies, timesteps_reach=100):
    # should be a 3D array of shape (timesteps, 5, 3)
    entropies = entropies[:(timesteps_reach+model_core.timesteps_transport),:,:] # cut to the right size
    # visualize
    fig, axs = plt.subplots(1, 3)#, figsize=(15, 5))
    for j in range(3):
        axs[j].plot(entropies[:,1,j], label="Reach")
        axs[j].plot(entropies[:,2,j], label="Grasp")
        axs[j].plot(entropies[:,3,j], label="Transport")
        axs[j].plot(entropies[:,4,j], label="Put-down")
        axs[j].plot(entropies[:,0,j], label="Idle")
        axs[j].set_xlabel("Timestep")
        axs[j].legend()
    axs[0].set_ylabel("Entropy value")
    axs[0].set_title("Initiator")
    axs[1].set_title("Dynamics")
    axs[2].set_title("Outcome")
    # tight layout
    plt.tight_layout()
    return fig

# reaction time plots
def rt_plot2(rt_data):
    data = utilities.get_rt_df_(rt_data)
    fig, ax = plt.subplots()
    plt.errorbar(
        [0.2, 0.8],
        [np.mean(data[data["Condition"] == "Congruent Upright"]["RT"]),
         np.mean(data[data["Condition"] == "Incongruent Upright"]["RT"])],
        yerr=[np.std(data[data["Condition"] == "Congruent Upright"]["RT"]),
              np.std(data[data["Condition"] == "Incongruent Upright"]["RT"])],
        fmt='d-', label="Upright"
    )
    plt.errorbar(
        [0.203, 0.803],
        [np.mean(data[data["Condition"] == "Congruent Upside-Down"]["RT"]),
         np.mean(data[data["Condition"] == "Incongruent Upside-Down"]["RT"])],
        yerr=[np.std(data[data["Condition"] == "Congruent Upside-Down"]["RT"]),
              np.std(data[data["Condition"] == "Incongruent Upside-Down"]["RT"])],
        fmt='d-', label="Upside-Down"
    )
    plt.legend(title="Bottle Orientation")
    plt.ylabel("RT")
    plt.xticks([0.2, 0.8], ["Congruent", "Incongruent"])
    return fig



