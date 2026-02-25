# Further plots
# including some used in the Shiny app as well

import numpy as np
import matplotlib.pyplot as plt
from itertools import product
import os

import utilities
import plotting
import model_core_fwd_new_4 as model_core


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

# Boxplots - for all rt data - again with congruent and incongruent and upright and upside-down (4 plots)
def plot_rt_boxplots_fours(rt_data):
    """
    Creates four boxplots for reaction times:
    - Congruent Upright vs Incongruent Upright
    - Congruent Upside-Down vs Incongruent Upside-Down
    """
    # Extract RT data for different conditions using congruency check
    is_congr = np.array([model_core.is_congruent(trial) for trial in rt_data[:,1:]])

    # Extract RTs for each condition
    congr_up_rts = rt_data[:,0][(is_congr) & (rt_data[:,1] == model_core.UPRIGHT)]
    incongr_up_rts = rt_data[:,0][(~is_congr) & (rt_data[:,1] == model_core.UPRIGHT)]
    congr_down_rts = rt_data[:,0][(is_congr) & (rt_data[:,1] == model_core.UPSIDE_DOWN)]
    incongr_down_rts = rt_data[:,0][(~is_congr) & (rt_data[:,1] == model_core.UPSIDE_DOWN)]

    print("len rts:", len(rt_data))
    print("len rt conditions:", len(congr_up_rts), len(incongr_up_rts), len(congr_down_rts), len(incongr_down_rts))
    #print(is_congr)
    print(congr_up_rts)

    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharey=True)

    # Prepare boxplot data
    data_up = [congr_up_rts, incongr_up_rts]
    data_down = [congr_down_rts, incongr_down_rts]
    labels = ['Congruent', 'Incongruent']
    colors = ['lightblue', 'lightcoral']

    # Upright conditions (top row)
    bp1 = axs[0, 0].boxplot(data_up, labels=labels, patch_artist=True)
    for patch, color in zip(bp1['boxes'], colors):
        patch.set_facecolor(color)
    axs[0, 0].set_title('Upright Trials')
    axs[0, 0].set_ylabel('Reaction Time')

    # Add means as points
    means_up = [np.mean(congr_up_rts), np.mean(incongr_up_rts)]
    axs[0, 0].scatter([1, 2], means_up, color='red', s=50, zorder=3, label='Mean')

    # Upside-Down conditions (bottom row)
    bp2 = axs[1, 0].boxplot(data_down, labels=labels, patch_artist=True)
    for patch, color in zip(bp2['boxes'], colors):
        patch.set_facecolor(color)
    axs[1, 0].set_title('Upside-Down Trials')
    axs[1, 0].set_ylabel('Reaction Time')

    # Add means as points
    means_down = [np.mean(congr_down_rts), np.mean(incongr_down_rts)]
    axs[1, 0].scatter([1, 2], means_down, color='red', s=50, zorder=3, label='Mean')

    # Comparison plot: All conditions together (right column)
    all_data = [congr_up_rts, incongr_up_rts, congr_down_rts, incongr_down_rts]
    all_labels = ['Congr\nUpright', 'Incongr\nUpright', 'Congr\nUpside-Down', 'Incongr\nUpside-Down']
    all_colors = ['lightblue', 'lightcoral', 'lightgreen', 'lightsalmon']

    # Large comparison plot
    bp3 = axs[0, 1].boxplot(all_data, labels=all_labels, patch_artist=True)
    for patch, color in zip(bp3['boxes'], all_colors):
        patch.set_facecolor(color)
    axs[0, 1].set_title('All Conditions Comparison')
    axs[0, 1].set_ylabel('Reaction Time')
    axs[0, 1].tick_params(axis='x', rotation=45)

    # All means
    all_means = [np.mean(data) for data in all_data]
    axs[0, 1].scatter(range(1, 5), all_means, color='red', s=50, zorder=3)

    # Display statistics (bottom right)
    axs[1, 1].axis('off')
    stats_text = f"""
    Mean RTs:
    Congruent Upright: {np.mean(congr_up_rts):.2f}
    Incongruent Upright: {np.mean(incongr_up_rts):.2f}
    Congruent Upside-Down: {np.mean(congr_down_rts):.2f}
    Incongruent Upside-Down: {np.mean(incongr_down_rts):.2f}

    Differences:
    Upright: {np.mean(incongr_up_rts) - np.mean(congr_up_rts):.2f}
    Upside-Down: {np.mean(incongr_down_rts) - np.mean(congr_down_rts):.2f}
    """
    axs[1, 1].text(0.1, 0.5, stats_text, fontsize=10, verticalalignment='center')

    plt.tight_layout()
    return fig

# Another function that only does a plot for the four conditions in one row
def plot_rt_boxplots(rt_data):
    # Extract RT data for different conditions using congruency check
    is_congr = np.array([model_core.is_congruent(trial) for trial in rt_data[:,1:]])

    # Extract RTs for each condition
    congr_up_rts = rt_data[:,0][(is_congr) & (rt_data[:,1] == model_core.UPRIGHT)]
    incongr_up_rts = rt_data[:,0][(~is_congr) & (rt_data[:,1] == model_core.UPRIGHT)]
    congr_down_rts = rt_data[:,0][(is_congr) & (rt_data[:,1] == model_core.UPSIDE_DOWN)]
    incongr_down_rts = rt_data[:,0][(~is_congr) & (rt_data[:,1] == model_core.UPSIDE_DOWN)]

    fig, ax = plt.subplots(figsize=(12, 6))

    all_data = [congr_up_rts, incongr_up_rts, congr_down_rts, incongr_down_rts]
    all_labels = ['Congruent\nUpright', 'Incongruent\nUpright', 'Congruent\nUpside-Down', 'Incongruent\nUpside-Down']
    all_colors = ['lightblue', 'lightcoral', 'lightgreen', 'lightsalmon']

    bp = ax.boxplot(all_data, labels=all_labels, patch_artist=True)
    for patch, color in zip(bp['boxes'], all_colors):
        patch.set_facecolor(color)
    #ax.set_title('All Conditions Comparison')
    ax.set_ylabel('Reaction Time')
    ax.tick_params(axis='x')#, rotation=45)

    plt.tight_layout()
    return fig

# Plot of entropies
def plot_entropies_all(entropies, timesteps_reach_short=100, timesteps_reach_long=120):
    """
    Plot entropies for all four trial configurations in a 2x2 subplot layout.

    Parameters:
    - entropies: Array of shape (8, timesteps, 5, 3) containing entropy data
    - timesteps_reach_short: Timesteps for upright bottle trials
    - timesteps_reach_long: Timesteps for upside-down bottle trials
    """
    if entropies.size == 0:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    #fig.suptitle('Entropy over Time by Trial Configuration')

    # Group trials by configuration type
    congruent_upright = [0, 3]
    incongruent_upright = [1, 2]
    congruent_upside_down = [5, 6]
    incongruent_upside_down = [4, 7]

    trial_groups = [
        (congruent_upright, "Congruent Upright", timesteps_reach_short),
        (incongruent_upright, "Incongruent Upright", timesteps_reach_short),
        (congruent_upside_down, "Congruent Upside-Down", timesteps_reach_long),
        (incongruent_upside_down, "Incongruent Upside-Down", timesteps_reach_long)
    ]

    # Event colors and component linestyles
    event_colors = ["lightblue", "blue", "orange", "green", "purple"]
    event_labels = ["Idle", "Reach", "Grasp", "Transport", "Put-down"]
    component_linestyles = ["dashed", "solid", "dotted"]
    component_labels = ["Initiator", "Dynamics", "Outcome"]

    for idx, (trial_indices, title, timesteps_reach) in enumerate(trial_groups):
        row = idx // 2
        col = idx % 2
        ax = axes[row, col]

        # Average entropies across trials in this group
        avg_entropies = np.mean(entropies[trial_indices], axis=0)

        # Cut to relevant timesteps
        max_timestep = min(timesteps_reach + model_core.timesteps_transport, avg_entropies.shape[0])
        avg_entropies = avg_entropies[:max_timestep, :, :]

        # Plot all components for all events
        for comp_idx in range(3):  # Components
            for event_idx in range(5):  # Events
                ax.plot(avg_entropies[:, event_idx, comp_idx],
                       color=event_colors[event_idx],
                       linestyle=component_linestyles[comp_idx],
                       alpha=0.7)

        ax.axvline(timesteps_reach, color='gray', linestyle='--', alpha=0.5)
        ax.set_title(title)
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Entropy')
        ax.grid(True, alpha=0.3)

        # Only add legend to the first subplot
        if idx == 0:
            # Create custom legend handles
            legend_elements = []

            # Add event colors
            for i, (color, label) in enumerate(zip(event_colors, event_labels)):
                legend_elements.append(plt.Line2D([0], [0], color=color, lw=2, label=label))

            # Add separator line
            legend_elements.append(plt.Line2D([0], [0], color='white', lw=0, label=''))

            # Add component linestyles
            for linestyle, label in zip(component_linestyles, component_labels):
                legend_elements.append(plt.Line2D([0], [0], color='black', linestyle=linestyle,
                                                lw=2, label=label))

            ax.legend(handles=legend_elements, loc='upper right', fontsize='small')

    plt.tight_layout()
    return fig

def plot_entropies_twos(entropies, timesteps_reach_short=100, timesteps_reach_long=120, type="cols"):
    # Show a plot of entropies, means for upright and upside-down orientation trials

    if type == "cols":
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    else:
        fig, axes = plt.subplots(2, 1, figsize=(8, 12 ))

    # Group trials by configuration type
    upright = [0, 1, 2, 3]
    upside_down = [4, 5, 6, 7]

    trial_groups = [(upright, "Upright", timesteps_reach_short), (upside_down, "Upside-Down", timesteps_reach_long)]

    # Event colors and component linestyles
    event_colors = ["lightblue", "blue", "orange", "green", "purple"]
    event_labels = ["Idle", "Reach", "Grasp", "Transport", "Put-down"]
    component_linestyles = ["dashed", "solid", "dotted"]
    component_labels = ["Initiator", "Dynamics", "Outcome"]

    for idx, (trial_indices, title, timesteps_reach) in enumerate(trial_groups):
        ax = axes[idx]

        # Average entropies across trials in this group
        avg_entropies = np.mean(entropies[trial_indices], axis=0)

        # Cut to relevant timesteps
        max_timestep = min(timesteps_reach + model_core.timesteps_transport, avg_entropies.shape[0])
        avg_entropies = avg_entropies[:max_timestep, :, :]

        # Plot all components for all events
        for comp_idx in range(3):  # Components
            for event_idx in range(5):  # Events
                ax.plot(avg_entropies[:, event_idx, comp_idx],
                       color=event_colors[event_idx],
                       linestyle=component_linestyles[comp_idx],
                       alpha=0.7)

        ax.axvline(timesteps_reach, color='gray', linestyle='--', alpha=0.5)
        ax.set_title(title)
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Entropy')
        ax.grid(True, alpha=0.3)

        # Only add legend to the first subplot
        if idx == 0:
            # Create custom legend handles
            legend_elements = []

            # Add event colors
            for i, (color, label) in enumerate(zip(event_colors, event_labels)):
                legend_elements.append(plt.Line2D([0], [0], color=color, lw=2, label=label))

            # Add separator line
            legend_elements.append(plt.Line2D([0], [0], color='white', lw=0, label=''))

            # Add component linestyles
            for linestyle, label in zip(component_linestyles, component_labels):
                legend_elements.append(plt.Line2D([0], [0], color='black', linestyle=linestyle,
                                                lw=2, label=label))

            ax.legend(handles=legend_elements, loc='upper right', fontsize='small')
    plt.tight_layout()
    return fig


def plot_entropies_all_split(entropies, timesteps_reach_short=100, timesteps_reach_long=120):
    """
    Plot entropies for all four trial configurations, each split into three subplots for components.

    Parameters:
    - entropies: Array of shape (8, timesteps, 5, 3) containing entropy data
    - timesteps_reach_short: Timesteps for upright bottle trials
    - timesteps_reach_long: Timesteps for upside-down bottle trials
    """
    if entropies.size == 0:
        return None

    fig, axes = plt.subplots(4, 3, figsize=(16, 16))
    #fig.suptitle('Entropy Evolution by Trial Configuration - Split by Component')

    # Group trials by configuration type
    congruent_upright = [0, 3]
    incongruent_upright = [1, 2]
    congruent_upside_down = [5, 6]
    incongruent_upside_down = [4, 7]

    trial_groups = [
        (congruent_upright, "Congruent Upright", timesteps_reach_short),
        (incongruent_upright, "Incongruent Upright", timesteps_reach_short),
        (congruent_upside_down, "Congruent Upside-Down", timesteps_reach_long),
        (incongruent_upside_down, "Incongruent Upside-Down", timesteps_reach_long)
    ]

    # Event colors and component labels
    event_colors = ["lightblue", "blue", "orange", "green", "purple"]
    event_labels = ["Idle", "Reach", "Grasp", "Transport", "Put-down"]
    component_labels = ["Initiator", "Dynamics", "Outcome"]

    for config_idx, (trial_indices, config_title, timesteps_reach) in enumerate(trial_groups):
        # Average entropies across trials in this group
        avg_entropies = np.mean(entropies[trial_indices], axis=0)

        # Cut to relevant timesteps
        max_timestep = min(timesteps_reach + model_core.timesteps_transport, avg_entropies.shape[0])
        avg_entropies = avg_entropies[:max_timestep, :, :]

        # Plot each component in its own subplot
        for comp_idx in range(3):
            ax = axes[config_idx, comp_idx]

            # Plot all events for this component
            for event_idx in range(5):
                ax.plot(avg_entropies[:, event_idx, comp_idx],
                       color=event_colors[event_idx],
                       alpha=0.7)

            ax.axvline(timesteps_reach, color='gray', linestyle='--', alpha=0.5)
            ax.set_xlabel('Timestep')
            ax.set_ylabel('Entropy')
            ax.grid(True, alpha=0.3)

            # Set titles
            if config_idx == 0:
                ax.set_title(f"{component_labels[comp_idx]}", fontweight="bold")

            # Add configuration label on the left
            if comp_idx == 0:
                ax.text(-0.15, 0.5, config_title, rotation=90, va='center', ha='center',
                       transform=ax.transAxes, fontsize=10, weight='bold')

            # Only add legend to the top-right subplot
            if config_idx == 0 and comp_idx == 2:
                legend_elements = []
                for i, (color, label) in enumerate(zip(event_colors, event_labels)):
                    legend_elements.append(plt.Line2D([0], [0], color=color, lw=2, label=label))
                ax.legend(handles=legend_elements, loc='upper right', fontsize='small')

    plt.tight_layout()
    return fig

def plot_priors(s_priors, bins=10, kind='bar', colors=None, dim_labels=None, event_labels=None, figsize=(14, 10),
                show=True, save=True, dir="Plots/"):
    """
    Plot init-goals and goal distributions (dist_goals) returned by
    model_core.get_init_and_goal_priors(s_priors, bins).

    The function creates a single Figure with two stacked sub-figures:
      - Top: Init goals (3 rows x 5 columns -> 15 small subplots)
      - Bottom: Dist/Goals (3 rows x 5 columns -> 15 small subplots)

    Each sub-figure has 3 rows (one per dimension) and 5 columns (one per event).
    By default the 3 dimensions are colored differently. The plot style can be
    'bar' (bar plots) or 'hist' (step + filled area).

    Args:
        s_priors (float): prior noise / sigma used to construct priors in model_core
        bins (int): number of bins used for the binned priors
        kind (str): 'bar' or 'hist' (hist draws step+filled curves)
        colors (list): list of 3 colors for the three dimensions
        dim_labels (list): optional labels for the three rows (default: ['Orientation','Position','Angle'])
        event_labels (list): optional labels for the 5 events (default: ['Idle','Reach','Grasp','Transport','Put-down'])
        figsize (tuple): figure size
        show (bool): whether to call plt.show()

    Returns:
        matplotlib.figure.Figure: the created figure (with both stacked panels)
    """
    # Use default colors/labels if not provided
    if colors is None:
        colors = ['tab:blue', 'tab:orange', 'tab:green']
    if dim_labels is None:
        dim_labels = ['Orientation', 'Position', 'Angle']
    if event_labels is None:
        event_labels = ['Idle', 'Reach', 'Grasp', 'Transport', 'Put-down']

    # Get priors from the model core (module imported as model_core at top of this file)
    try:
        init_goals, dist_goals = model_core.get_init_and_goal_priors(s_priors, bins)
    except Exception as e:
        raise RuntimeError(f"Unable to get priors from model_core: {e}")

    # expect shapes: (num_events=5, 3, bins)
    num_events = init_goals.shape[0]
    num_dims = init_goals.shape[1]

    if num_events != 5 or num_dims != 3:
        # still try to plot but warn
        print(f"Warning: expected (5,3,{bins}) shape for priors, got {init_goals.shape}")

    # prepare x coordinates (bin centers)
    x = np.linspace(0.0, 1.0, bins)

    # Create a single figure and use GridSpec to stack two panels vertically
    fig = plt.figure(figsize=figsize)

    # Use SubFigures so each panel (Init goals / Dist/Goals) can have its own suptitle
    # This replaces the previous fig.text placement and gives better control over spacing.
    subfigs = fig.subfigures(2, 1, height_ratios=[1, 1])

    panels = [('Init goals', init_goals), ('Dist/Goals', dist_goals)]

    for p_idx, (panel_title, data) in enumerate(panels):
        subfig = subfigs[p_idx]

        # Create a grid of axes inside the subfigure (rows = dims, cols = events)
        axs = subfig.subplots(num_dims, num_events, squeeze=False)

        # Reduce spacing inside the subfigure so the subfigure suptitle sits closer to the plots
        subfig.subplots_adjust(hspace=0.12, wspace=0.3, top=0.92)

        for ev in range(num_events):
            for dim in range(num_dims):
                ax = axs[dim, ev]
                vals = data[ev, dim, :]

                if kind == 'bar':
                    width = 1.0 / bins
                    ax.bar(x, vals, width=width, color=colors[dim], alpha=0.8, align='center', edgecolor='k', linewidth=0.2)
                else:
                    # hist-like: step + filled
                    ax.step(x, vals, where='mid', color=colors[dim], linewidth=1.2)
                    ax.fill_between(x, vals, step='mid', alpha=0.25, color=colors[dim])

                # Only set the column title on the top row of the panel
                if dim == 0:
                    # reduce pad to bring the column title closer to the subplots
                    ax.set_title(event_labels[ev], fontsize=9, pad=4)

                # Only set the y-label on the first column
                if ev == 0:
                    ax.set_ylabel(dim_labels[dim], fontsize=8)

                # Only set the x-label on the bottom row
                if dim == num_dims - 1:
                    ax.set_xlabel('Value', fontsize=8)

                # tidy up axes
                ax.set_xlim(0.0, 1.0)
                ax.tick_params(axis='both', which='major', labelsize=7)
                # remove spines for a cleaner look
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)

        # Use the SubFigure suptitle to label the panel and reduce vertical gap
        subfig.suptitle(panel_title, fontsize=12, fontweight='semibold', y=0.98)

    # allow subplots to extend further up so the subfigure titles sit closer
    fig.tight_layout(rect=[0, 0.01, 1, 0.92])

    if save:
        fig.savefig(os.path.join(dir, f"priors_both_{kind}_s{str(s_priors)}_bins{str(bins)}.png"), dpi=300)
    if show:
        plt.show()
    return fig


def plot_priors_separate(s_priors, bins=10, kind='bar', colors=None, dim_labels=None, event_labels=None,
                         figsize=(14, 6), var_lim=True, save=True, dir='Plots/', show=True):
    """
    Create two separate figures for init-goals and dist/goals priors and optionally save them.

    Returns:
        (fig_init, fig_goal): tuple of matplotlib.figure.Figure
    """
    # Use default colors/labels if not provided
    if colors is None:
        colors = ['tab:blue', 'tab:orange', 'tab:green']
    if dim_labels is None:
        dim_labels = ['Orientation', 'Position', 'Divergence']
    if event_labels is None:
        event_labels = ['Idle', 'Reach', 'Grasp', 'Transport', 'Put-down']

    # Get priors from the model core
    try:
        init_goals, dist_goals = model_core.get_init_and_goal_priors(s_priors, bins)
    except Exception as e:
        raise RuntimeError(f"Unable to get priors from model_core: {e}")

    # expect shapes: (num_events=5, 3, bins)
    num_events = init_goals.shape[0]
    num_dims = init_goals.shape[1]

    if num_events != 5 or num_dims != 3:
        print(f"Warning: expected (5,3,{bins}) shape for priors, got {init_goals.shape}")

    x = np.linspace(0.0, 1.0, bins)

    def _make_fig(data, panel_title):
        fig = plt.figure(figsize=figsize)
        axs = fig.subplots(num_dims, num_events, squeeze=False)
        fig.subplots_adjust(hspace=0.18, wspace=0.3, top=0.9)
        for ev in range(num_events):
            for dim in range(num_dims):
                ax = axs[dim, ev]
                vals = data[ev, dim, :]
                if kind == 'bar':
                    width = 1.0 / bins
                    ax.bar(x, vals, width=width, color=colors[dim], alpha=0.8, align='center', edgecolor='k', linewidth=0.2)
                else:
                    ax.step(x, vals, where='mid', color=colors[dim], linewidth=1.2)
                    ax.fill_between(x, vals, step='mid', alpha=0.25, color=colors[dim])

                if dim == 0:
                    ax.set_title(event_labels[ev], fontsize=9, pad=4)
                if ev == 0:
                    ax.set_ylabel(dim_labels[dim], fontsize=8)
                if dim == num_dims - 1:
                    ax.set_xlabel('Value', fontsize=8)

                ax.set_xlim(0.0, 1.0)
                if not var_lim:
                    ax.set_ylim(0.0, 1.0)
                ax.tick_params(axis='both', which='major', labelsize=7)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)

        fig.suptitle(panel_title, fontsize=12, fontweight='semibold', y=0.96)
        return fig

    fig_init = _make_fig(init_goals, 'Init Goals')
    fig_goal = _make_fig(dist_goals, 'Goals')

    # Optionally save figures
    if save:
        init_name = os.path.join(dir, f"priors_init_{kind}_s{str(s_priors)}_bins{str(bins)}.png")
        goal_name = os.path.join(dir, f"priors_goal_{kind}_s{str(s_priors)}_bins{str(bins)}.png")
        try:
            fig_init.savefig(init_name, dpi=300)
            fig_goal.savefig(goal_name, dpi=300)
            print(f"Saved priors figures to {init_name} and {goal_name}")
        except Exception as e:
            print(f"Failed to save priors figures: {e}")
    if show:
        plt.show()
    return fig_init, fig_goal



# Load a single dataset
def load_dataset(filename=None, test_base=None,
                 e_tr=None, res=None, decay_par=None, b=None, epb=None,
                 bins=None, l_r=None, no_transition_probs=None,
                 noise=None, extra_noise_r=None, extra_noise_uni=None, div=None,
                 timesteps_reach_shorter=None, timesteps_reach_longer=None,
                 timestep_bottle_appearance=None, timestep_stim=None, reps=None,
                 file_path_data="Exp-Data", mod=None, sfn=None, dlr=None, prs=None):
    # check if either filename or others, construct filename from the rest if not
    if filename is None:
        if test_base is None or e_tr is None or res is None or decay_par is None or b is None or epb is None \
                or bins is None or l_r is None or no_transition_probs is None or noise is None:
            raise ValueError("Either filename must be provided, or all parameters to construct it.")
        filename = test_base
        if mod is not None:
            filename += f"{mod}_"
        filename = utilities.get_file_name(filename, dlr_curr=dlr, prs_curr=prs, div_curr=div, r_curr=res,
                                           decay_par_curr=decay_par, b_curr=b, epb_curr=epb, bins_curr=bins,
                                           l_r_curr=l_r, no_transition_probs_curr=no_transition_probs, sfn_curr=sfn,
                                           noise_curr=noise,
                                           timesteps_reach_shorter_curr=timesteps_reach_shorter,
                                           timesteps_reach_longer_curr=timesteps_reach_longer,
                                           timestep_bottle_appearance_curr=timestep_bottle_appearance,
                                           timestep_stim_curr=timestep_stim, len_reps_curr=reps)

    file_path = f"{file_path_data}/{filename}.npz"
    data = np.load(file_path, allow_pickle=True)
    rt_data = data['rt_data']
    res_data = data['res_data']
    ent_data = data['entropies']

    return (rt_data, res_data, ent_data), filename

def load_multiple_datasets(filenames=None, test_base=None,
                           e_tr=None, res=None, decay_par=None, b=None, epb=None,
                           bins=None, l_r=None, no_transition_probs=None,
                           noise=None, extra_noise_r=None, extra_noise_uni=None,
                           timesteps_reach_shorter=None, timesteps_reach_longer= None,
                           timestep_bottle_appearance=None, timestep_stim=None, div=None,
                           reps=None, file_path_data="Experiments-Data", mod=None,
                           sfn=None, dlr=None, prs=None):
    datasets = []

    # If filenames are provided, load those datasets directly
    if filenames is not None:
        for filename in filenames:
            datasets.append(load_dataset(filename=filename)[0])
        return datasets

    filenames = []

    # Check if one of the parameters is a list, if so, create combinations
    param_lists = [e_tr, res, decay_par, b, epb, bins, l_r, no_transition_probs, noise, sfn, div]
    if any(isinstance(param, list) for param in param_lists):

        param_names = ['e_tr', 'res', 'decay_par', 'b', 'epb', 'bins', 'l_r', 'no_transition_probs', 'noise', 'sfn',
                       'div', 'dlr', 'prs']
        param_values = [e_tr, res, decay_par, b, epb, bins, l_r, no_transition_probs, noise, sfn, div, dlr, prs]

        # Get all combinations of the parameters
        param_combinations = product(*[p if isinstance(p, list) else [p] for p in param_values])

        for combination in param_combinations:
            params = dict(zip(param_names, combination))
            data, fn = load_dataset(test_base=test_base, **params,
                                         timestep_bottle_appearance=timestep_bottle_appearance,
                                         timestep_stim=timestep_stim, reps=reps,
                                         timesteps_reach_shorter=timesteps_reach_shorter,
                                         timesteps_reach_longer=timesteps_reach_longer,
                                         file_path_data=file_path_data, mod=mod)
            datasets.append(data)
            filenames.append(fn)
    else:
        # If there are no lists, just load the dataset with the provided parameters
        data, fn = load_dataset(test_base=test_base, e_tr=e_tr, res=res, decay_par=decay_par, b=b, epb=epb,
                                      bins=bins, l_r=l_r, no_transition_probs=no_transition_probs, noise=noise,
                                      extra_noise_r=extra_noise_r, extra_noise_uni=extra_noise_uni,
                                      timestep_bottle_appearance=timestep_bottle_appearance,
                                      timestep_stim=timestep_stim, reps=reps,
                                      timesteps_reach_shorter=timesteps_reach_shorter,
                                      timesteps_reach_longer=timesteps_reach_longer,
                                      file_path_data=file_path_data, mod=mod, div=div, sfn=sfn, dlr=dlr, prs=prs)
        datasets.append(data)
        filenames.append(fn)

    print(len(datasets), "datasets loaded.")
    return datasets, filenames

# same, getting the filenames for the datasets
def get_filenames(test_base=None, e_tr=None, res=None, decay_par=None, b=None, epb=None,
                    bins=None, l_r=None, no_transition_probs=None,
                    noise=None, extra_noise_r=None, extra_noise_uni=None,
                    timesteps_reach_shorter=100, timesteps_reach_longer=120,
                    timestep_bottle_appearance=None, timestep_stim=None, reps=100,
                    mod=None, div=None, sfn=None, dlr=None, prs=None):
    if test_base is None or res is None or decay_par is None or b is None or epb is None \
                or bins is None or l_r is None or no_transition_probs is None or noise is None:
        raise ValueError("All parameters must be provided to construct the filename.")
    # get various combinations, if at least one of the parameters is a list
    param_lists = [e_tr, res, decay_par, b, epb, bins, l_r, no_transition_probs, noise, extra_noise_r, extra_noise_uni,
                   mod, div, sfn]
    if any(isinstance(param, list) for param in param_lists):
        # create a list of all parameters with lists
        param_names = ['e_tr', 'res', 'decay_par', 'b', 'epb', 'bins', 'l_r', 'no_transition_probs', 'noise',
                       'extra_noise_r', 'extra_noise_uni', 'mod', 'div', 'sfn', 'dlr', 'prs']
        param_values = [e_tr, res, decay_par, b, epb, bins, l_r, no_transition_probs, noise, extra_noise_r,
                        extra_noise_uni, mod, div, sfn, dlr, prs]

        # create all combinations of the parameters
        param_combinations = product(*[p if isinstance(p, list) else [p] for p in param_values])

        filenames = []
        for combination in param_combinations:
            params = dict(zip(param_names, combination))
            filename = f"{test_base}"
            if params['mod'] is not None:
                filename += f"{params['mod']}_"
            filename = utilities.get_file_name(test=filename, dlr_curr=params['dlr'], prs_curr=params['prs'], div_curr=params['div'],
                                               r_curr=params['res'], decay_par_curr=params['decay_par'], b_curr=params['b'],
                                               epb_curr=params['epb'], bins_curr=params['bins'],
                                               l_r_curr=params['l_r'], no_transition_probs_curr=params['no_transition_probs'],
                                               sfn_curr=params['sfn'], noise_curr=params['noise'],
                                               timesteps_reach_shorter_curr=timesteps_reach_shorter,
                                               timesteps_reach_longer_curr=timesteps_reach_longer,
                                               timestep_bottle_appearance_curr=timestep_bottle_appearance,
                                               timestep_stim_curr=timestep_stim, len_reps_curr=reps)
            filenames.append(filename)
        # also return which parameters were a list
        which_params = [name for name, value in zip(param_names, param_values) if isinstance(value, list)]
        which_params_values = [value for value in param_values if isinstance(value, list)]
    else:
        # if no lists, just construct the filename
        filename = f"{test_base}"
        if mod is not None:
            filename += f"{mod}_"
        filename = utilities.get_file_name(test=filename, dlr_curr=dlr, prs_curr=prs, div_curr=div, r_curr=res,
                                           decay_par_curr=decay_par, b_curr=b, epb_curr=epb, bins_curr=bins,
                                           l_r_curr=l_r, no_transition_probs_curr=no_transition_probs, sfn_curr=sfn,
                                           noise_curr=noise,
                                           timesteps_reach_shorter_curr=timesteps_reach_shorter,
                                           timesteps_reach_longer_curr=timesteps_reach_longer,
                                           timestep_bottle_appearance_curr=timestep_bottle_appearance,
                                           timestep_stim_curr=timestep_stim, len_reps_curr=reps)
        filenames = [filename]
        which_params = None
        which_params_values = None

    return filenames, which_params, which_params_values



if __name__ == "__main__":

    # parameters, including some default presets
    l_r = 0.015# 0.01
    timestep_bottle_appearance =  0
    timestep_stim = 50

    bins = 100
    e_tr = 0.0001
    res = 1
    decay_par =  0.1 # 'v1.0'

    b = 2
    epb =  0.1
    no_transition_probs = 0.95
    noise =  0.01
    extra_noise_r = None
    extra_noise_uni = None

    timesteps_reach_shorter = 100
    timesteps_reach_longer = 120

    sfn = 0.01

    div = [0, 0.1, 'v0.1_2']

    reps = 50 # 100

    dlr = 0.03
    prs = [0.01, 0.1]

    test_base = "t_73_8_"
    mod = "t11_sbase_sampling"

    file_path_data = "Exp-Data"
    file_path_figs = "Exp-Results-search"

    multiple_plot = True

    # for directly comparing some RT sequences etc. (with filenames)
    file1 = file2 = None
    # other tests
    datasets = None
    filename = None

    # Load data
    if filename and isinstance(filename, str):
        (rt_data, res_data, ent_data) = load_dataset(filename=filename, file_path_data=file_path_data)
        print("Loaded dataset from filename:", filename)
    else:
        # loading multiple datasets - function returns tuples of datasets
        if file1 and file2:
            filename = file1
            datasets = load_multiple_datasets(filenames=[file1, file2], file_path_data=file_path_data)
            print("Loaded datasets from filenames:\n", file1, "\n", file2)
        else:
            datasets, fn = load_multiple_datasets(test_base=test_base, e_tr=e_tr, res=res, decay_par=decay_par, b=b, epb=epb,
                                      bins=bins, l_r=l_r, no_transition_probs=no_transition_probs, noise=noise,
                                      extra_noise_r=extra_noise_r, extra_noise_uni=extra_noise_uni,
                                      timestep_bottle_appearance=timestep_bottle_appearance,
                                      timestep_stim=timestep_stim,
                                      timesteps_reach_shorter=timesteps_reach_shorter,
                                      timesteps_reach_longer=timesteps_reach_longer, sfn=sfn,
                                      reps=reps, file_path_data=file_path_data, mod=mod, div=div,
                                      dlr=dlr, prs=prs)
            if len(fn) == 1:
                filename = fn[0]

        # get all res_data (first entry in the tuples)
        if isinstance(datasets, list) and len(datasets) > 1:
            res_data_ = [data[0] for data in datasets]

            # for now, try plotting the first dataset
            rt_data, res_data, ent_data = datasets[0]
        else:
            (rt_data, res_data, ent_data) = datasets[0]


    # plot the priors ...
    # s_priors = noise
    # prior_i_fig, prior_g_fig = plot_priors_separate(s_priors=s_priors, bins=100)

    # RT plots of two datasets
    if datasets and len(datasets) >= 2:

        if len(datasets) == 2:
            fig = compare_rt_plots(datasets[0][0], datasets[1][0], title1 = "Base", title2 = "Extra Noise")

        if not file1 or not file2:
            filenames, which_params, which_params_values = get_filenames(test_base=test_base, e_tr=e_tr, res=res, decay_par=decay_par, b=b,
                                          epb=epb, bins=bins, l_r=l_r, no_transition_probs=no_transition_probs, noise=noise,
                                          extra_noise_r=extra_noise_r, extra_noise_uni=extra_noise_uni,
                                          timestep_bottle_appearance=timestep_bottle_appearance,
                                          timestep_stim=timestep_stim, reps=reps,
                                          timesteps_reach_shorter=timesteps_reach_shorter,
                                          timesteps_reach_longer=timesteps_reach_longer, mod=mod,
                                          div=div, sfn=sfn, dlr=dlr, prs=prs)
        else:
            filenames = [file1, file2]
            # Find differences in the filenames - split into parts that are the same and different? ...
            # parts separated by "_"
            parts1 = file1.split("_")
            parts2 = file2.split("_")
            which_params = []
            which_params_values = []
            for idx, (p1, p2) in enumerate(zip(parts1, parts2)):
                if p1 != p2:
                    which_params.append(parts1[idx-1]) # parameter name is the previous part
                    which_params_values.append((p1, p2)) # values are the different parts
            print("parts: \n", parts1, "\n", parts2)
            print("which params: ", which_params)
            print("which params values: ", which_params_values)


        # New plots - compare several conditions, in a grid
        if multiple_plot and len(which_params) == 2:
            fig_m_c = plotting.plot_multiple_conditions_focus_subfigures(datasets=[data[1] for data in datasets],
                                                    which_params=which_params, which_params_values=which_params_values,
                                                    mod_name=mod)
            # save this in first and last file folder, for now
            f_name_m_cond = f"focus_comp_" + \
                        f"{which_params[0]}_{len(which_params_values[0])}_{which_params[1]}_{len(which_params_values[1])}"
            try:
                fig_m_c.savefig(f"{file_path_figs}/{filenames[0]}/{f_name_m_cond}.png", dpi=300)
                print(f"Saved figure to {file_path_figs}/{filenames[0]}/{f_name_m_cond}.png")
                fig_m_c.savefig(f"{file_path_figs}/{filenames[-1]}/{f_name_m_cond}.png", dpi=300)
                print(f"Saved figure to {file_path_figs}/{filenames[-1]}/{f_name_m_cond}.png")
            except Exception as e:
                fig_m_c.savefig(f"{file_path_figs}/{filenames[0]}/focus_mult_cond.png", dpi=300)
                print(f"Saved figure to {file_path_figs}/{filenames[0]}/focus_mult_cond.png")
                fig_m_c.savefig(f"{file_path_figs}/{filenames[-1]}/focus_mult_cond.png", dpi=300)
                print(f"Saved figure to {file_path_figs}/{filenames[-1]}/focus_mult_cond.png")
            plt.show()


        # get a name for this and save it in every folder that is included here
        if len(datasets) == 2:
            print(which_params)
            print(which_params_values)
            fig_file_name = f"rt_comparison"
            for param in which_params:
                fig_file_name += f"{param}_"
            for value in which_params_values:
                if isinstance(value, list):
                    fig_file_name += "_".join(map(str, value))
                else:
                    fig_file_name += str(value)
            fig_file_name += ".png"
            for filename in filenames:
                print("Check: path:", file_path_figs + f"/{filename}")
                print(os.path.exists(file_path_figs + f"/{filename}"))
                if not os.path.exists(file_path_figs + f"/{filename}"):
                    os.makedirs(file_path_figs + f"/{filename}")
                try:
                    fig.savefig(f"{file_path_figs}/{filename}/{fig_file_name}")
                    print(f"Saved figure to {filename}/{fig_file_name}")
                except:
                    fig.savefig(f"{file_path_figs}/Plots/t_{fig_file_name}")
                    print(f"Saved figure to {file_path_figs}/Plots/t_{fig_file_name}")
            plt.show()


    # plot several focus/other plots and save in the specific folder
    if filename:
        fig_file_name = filename
        save_in_folder = True
    else:
        save_in_folder = False
        fig_file_name = f"{test_base}"
        if mod is not None:
            if isinstance(mod, list) and mod[0] is not None:
                fig_file_name += mod[0] + "_"
        fig_file_name += f"d{div}_{res}_{decay_par}_{b}_{epb}_{bins}bins_t_lr_{l_r}_ntp_{no_transition_probs}_" + \
                                f"sfn_{sfn}_nb_{noise}"
        if extra_noise_r is not None:
            fig_file_name += f"_r_{extra_noise_r}"
        if extra_noise_uni is not None:
            fig_file_name += f"_uni_{extra_noise_uni}"
        fig_file_name += f"_t_bottle_{timestep_bottle_appearance}_stim_{timestep_stim}"
        if reps != 100:
            fig_file_name += f"_reps_{reps}"

    # plot the mappings (for now; save under Plots/) - using the currently imported model_core
    # dict_mappings = {
    #     "M_reach": model_core.M_reach,
    #     "M_upright": model_core.M_upright,
    #     "M_upsidedown": model_core.M_upsidedown,
    #     "M_transport": model_core.M_transport,
    #     "M_putdown": model_core.M_putdown,
    #     "M_idle": model_core.M_idle,
    # }
    # fig_mappings = plotting.plot_event_mappings(dict_mappings, figsize=(10,6), save_folder=f"{file_path_figs}/Plots/")

    if len(datasets) == 1:
        prog_trial_mean_0 = plotting.plot_trial_progression(res_data[0])
        prog_trial_mean_n = plotting.plot_trial_progression(res_data[4])
        try:
            prog_trial_mean_0.savefig(f"{file_path_figs}/{filenames[0]}/plot_trial_progression_0.png")
            prog_trial_mean_n.savefig(f"{file_path_figs}/{filenames[0]}/plot_trial_progression_n.png")
            print(f"Saved figure to {file_path_figs}/{filenames[0]}/plot_trial_progression_0.png")
            print(f"Saved figure to {file_path_figs}/{filenames[0]}/plot_trial_progression_n.png")
        except:
            prog_trial_mean_0.savefig(f"{file_path_figs}/{filename}/plot_trial_progression_0.png")
            prog_trial_mean_n.savefig(f"{file_path_figs}/{filename}/plot_trial_progression_n.png")
            print(f"Saved figure to {file_path_figs}/{filename}/plot_trial_progression_0.png")
            print(f"Saved figure to {file_path_figs}/{filename}/plot_trial_progression_n.png")


        # An entropy plot
        fig = plot_entropies_all(ent_data, timesteps_reach_short=timesteps_reach_shorter,
                                 timesteps_reach_long=timesteps_reach_longer)
        fig.savefig(f"{file_path_figs}/Plots/plot_entropies_all_{fig_file_name}.png")
        print(f"Saved figure to {file_path_figs}/Plots/plot_entropies_all_{fig_file_name}.png")
        if save_in_folder:
            fig.savefig(f"{file_path_figs}/{filename}/plot_entropies_all.png")
        plt.show()
        fig = plot_entropies_twos(ent_data, timesteps_reach_short=timesteps_reach_shorter,
                                  timesteps_reach_long=timesteps_reach_longer)
        fig.savefig(f"{file_path_figs}/Plots/plot_entropies_twos_{fig_file_name}.png")
        print(f"Saved figure to {file_path_figs}/Plots/plot_entropies_twos_{fig_file_name}.png")
        if save_in_folder:
            fig.savefig(f"{file_path_figs}/{filename}/plot_entropies_twos.png")
        plt.show()
        # try the other entropy plot
        fig = plot_entropies_all_split(ent_data, timesteps_reach_short=timesteps_reach_shorter,
                                 timesteps_reach_long=timesteps_reach_longer)
        fig.savefig(f"{file_path_figs}/Plots/plot_entropies_all_split_{fig_file_name}.png")
        if save_in_folder:
            fig.savefig(f"{file_path_figs}/{filename}/plot_entropies_all_split.png")
        print(f"Saved figure to {file_path_figs}/Plots/plot_entropies_all_split_{fig_file_name}.png")
        plt.show()

        # # A plot of rt values as boxplot, like in the app
        # fig = plot_rt_boxplots(rt_data)
        # fig.savefig(f"{file_path_figs}/Plots/plot_rt_boxplots_{fig_file_name}.png")
        # print(f"Saved figure to {file_path_figs}/Plots/plot_rt_boxplots_{fig_file_name}.png")
        # plt.show()
