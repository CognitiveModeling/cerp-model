import numpy as np
import pandas as pd
from shiny import App, reactive, render, ui, module
import plotly.express as px
import matplotlib.pyplot as plt
from shinywidgets import render_plotly, output_widget

import model_core_new as model_core
import utilities
import plotting

# Shiny App for the aCCE model

# Function to run trials and get data
def run_trials_get_data(lr, noise_base, no_transition_probs, num_runs=1, bins=10, 
                        extra_noise_r=None, extra_noise_uni=None, 
                        softmax_entropies=1.0, softmax_emp=1.0, timesteps_reach=[100,120],
                        decay=0.0, timestep_bottle=10, timestep_stim=20, e_tr = 1e-4):
    RTs, return_data, entropies = model_core.run_trials(lr, noise_base, no_transition_probs, 
                                    num_trials=num_runs, bins=bins, 
                                    extra_noise=[extra_noise_r, extra_noise_uni],
                                    b_entropies=softmax_entropies, b_emprobs=softmax_emp, 
                                    timesteps_reach_shorter=timesteps_reach[0], timesteps_reach_longer=timesteps_reach[1],
                                    decay_par=decay, e_tr=e_tr, 
                                    timestep_bottle_appearance=timestep_bottle, timestep_stim=timestep_stim)

    return RTs, return_data, entropies

# modules

# module for the trial progression plots
@module.ui
def card_progress_plots_ui(label : str):
    return ui.card(
        ui.card_header(label),
        ui.output_plot("plot_base_trial")
    )

@module.server
def card_progress_plots_server(input, output, session, data, index):
    @render.plot
    def plot_base_trial():
        # get the trial data for this index
        trial_data = data[index]
        # plot the base plot
        return plotting.plot_base(trial_data)

# module for the entropy plots
@module.ui
def card_entropy_plots_ui(label : str):
    return ui.card(
        ui.card_header(label),
        ui.output_plot("entropy_plot")
    )

@module.server
def card_entropy_plots_server(input, output, session, entropies, index):
    @render.plot
    def entropy_plot():
        # get the entropies for this trial
        entropies_ = entropies[index]
        # plot them
        return plotting.plot_entropies(entropies_)

# a card with focus and inferred event plots
@module.ui
def card_plots_ui(label : str):
    return ui.card(
        ui.card_header(label),
        ui.output_plot("plot_f"),
        ui.output_plot("plot_infev")
    )

# sever function for the module (to make outplut plots etc.; index and reactive value data passed in, also maybe vars for further aggregation)
@module.server
def card_plots_server(input, output, session, data, index, further_aggregate=False, trials_to_agg=None):

    if further_aggregate:
        trial_data = utilities.get_means_further_trials(data[trials_to_agg])
    else:
        trial_data = data[index]

    @render.plot
    def plot_f():
        return plotting.plot_focus(trial_data)
    @render.plot
    def plot_infev():
        return plotting.plot_inf_event(trial_data)
        
# labels for the singular trials
labels = []
for i in range(2):
        for j in range(2):
            for l in range(2):
                str_b = f"Upright" if i == 0 else f"Upside-Down"
                str_s = f"Thumb" if j == 0 else f"Index"
                str_d = f"Left" if l == 0 else f"Right"
                label = f"Trial {i*4+j*2+l+1}: " + str_b + f", " + str_s + f", " + str_d
                labels.append(label)
# order in which these are shown in the UI
trial_order = [0, 4, 1, 5, 2, 6, 3, 7]

# show mean of all congruent and incongruent trials if the timesteps are the same
extra_labels_none = []
extra_labels_same = ["All Congruent", "All Incongruent"]
extra_plots_none = []
extra_plots_same = [0, 1]
# Which trials are congruent/incongruent? 
trials_congruent = [0, 3, 5, 6]
trials_incongruent = [1, 2, 4, 7] 

# Reactive variables for extra labels and plots
extra_labels = reactive.Value(extra_labels_none)
extra_plots = reactive.Value(extra_plots_none)


# App UI

app_ui = ui.page_fluid(
    ui.h1("aCCE Model: Plots"),
    ui.accordion(
        ui.accordion_panel("Basic Settings",
            ui.layout_column_wrap(
                ui.input_slider("lr", "Learning rate (lr):", min=0.01, max=0.5, value=0.05, step=0.01),
                ui.input_slider("noise_base", "Noise level (noise_base):", min=0.01, max=0.2, value=0.1, step=0.01),
                ui.input_slider("no_transition_probs", "No-Transition prior (no_transition_probs):", min=0.5, max=1.0, value=0.95, step=0.01),
                ui.input_numeric("num_runs", "Number of runs:", value=10, min=1, max=100)
            )
        ),
        ui.accordion_panel("Advanced Settings",
            ui.layout_column_wrap(
                ui.input_slider("bins", "Number of bins:", min=2, max=100, value=100, step=1),
                ui.input_slider("extra_noise_r", "Extra noise (random):", min=0, max=1.0, value=0.0, step=0.05),
                ui.input_slider("extra_noise_uni", "Extra noise (unidirectional):", min=0, max=1.0, value=0.0, step=0.05),
                ui.input_numeric("softmax_entropies", "Softmax value (entropies):", value=1.0, min=0.1, max=10.0, step=0.1),
                ui.input_numeric("softmax_emp", "Softmax value (HMM likelihoods):", value=0.1, min=0.1, max=10.0, step=0.1),
                ui.input_slider("timesteps_reach", "Timesteps for reach:", min=50, max=200, value=[100, 120], step=1),
                ui.input_slider("decay", "Decay parameter:", min=0, max=1.0, value=0.1, step=0.01),
                ui.input_slider("timestep_bottle", "Timesteps for bottle appearance:", min=0, max=100, value=0, step=1),
                ui.input_slider("timestep_stim", "Timesteps for stimulation/distractor:", min=0, max=100, value=20, step=1),
                ui.input_radio_buttons("epsilon_trp", "Epsilon for transition probabilities:",
                                       choices=[0, 1e-2, 1e-3, 1e-4, 1e-5], selected=1e-4),
                ui.input_slider("res", "Resource budget:", min=0.1, max=10, value=1.0, step=0.1)
            )
        )
    ),
    ui.input_action_button("calculate", "Calculate"),
    ui.input_action_button("store_data", "Store Data"),
    ui.navset_card_tab(
        ui.nav_panel("Reaction Times",
            ui.layout_columns(
                output_widget("rt_plot"),
                ui.output_plot("rt_plot2"),
                ui.output_text("rt_summary")
            )
        ),
        ui.nav_panel("Inferred Events and Focus",
            ui.layout_column_wrap(
                *[card_plots_ui(f"trial_{i+1}", labels[i]) for i in trial_order],
                width="420px"
            )
        ),
        ui.nav_panel("Inferred Events and Focus (Means)",
            ui.output_ui("means_ui") # Use the dynamically generated UI
        ),
        ui.nav_panel("Trial Progression",
                     ui.layout_column_wrap(
                *[card_progress_plots_ui(f"trial_progression_{i+1}", labels[i]) for i in trial_order],
                width="420px"
                )
        ),
        ui.nav_panel("Entropy Plots", ui.output_ui("entropies_ui"))
    )
)

# Actual server logic for the app

# Updated server function
def server(input, output, session):
    rt_data = reactive.Value(np.empty((8, 4)))
    res_data = reactive.Value(np.empty((8, 200, 24)))

    entropies = reactive.Value(np.empty(0))

    path = "Experiments-Data/"
    t_name = "t_71_t3_all_"
    # TODO: Make this a potential input for the app?

    @reactive.effect
    @reactive.event(input.calculate, ignore_none=False)
    def _():
        filename = path + t_name + f"_e_{str(input.epsilon_trp())}_r_{input.res()}_decay{str(input.decay())}_" + \
            f"b{float(input.softmax_entropies())}_epb{float(input.softmax_emp())}_{input.bins()}bins_t_lr_{input.lr()}" + \
            f"_ntp_{input.no_transition_probs()}_nb_{input.noise_base()}_"
        if input.extra_noise_r() > 0:
            filename += f"r_{input.extra_noise_r()}_"
        if input.extra_noise_uni() > 0:
            filename += f"uni_{input.extra_noise_uni()}_"
        if input.timesteps_reach()[0] != 100 or input.timesteps_reach()[1] != 120:
            filename += f"t_reach_{input.timesteps_reach()[0]}_{input.timesteps_reach()[1]}_"
        filename += f"t_bottle_{input.timestep_bottle()}_stim_{input.timestep_stim()}"
        if input.num_runs() != 100:
            filename += f"_reps_{input.num_runs()}"
        filename += ".npz"

        try:
            data = np.load(filename, allow_pickle=True)
            rt_d = data['rt_data']
            res_d = data['res_data']

            # entropies (and make sure they are empty if they are not loaded, so we don't have old data giving the wrong impression)
            try:
                ent_d = data['entropies']
            except KeyError:
                ent_d = np.empty(0)  

            print(f"Data loaded from {filename}")
        except FileNotFoundError:
            print(f"Data not found, running trials...")
            rt_d, res_d, ent_d = run_trials_get_data(
                input.lr(), input.noise_base(), input.no_transition_probs(), 
                num_runs=input.num_runs(),
                bins=input.bins(), extra_noise_r=input.extra_noise_r(),
                extra_noise_uni=input.extra_noise_uni(),
                softmax_entropies=input.softmax_entropies(), 
                softmax_emp=input.softmax_emp(),
                timesteps_reach=input.timesteps_reach(),
                decay=input.decay(),
                timestep_bottle=input.timestep_bottle(), timestep_stim=input.timestep_stim(),
                e_tr=float(input.epsilon_trp())
            )

        rt_data.set(rt_d[:])
        if res_d.shape[0] > 8:
            res_d = utilities.get_means_datasets(res_d)
        res_data.set(res_d[:])
        try:
            if ent_d.shape[0] > 8:
                ent_d = utilities.get_means_entropies(ent_d)
            entropies.set(ent_d[:])
        except:
            pass
    
    # a function that stores our current data in a file, settings parameters in the file name
    @reactive.effect
    @reactive.event(input.store_data)
    def store_data():
        # get the current data
        rt_data_ = get_rt_data()
        res_data_ = get_res_data()

        # create a filename with the current settings
        filename = path + t_name + f"_e_{str(input.epsilon_trp())}_r_{input.res()}_decay{str(input.decay())}_" + \
            f"b{float(input.softmax_entropies())}_epb{float(input.softmax_emp())}_{input.bins()}bins_t_lr_{input.lr()}" + \
            f"_ntp_{input.no_transition_probs()}_nb_{input.noise_base()}_"
        if input.extra_noise_r() > 0:
            filename += f"r_{input.extra_noise_r()}_"
        if input.extra_noise_uni() > 0:
            filename += f"uni_{input.extra_noise_uni()}_"
        if input.timesteps_reach()[0] != 100 or input.timesteps_reach()[1] != 120:
            filename += f"t_reach_{input.timesteps_reach()[0]}_{input.timesteps_reach()[1]}_"
        filename += f"t_bottle_{input.timestep_bottle()}_stim_{input.timestep_stim()}"
        if input.num_runs() != 100:
            filename += f"_reps_{input.num_runs()}"
        filename += ".npz"

        # save the data
        if entropies() is not None and entropies().size > 0:
            np.savez(filename, rt_data=rt_data_, res_data=res_data_, entropies=entropies())
        else:
            np.savez(filename, rt_data=rt_data_, res_data=res_data_)
        print(f"Data saved to {filename}")

    
    @reactive.effect
    def update_extra_plots():
        # Update extra_labels and extra_plots based on timesteps
        if input.timesteps_reach()[0] == input.timesteps_reach()[1]:
            extra_labels.set(extra_labels_same)
            extra_plots.set(extra_plots_same)
        else:
            extra_labels.set(extra_labels_none)
            extra_plots.set(extra_plots_none)

    @output
    @render.ui
    # another version that includes all plots in this tab
    def means_ui():
        # Combine static and dynamic cards into a single layout
        labels = ["Congruent Upright", "Incongruent Upright", "Congruent Upside-Down",
            "Incongruent Upside-Down",
        ] + extra_labels()  # Add extra labels dynamically

        ids = ["congruent_upright", "incongruent_upright", "congruent_upside_down",
               "incongruent_upside_down",
        ] + [f"extra_{i}" for i in range(len(extra_labels()))]  # Add extra IDs dynamically

        # Generate the layout dynamically
        return ui.layout_column_wrap(
            *[card_plots_ui(id, label) for id, label in zip(ids, labels)],
            width="420px"  # Ensure consistent column width
        )

    @output
    @render.ui
    @reactive.event(input.calculate, ignore_none=False)
    def entropies_ui():
        # also check if we have entropy data or not
        if entropies() is not None and entropies().size > 0:

            return ui.layout_column_wrap(
                *[card_entropy_plots_ui(f"ent_plots_{i}", labels[i]) for i in range(8)],
                width="800px"
            )
        else:
            # Maybe return a text message
            return ui.h5("No entropy data available. Please re-run the model (press 'Calculate').")


    @reactive.effect
    def register_card_plots():
        # Ensure this runs whenever res_data or extra_plots changes
        data = res_data()
        plots = extra_plots()

        # Register card_plots modules for individual trials
        for i in range(8):
            card_plots_server(
                f"trial_{i+1}",
                data=data,
                index=i
            )

        # Register card_plots modules for means
        card_plots_server(
            "congruent_upright",
            data=data,
            index=None,
            further_aggregate=True,
            trials_to_agg=[0, 3]
        )
        card_plots_server(
            "incongruent_upright",
            data=data,
            index=None,
            further_aggregate=True,
            trials_to_agg=[1, 2]
        )
        card_plots_server(
            "congruent_upside_down",
            data=data,
            index=None,
            further_aggregate=True,
            trials_to_agg=[5, 6]
        )
        card_plots_server(
            "incongruent_upside_down",
            data=data,
            index=None,
            further_aggregate=True,
            trials_to_agg=[4, 7]
        )
        
        # Register card_plots modules for extra plots
        for i in plots:
            card_plots_server(
                f"extra_{i}",
                data=data,
                index=None,
                further_aggregate=True,
                trials_to_agg=trials_congruent if i == 0 else trials_incongruent
            )
        
        # Register card_entropy_plots modules for entropies
        for i in range(8):
            card_entropy_plots_server(
                f"ent_plots_{i}",
                entropies=entropies(),
                index=i
            )

        # Register card_progress_plots modules for trial progression plots
        for i in range(8):
            card_progress_plots_server(
                f"trial_progression_{i+1}",
                data=data,
                index=i
            )



    def get_rt_data():
        return rt_data()

    def get_res_data():
        return res_data()
    
    # Reaction time data
    def get_rt_df():
        RTs = get_rt_data()
        # congruent and incongruent trials
        is_congr = np.array([model_core.is_congruent(trial) for trial in RTs[:,1:]])

        # same structure for a simple box plot for now
        congruent_rts = RTs[:,0][is_congr]
        incongruent_rts = RTs[:,0][~is_congr]
        rts_table_simple = pd.DataFrame({
                "Condition": ["Congruent"] * len(congruent_rts) + ["Incongruent"] * len(incongruent_rts),
                "RT": np.concatenate([congruent_rts, incongruent_rts])
        })
        return rts_table_simple
    
    # also with congruency and bottle orientation (upright/upside-down)
    def get_rt_df_2():
        RTs = get_rt_data()
        is_congr = np.array([model_core.is_congruent(trial) for trial in RTs[:,1:]])
        # congruent and incongruent trials, etc.
        congruent_upright_rts = RTs[:,0][is_congr & (RTs[:,1] == model_core.UPRIGHT)]
        incongruent_upright_rts = RTs[:,0][~is_congr & (RTs[:,1] == model_core.UPRIGHT)]
        congruent_upside_down_rts = RTs[:,0][is_congr & (RTs[:,1] == model_core.UPSIDE_DOWN)]
        incongruent_upside_down_rts = RTs[:,0][~is_congr & (RTs[:,1] == model_core.UPSIDE_DOWN)]
        rts_table = pd.DataFrame({
                "Condition": ["Congruent Upright"] * len(congruent_upright_rts) + ["Incongruent Upright"] * len(incongruent_upright_rts) +
                             ["Congruent Upside-Down"] * len(congruent_upside_down_rts) + ["Incongruent Upside-Down"] * len(incongruent_upside_down_rts),
                "RT": np.concatenate([congruent_upright_rts, incongruent_upright_rts, congruent_upside_down_rts, incongruent_upside_down_rts])
        })
        return rts_table

    @output
    @render_plotly
    def rt_plot():
        data = get_rt_df()
        fig = px.box(data, x="Condition", y="RT", color="Condition", title="Reaction Times")
        return fig

    @output
    @render.text
    def rt_summary():
        data = get_rt_df()
        mean_rt_congruent = np.mean(data[data["Condition"] == "Congruent"]["RT"])
        mean_rt_incongruent = np.mean(data[data["Condition"] == "Incongruent"]["RT"])
        return f"Mean RT Congruent: {mean_rt_congruent:.2f}, Mean RT Incongruent: {mean_rt_incongruent:.2f}" + \
               f";\tMean difference: {mean_rt_incongruent - mean_rt_congruent:.2f}"

    @output
    @render.plot
    def rt_plot2():
        data = get_rt_df_2()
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


# App Definition
app = App(app_ui, server)