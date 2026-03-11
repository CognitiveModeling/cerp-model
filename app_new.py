import numpy as np
import pandas as pd
from shiny import App, reactive, render, ui, module
import plotly.express as px
import plotly.graph_objects as go
from shinywidgets import render_plotly, output_widget
import os
import matplotlib.pyplot as plt

# Tab label variable for easy reuse
RT_SEQ_TAB = "Reaction Times (sequence)"

#import model_core_new as model_core
import model_core_fwd_new_4 as model_core
import utilities
import utilities_2
import plotting

# Shiny App for the aCCE model

# Function to run trials and get data
def run_trials_get_data(lr, noise_base, no_transition_probs=0.95,
                        num_runs=1, bins=10,
                        extra_noise_r=None, extra_noise_uni=None, 
                        softmax_entropies=1.0, softmax_emp=1.0, timesteps_reach=None,
                        decay=0.0, timestep_bottle=10, timestep_stim=20,
                        res=1, sfn=0.01, div=0, dlr=0.03, prs=0.01, mod=None):
    if timesteps_reach is None:
        timesteps_reach = [100, 120]
    if isinstance(div, str):
        if not "v" in div:
            div = float(div)
    RTs, return_data, entropies = model_core.run_trials(lr, noise_base, no_transition_probs, 
                                    num_trials=num_runs, bins=bins, 
                                    b_entropies=softmax_entropies, b_emprobs=softmax_emp,
                                    timesteps_reach_shorter=timesteps_reach[0], timesteps_reach_longer=timesteps_reach[1],
                                    decay_par=decay, res=res, sfn=sfn, div=div, dlr=dlr, prs=prs,
                                    idxes_plot=[], mod=mod,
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
        #ui.output_plot("plot_infev")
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
    # @render.plot
    # def plot_infev():
    #     return plotting.plot_inf_event(trial_data)
        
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
    # Spinner CSS
    ui.tags.style('''
    .spinner {
      display: inline-block;
      width: 18px;
      height: 18px;
      border: 3px solid rgba(0,0,0,0.15);
      border-top-color: rgba(0,0,0,0.6);
      border-radius: 50%;
      animation: spin 1s linear infinite;
      vertical-align: middle;
    }
    @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
    .rt-status-small { font-size: 0.9rem; }
    .rt-summary-small { font-size: 0.95rem; }
    '''),
    ui.h1("aCCE Model: Plots"),
    ui.accordion(
        ui.accordion_panel("Basic Settings",
            ui.layout_column_wrap(
                ui.input_slider("lr", "Learning rate (lr):", min=0.001, max=0.1, value=0.01, step=0.001),
                ui.input_slider("noise_base", "Noise level (noise_base):", min=0, max=0.1, value=0.01, step=0.001),
                ui.input_slider("dlr", "Drift lr (dlr):", min=0.01, max=0.2, value=0.03, step=0.01),
                ui.input_slider("prs", "Drift prior sigma (prs):", min=0.01, max=0.2, value=0.01, step=0.01),
                ui.input_radio_buttons("div", "Drift (div):", choices={"0": "0", "0.02": "0.02", "0.05": "0.05",
                                        "0.1": "0.1", "v0.1": "var. 0.1", "v0.1_2": "var. 0.1 (2 steps)"}, selected="0"),
                ui.input_numeric("num_runs", "Number of runs:", value=1, min=1, max=100)
            )
        ),
        ui.accordion_panel("Advanced Settings",
            ui.layout_column_wrap(
                ui.input_slider("bins", "Number of bins:", min=2, max=200, value=100, step=1),
                ui.input_numeric("softmax_entropies", "Softmax value (entropies):", value=2, min=0.1, max=10, step=0.1),
                ui.input_numeric("softmax_emp", "Softmax value (HMM likelihoods):", value=0.1, min=0.1, max=10, step=0.1),
                ui.input_slider("timesteps_reach", "Timesteps for reach:", min=50, max=200, value=[100, 120], step=1),
                ui.input_slider("decay", "Decay parameter:", min=0, max=1.0, value=0.1, step=0.01),
                ui.input_slider("sfn", "FW model noise:", min=0, max=0.1, value=0.01, step=0.001),
                ui.input_slider("timestep_bottle", "Timesteps for bottle appearance:", min=0, max=100, value=0, step=1),
                ui.input_slider("timestep_stim", "Timesteps for stimulation/distractor:", min=0, max=100, value=50, step=1),
                ui.input_slider("res", "Resource budget:", min=0.1, max=10, value=1.0, step=0.1),
                ui.input_slider("no_transition_probs", "No-Transition prior (no_transition_probs):", min=0.5, max=1.0, value=0.95, step=0.01),
                ui.input_checkbox("sampling", "Use sampling for planning", value=False),
                ui.input_text("mod_base", "Additional specification (mod):", value="sbase")
            )
        )
    ),
    ui.input_action_button("calculate", "Calculate"),
    ui.input_action_button("store_data", "Store Data"),
    ui.navset_card_tab(
        ui.nav_panel("Reaction Times (old)",
            ui.layout_columns(
                output_widget("rt_plot"),
                ui.output_plot("rt_plot2"),
                ui.output_text("rt_summary")
            )
        ),
        # New RT sequence/tab (calculation on demand)
        ui.nav_panel(RT_SEQ_TAB,
            ui.layout_column_wrap(
                ui.layout_columns(
                    output_widget("rt_seq_plot"),
                    output_widget("rt_seq_plot2")
                ),
                # status+spinner beside the summary to save vertical space
                ui.layout_columns(
                    ui.div(ui.output_ui("rt_seq_status_ui"), style="width:260px;"),
                    ui.div(ui.output_text("rt_seq_summary"), style="flex:1; padding-left:12px;"),
                ),
                width="100%"
            )
        ),
        ui.nav_panel("Focus per Trial Configuration",
            ui.layout_column_wrap(
                *[card_plots_ui(f"trial_{i+1}", labels[i]) for i in trial_order],
                width="420px"
            )
        ),
        ui.nav_panel("Focus (Means)",
            ui.output_ui("means_ui") # Use the dynamically generated UI
        ),
        ui.nav_panel("Trial Progression",
                     ui.layout_column_wrap(
                *[card_progress_plots_ui(f"trial_progression_{i+1}", labels[i]) for i in trial_order],
                width="420px"
                )
        ),
        ui.nav_panel("Entropy Plots", ui.output_ui("entropies_ui")),
        id="main_tabs"
    )
)

# Actual server logic for the app

# Updated server function
def server(input, output, session):
    rt_data = reactive.Value(np.empty((8, 4)))
    res_data = reactive.Value(np.empty((8, 200, 24)))

    entropies = reactive.Value(np.empty(0))

    rts_seq_data = reactive.Value(np.empty(0))
    last_rts_filename = reactive.Value("")
    # flag to indicate RT sequence computation is running
    rts_computing = reactive.Value(False)

    #path = "Experiments-Data/"
    path = "Exp-Data/"
    test_base = "t_73_8_"
    mod_start = "t11"
    # TODO: Make this a potential input for the app?

    @reactive.effect
    @reactive.event(input.calculate, ignore_none=False)
    def _():
        filename = test_base
        if mod_start is not None:
            filename += mod_start
        mod_base = input.mod_base()
        if mod_base is not None and mod_base != "":
            filename += f"_{mod_base}_"
        if input.sampling():
            filename += f"sampling_"
        filename = utilities.get_file_name(filename,
                                           dlr_curr=input.dlr() , prs_curr=input.prs(), div_curr=input.div(),
                                           r_curr=input.res(), decay_par_curr=input.decay(),
                                           b_curr=input.softmax_entropies(), epb_curr=input.softmax_emp(),
                                             bins_curr=input.bins(), l_r_curr=input.lr(),
                                           no_transition_probs_curr=input.no_transition_probs(), sfn_curr=input.sfn(),
                                           noise_curr=input.noise_base(), timesteps_reach_shorter_curr=input.timesteps_reach()[0],
                                           timesteps_reach_longer_curr=input.timesteps_reach()[1],
                                           timestep_bottle_appearance_curr=input.timestep_bottle(),
                                           timestep_stim_curr=input.timestep_stim(), len_reps_curr=input.num_runs())

        try:
            data = np.load(path + filename + ".npz", allow_pickle=True)
            rt_d = data['rt_data']
            res_d = data['res_data']

            # entropies (and make sure they are empty if they are not loaded, so we don't have old data giving the wrong impression)
            try:
                ent_d = data['entropies']
            except KeyError:
                ent_d = np.empty(0)  

            print(f"Data loaded from {filename}")
        except FileNotFoundError:
            # Debug
            print(f"Debug: Data not found in {filename}")
            print(f"Data not found, running trials...")
            mod = mod_base if mod_base is not None else ""
            mod += "_sampling" if input.sampling() else ""
            rt_d, res_d, ent_d = run_trials_get_data(
                input.lr(), input.noise_base(), input.no_transition_probs(),
                dlr=input.dlr(), prs=input.prs(), div=input.div(),
                sfn=input.sfn(), res=input.res(),
                num_runs=input.num_runs(),
                bins=input.bins(),
                softmax_entropies=input.softmax_entropies(), 
                softmax_emp=input.softmax_emp(),
                timesteps_reach=input.timesteps_reach(),
                decay=input.decay(),
                timestep_bottle=input.timestep_bottle(), timestep_stim=input.timestep_stim(),
                mod=mod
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
        rt_data_ = rt_data()
        res_data_ = res_data()

        # # create a filename with the current settings
        filename = test_base
        if mod_start is not None:
            filename += mod_start
        if input.mod_base() is not None and input.mod_base() != "":
            filename += f"_{input.mod_base()}_"
        if input.sampling():
            filename += f"sampling_"
        filename = utilities.get_file_name(filename,
                                           dlr_curr=input.dlr() , prs_curr=input.prs(), div_curr=input.div(),
                                           r_curr=input.res(), decay_par_curr=input.decay(),
                                           b_curr=input.softmax_entropies(), epb_curr=input.softmax_emp(),
                                             bins_curr=input.bins(), l_r_curr=input.lr(),
                                           no_transition_probs_curr=input.no_transition_probs(), sfn_curr=input.sfn(),
                                           noise_curr=input.noise_base(), timesteps_reach_shorter_curr=input.timesteps_reach()[0],
                                           timesteps_reach_longer_curr=input.timesteps_reach()[1],
                                           timestep_bottle_appearance_curr=input.timestep_bottle(),
                                           timestep_stim_curr=input.timestep_stim(), len_reps_curr=input.num_runs())
        # keep base filename (without path/extension) for later RT computation
        filename_base = filename
        # with path etc.
        full_filename = path + filename_base + ".npz"

        # save the data
        if entropies() is not None and entropies().size > 0:
            np.savez(full_filename, rt_data=rt_data_, res_data=res_data_, entropies=entropies())
        else:
            np.savez(full_filename, rt_data=rt_data_, res_data=res_data_)
        print(f"Data saved to {full_filename}")

        # If we are currently on the RT sequence tab, attempt to compute/load the RT sequence
        try:
            sel = input.main_tabs()
        except Exception:
            sel = None
        if sel == RT_SEQ_TAB:
            # confirm model file exists (we just saved it so it should)
            file_uncompr = os.path.join(path, filename_base + "_all.npz")
            file_compr = os.path.join(path, filename_base + ".npz")
            if (os.path.exists(file_uncompr) or os.path.exists(file_compr)):
                try:
                    # compute and set computing flag so UI can show status
                    rts_computing.set(True)
                    RTs_seq = utilities_2.run_rts_over_time(filename_base, folder=path)
                    rts_seq_data.set(RTs_seq)
                    last_rts_filename.set(filename_base)
                    print("RTs sequence computed/loaded after storing model data.")
                    rts_computing.set(False)
                except Exception as e:
                    print("Error while computing RTs after store_data:", e)
                    rts_seq_data.set(np.empty(0))
                    rts_computing.set(False)
            else:
                print(f"Model file not found after saving? {full_filename}")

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
        # Ensure this runs whenever res_data, extra_plots or entropies changes
        data = res_data()
        plots = extra_plots()
        ent = entropies()

        # Register card_plots modules for individual trials
        for i in range(8):
            card_plots_server(
                f"trial_{i+1}",
                data=data,
                index=i
            )

        # Register card_progress_plots modules for trial progression UI (was missing)
        for i in range(8):
            card_progress_plots_server(
                f"trial_progression_{i+1}",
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

        # Register entropy plot modules when entropy data is available (was missing)
        # We depend on ent so this effect re-runs when entropies change and registers the servers then.
        try:
            if ent is not None and getattr(ent, 'size', 0) > 0:
                for i in range(8):
                    card_entropy_plots_server(
                        f"ent_plots_{i}",
                        entropies=ent,
                        index=i
                    )
        except Exception:
            # If anything goes wrong, don't break the UI registration of other modules
            pass

    # -- Reaction Times (sequence): compute/load automatically when the sequence tab is selected or when parameters change while on that tab --
    @reactive.effect
    def compute_rts_on_tab():
        # Compute RTs when the sequence tab is selected, but only if the model data file exists.
        try:
            sel = input.main_tabs()
        except Exception:
            sel = None
        if sel != RT_SEQ_TAB:
            return

        # Build filename like above
        filename = test_base
        if mod_start is not None:
            filename += mod_start
        mod_base = input.mod_base()
        if mod_base is not None and mod_base != "":
            filename += f"_{mod_base}_"
        if input.sampling():
            filename += f"sampling_"
        filename = utilities.get_file_name(filename,
                                           dlr_curr=input.dlr() , prs_curr=input.prs(), div_curr=input.div(),
                                           r_curr=input.res(), decay_par_curr=input.decay(),
                                           b_curr=input.softmax_entropies(), epb_curr=input.softmax_emp(),
                                             bins_curr=input.bins(), l_r_curr=input.lr(),
                                           no_transition_probs_curr=input.no_transition_probs(), sfn_curr=input.sfn(),
                                           noise_curr=input.noise_base(), timesteps_reach_shorter_curr=input.timesteps_reach()[0],
                                           timesteps_reach_longer_curr=input.timesteps_reach()[1],
                                           timestep_bottle_appearance_curr=input.timestep_bottle(),
                                           timestep_stim_curr=input.timestep_stim(), len_reps_curr=input.num_runs())

        # Check that model data exists before attempting the RT sequence calculation
        file_uncompr = os.path.join(path, filename + "_all.npz")
        file_compr = os.path.join(path, filename + ".npz")
        if not (os.path.exists(file_uncompr) or os.path.exists(file_compr)):
            print(f"Model data not found for {filename}. Skipping RT sequence computation until model data exists.")
            rts_seq_data.set(np.empty(0))
            return

        # Only compute if we don't have data or the filename changed
        if rts_seq_data() is not None and rts_seq_data().size != 0 and last_rts_filename() == filename:
            # already computed for this setting
            return

        print(f"Computing/loading RTs sequence for {filename} ...")
        try:
            rts_computing.set(True)
            RTs_seq = utilities_2.run_rts_over_time(filename, folder=path)
            rts_seq_data.set(RTs_seq)
            last_rts_filename.set(filename)
            print("RTs sequence computation/loads finished.")
            rts_computing.set(False)
        except Exception as e:
            print("Error while computing RTs:", e)
            rts_seq_data.set(np.empty(0))
            rts_computing.set(False)

    @output
    @render_plotly
    def rt_seq_plot():
        RTs_seq = rts_seq_data()
        fig = go.Figure()
        if RTs_seq is None or RTs_seq.size == 0:
            fig.add_annotation(text="No RT data available. Select the 'Reaction Times (sequence)' tab to compute.", x=0.5, y=0.5, showarrow=False)
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            return fig

        t_stim = list(range(RTs_seq.shape[0]))
        # overall aCCE
        fig.add_trace(go.Scatter(x=t_stim, y=RTs_seq[:,0], mode='lines+markers', name='Overall aCCE'))
        # aCCE Upright / Upside-Down if available
        try:
            fig.add_trace(go.Scatter(x=t_stim, y=(RTs_seq[:,7] - RTs_seq[:,5]), mode='lines', name='aCCE Upright', line=dict(color='gold')))
            fig.add_trace(go.Scatter(x=t_stim, y=(RTs_seq[:,8] - RTs_seq[:,6]), mode='lines', name='aCCE Upside-Down', line=dict(color='darkorange')))
        except Exception:
            pass
        fig.update_layout(xaxis_title='Timestep of Stimulation', yaxis_title='Simulated aCCE (Response Time difference)', yaxis=dict(range=[0, int(max(21, float(np.nanmax(RTs_seq[:,0])) * 1.1))]))
        return fig

    @output
    @render_plotly
    def rt_seq_plot2():
        RTs_seq = rts_seq_data()
        fig = go.Figure()
        if RTs_seq is None or RTs_seq.size == 0:
            fig.add_annotation(text="No RT data available. Select the 'Reaction Times (sequence)' tab to compute.", x=0.5, y=0.5, showarrow=False)
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            return fig

        t_stim = list(range(RTs_seq.shape[0]))
        mean_cong = RTs_seq[:,1]
        mean_incong = RTs_seq[:,2]
        # shaded area between congruent and incongruent means (aCCE area)
        fig.add_trace(go.Scatter(x=t_stim + t_stim[::-1], y=list(mean_cong) + list(mean_incong[::-1]), fill='toself', fillcolor='rgba(128,128,128,0.3)', line=dict(color='rgba(255,255,255,0)'), showlegend=True, name='aCCE (area)'))
        # mean lines
        fig.add_trace(go.Scatter(x=t_stim, y=mean_cong, mode='lines+markers', name='Mean RT Congruent', line=dict(color='green')))
        fig.add_trace(go.Scatter(x=t_stim, y=mean_incong, mode='lines+markers', name='Mean RT Incongruent', line=dict(color='red')))
        # try to add std bands if available
        try:
            std_cong = RTs_seq[:,9]
            std_incong = RTs_seq[:,10]
            fig.add_trace(go.Scatter(x=t_stim + t_stim[::-1], y=list(mean_cong + std_cong) + list((mean_cong - std_cong)[::-1]), fill='toself', fillcolor='rgba(0,128,0,0.15)', line=dict(color='rgba(255,255,255,0)'), showlegend=False))
            fig.add_trace(go.Scatter(x=t_stim + t_stim[::-1], y=list(mean_incong + std_incong) + list((mean_incong - std_incong)[::-1]), fill='toself', fillcolor='rgba(255,0,0,0.15)', line=dict(color='rgba(255,255,255,0)'), showlegend=False))
        except Exception:
            pass
        fig.update_layout(xaxis_title='Timestep of Stimulation', yaxis_title='Response Time (RT)')
        try:
            y_min = 65
            y_max = int(max(180, float(np.nanmax(RTs_seq[:,[1,2]])) * 1.1))
            fig.update_yaxes(range=[y_min, y_max])
        except Exception:
            pass
        return fig

    @output
    @render.text
    def rt_seq_summary():
        RTs_seq = rts_seq_data()
        if RTs_seq is None or RTs_seq.size == 0:
            return "No RT data available. Select the 'Reaction Times (sequence)' tab to compute."
        # basic summary
        overall_acce_max = float(np.nanmax(RTs_seq[:,0]))
        mean_congruent = float(np.nanmean(RTs_seq[:,1]))
        mean_incongruent = float(np.nanmean(RTs_seq[:,2]))
        return f"Max overall aCCE: {overall_acce_max:.2f}; Mean RT congruent: {mean_congruent:.2f}; Mean RT incongruent: {mean_incongruent:.2f}"

    @output
    @render.ui
    def rt_seq_status_ui():
        # Show computing spinner + status (as UI) or guidance
        if rts_computing():
            return ui.div(
                ui.tags.div(class_="spinner"),
                ui.tags.span(" Computing RT sequence... please wait.", class_="rt-status-small", style="margin-left:8px;"),
                style="display:flex; align-items:center;"
            )
        RTs_seq = rts_seq_data()
        if RTs_seq is None or RTs_seq.size == 0:
            return ui.div(ui.tags.span("No RT data available. Generate model data (Calculate) and Store Data, or place a matching .npz file in Exp-Data/.", class_="rt-status-small"))
        return ui.div(ui.tags.span(f"RT sequence ready (loaded for: {last_rts_filename()}).", class_="rt-status-small"))


    # Provide accessors for old-style RT tab
    def get_rt_data():
        return rt_data()

    def get_res_data():
        return res_data()

    # Reaction time table for plotly boxplot (old tab)
    def get_rt_df():
        RTs = get_rt_data()
        # congruent and incongruent trials
        is_congr = np.array([utilities.is_congruent(trial) for trial in RTs[:,1:]])

        congruent_rts = RTs[:,0][is_congr]
        incongruent_rts = RTs[:,0][~is_congr]
        rts_table_simple = pd.DataFrame({
                "Condition": ["Congruent"] * len(congruent_rts) + ["Incongruent"] * len(incongruent_rts),
                "RT": np.concatenate([congruent_rts, incongruent_rts])
        })
        return rts_table_simple

    def get_rt_df_2():
        RTs = get_rt_data()
        is_congr = np.array([utilities.is_congruent(trial) for trial in RTs[:,1:]])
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
        mean_rt_congruent = np.mean(data[data["Condition"] == "Congruent"]["RT"]) if not data[data["Condition"] == "Congruent"].empty else float('nan')
        mean_rt_incongruent = np.mean(data[data["Condition"] == "Incongruent"]["RT"]) if not data[data["Condition"] == "Incongruent"].empty else float('nan')
        diff = mean_rt_incongruent - mean_rt_congruent if (not np.isnan(mean_rt_congruent) and not np.isnan(mean_rt_incongruent)) else float('nan')
        return f"Mean RT Congruent: {mean_rt_congruent:.2f}, Mean RT Incongruent: {mean_rt_incongruent:.2f};\tMean difference: {diff:.2f}"

    @output
    @render.plot
    def rt_plot2():
        data = get_rt_df_2()
        fig, ax = plt.subplots()
        try:
            x1 = [0.2, 0.8]
            y1 = [np.mean(data[data["Condition"] == "Congruent Upright"]["RT"]), np.mean(data[data["Condition"] == "Incongruent Upright"]["RT"]) ]
            yerr1 = [np.std(data[data["Condition"] == "Congruent Upright"]["RT"]), np.std(data[data["Condition"] == "Incongruent Upright"]["RT"]) ]
            ax.errorbar(x1, y1, yerr=yerr1, fmt='d-', label="Upright")
        except Exception:
            pass
        try:
            x2 = [0.203, 0.803]
            y2 = [np.mean(data[data["Condition"] == "Congruent Upside-Down"]["RT"]), np.mean(data[data["Condition"] == "Incongruent Upside-Down"]["RT"]) ]
            yerr2 = [np.std(data[data["Condition"] == "Congruent Upside-Down"]["RT"]), np.std(data[data["Condition"] == "Incongruent Upside-Down"]["RT"]) ]
            ax.errorbar(x2, y2, yerr=yerr2, fmt='d-', label="Upside-Down")
        except Exception:
            pass
        ax.legend(title="Bottle Orientation")
        ax.set_ylabel("RT")
        ax.set_xticks([0.2, 0.8])
        ax.set_xticklabels(["Congruent", "Incongruent"])
        return fig

# App Definition
app = App(app_ui, server)