
# Core parts of the aCCE model

import numpy as np
import scipy.stats as stats

OFF = 0
LEFT = 1
RIGHT = 2
THUMB = 1
INDEX = 2
UPRIGHT = 1
UPSIDE_DOWN = -1

def _mod_parts(mod):
    return mod.split("_") if mod else []

def _has_mod(mod, token):
    return mod is not None and token in mod

def _part_containing(parts, token):
    return next((part for part in parts if token in part), None)

def _value_after(parts, token):
    return next((parts[i + 1] for i in range(len(parts) - 1) if token in parts[i]), None)

def normalize(matrix, type="rowwise"):
    if type == "rowwise":
        m = matrix / matrix.sum(axis=1)
        m[np.isnan(m)] = 0
        return m
    elif type == "columnwise":
        m = matrix / matrix.sum(axis=0)
        m[np.isnan(m)] = 0
        return m

# Convert a value to a one-hot vector
def to_one_hot(value):
    if value == LEFT:
        return np.array([1,0])
    elif value == RIGHT:
        return np.array([0,1])
    else:
        return np.array([0,0])

# Determine whether the stimulation and distractor light in this trial are congruent
# takes a vector: trial: [bottle_orientation, stimulation, distractor]
# returns True or False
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

# movement of the hand: position and distance
def motion_dynamics(t=0, k=0.12, timesteps=150, max_hand_distance=10):
    return max_hand_distance / (1 + np.exp(-k * (t - (timesteps/2))))

def get_next_position_differential(x_current, max_hand_distance=10, k=0.12):
    """
    Use the derivative of the logistic function to predict next position
    """
    # The derivative of the logistic function is: dx/dt = k * x * (1 - x/max_hand_distance)
    dx_dt = k * x_current * (1 - x_current/max_hand_distance)

    # For discrete timesteps: x(t+1) ≈ x(t) + dx/dt
    return x_current + dx_dt

def get_next_orientation_direct(orientation_current, target_orientation, start_orientation=0.5,
                               k_orient=0.1, timesteps=150, t_current=None):
    """
    Get next orientation directly from current orientation using orientation dynamics.
    This approach treats orientation as following its own logistic-like dynamics.

    Args:
        orientation_current: Current hand orientation
        target_orientation: Target orientation to reach
        start_orientation: Starting orientation
        k_orient: Rate parameter for orientation change
        timesteps: Total timesteps for the movement
        t_current: Current time (estimated if None)
    """
    # If time not provided, estimate based on how far along we are in orientation change
    if t_current is None:
        # Estimate progress: how far from start toward target
        if abs(target_orientation - start_orientation) > 1e-6:
            progress = (orientation_current - start_orientation) / (target_orientation - start_orientation)
            progress = np.clip(progress, 0, 1)
            # Convert progress to time using inverse logistic
            if progress > 0.001 and progress < 0.999:
                t_current = (timesteps/2) - (1/k_orient) * np.log((1/progress) - 1)
            else:
                t_current = 0 if progress <= 0.001 else timesteps
        else:
            t_current = 0

    # Calculate next time
    t_next = t_current + 1

    # Use logistic function for orientation: orientation follows same dynamics as position
    orientation_range = target_orientation - start_orientation
    orientation_next = start_orientation + orientation_range / (1 + np.exp(-k_orient * (t_next - (timesteps/2))))

    return orientation_next

# orientation of the hand
def get_orientation_simple(x,current_grasp_orient = None, start_orientation = 0.5, d_goal=10, x_b = 0): #??
    # get the mean for the current orientation during reach mu_0 for the current orientation, depending on the position x
    # should rise from start_orientation to current_grasp_orient when x goes from 0 to 1 ... or rather to the end
    mu_0 = start_orientation + (x/d_goal) * (current_grasp_orient - start_orientation)

    return mu_0

# new version, taking into account the bottle might appear after we have started reaching, and only change orientation then
def get_orientation_combined(t, x, current_grasp_orient=None, k=0.1, start_orientation=0.5, t_bottle=0, x_start=0, d_goal=10, timesteps_reach=100):
    if t < t_bottle:
        return start_orientation
    else:
        x_prime = (x - x_start) + x_start / (1 + np.exp(-k * ((t - t_bottle) - ((timesteps_reach - t_bottle)/2))))
        mu_0 = start_orientation + (x_prime/d_goal) * (current_grasp_orient - start_orientation)
        return mu_0

def softmax_vals(x, b):
    # softmax function with normalization trick and base b, for 1D vectors
    logits = b * np.asarray(x)
    e_x = np.exp(logits - np.max(logits))
    return e_x/e_x.sum()

# model updating
def update_binned_distributions(dist_now, dist_goal, w_e, lr):
    # update the binned distribution with general learning rate lr and (focus) weight depending on current event w_e
    dist = dist_now * (1-lr) + lr * (dist_now * (1-w_e) + w_e * dist_goal)
    dist = np.clip(dist, 1e-3, None)
    return dist

def stdev_from_density(density, support=None, support_min=0.0, support_max=1.0, ddof=0, sample_size=None):
    """
    Compute the standard deviation of a binned density.

    Behavior:
    - For a 1D density (B,) the function returns the standard deviation of the density over the implicit support points.
    - For multidimensional densities (..., B) all axes except the last are aggregated (summed) and
      the resulting 1D density is used to compute a single scalar standard deviation. This allows calls like
      stdev_from_density(traj_div_dens) where traj_div_dens has shape (num_events, B) to return a single value.

    Parameters:
    - density: 1D array of length B or an array with any shape whose last axis is the bins (e.g. (T, B)).
      Values can be probabilities or counts.
    - support: optional 1D array with the support positions (length B). If None, centers are created with
      linspace(support_min, support_max, B).
    - support_min, support_max: bounds used to generate centers when support is None.
    - ddof: degrees of freedom used only if sample_size is provided (default 0: population variance).
    - sample_size: optional; when provided together with ddof>0 a Bessel-like correction is applied to variance.

    Returns:
    - float: standard deviation (scalar)

    Notes:
    - If the aggregated density sum is zero, 0.0 is returned.
    - The function normalizes the density internally if it is not already normalized.
    """
    dens = np.asarray(density, dtype=float)
    if dens.size == 0:
        return 0.0

    # If input has more than one dimension, aggregate over all axes except the last
    if dens.ndim > 1:
        axes = tuple(range(dens.ndim - 1))
        agg = dens.sum(axis=axes)
    else:
        agg = dens

    B = agg.shape[-1]

    # build support (centers)
    if support is None:
        centers = np.linspace(support_min, support_max, B)
    else:
        centers = np.asarray(support, dtype=float)
        if centers.ndim != 1 or centers.shape[0] != B:
            raise ValueError("support must be a 1D array with the same length as the number of bins")

    s = agg.sum()
    if s == 0:
        return 0.0

    p = agg / s

    # compute mean and variance (population form)
    mean = np.sum(p * centers)
    var = np.sum(p * (centers - mean) ** 2)

    # optional sample-size correction (Bessel-like)
    if sample_size is not None and ddof > 0:
        if sample_size - ddof <= 0:
            raise ValueError("sample_size must be larger than ddof")
        var = var * (sample_size / (sample_size - ddof))

    return float(np.sqrt(var))


num_events = 5

# Mappings of stimulated finger to distractor side (depending on event)
M_even = np.array([[0.5,0.5],[0.5,0.5]])
M_default = np.array([[0.7,0.3],[0.3,0.7]])
M_reach = M_even
M_upright = np.array([[1.0,0.0],[0.0,1.0]])
M_upsidedown = np.array([[0.0,1.0],[1.0,0.0]])
M_grasp = M_default
M_idle = M_even
M_transport = M_even
M_putdown = M_default

W_vis = np.array([[0.1,0.1],[0.1,0.1]])
W_tac = np.ones((2,2))
alpha_lr = 0.05 # 0.05 # learning rate for visuotactile integration/response times
alpha_lr_base = alpha_lr

threshold = 0.9
threshold_base = threshold

# grasp orientation depending on bottle orientation
orient_grasp_upright = 1
orient_grasp_down = 0

def _binned_peaked_density(peak, sigma, bins):
    # If sigma is 0 or None, just return a single peak
    if sigma is None or sigma <= 0.0:
        dens = np.zeros(bins)
        peak_bin = max(0, min(int(peak * bins), bins - 1))
        dens[peak_bin] = 1.0
        return dens
    centers = np.linspace(0.0, 1.0, bins)
    p_target = np.exp(-0.5 * ((centers - peak) / sigma) ** 2)
    p_target /= p_target.sum()
    return p_target

def _binned_density_two_peaks(peak1, peak2, sigma, bins):
    centers = np.linspace(0.0, 1.0, bins)
    if sigma is None or sigma <= 0.0:
        dens = np.zeros(bins)
        peak1_bin = max(0, min(int(peak1 * bins), bins - 1))
        peak2_bin = max(0, min(int(peak2 * bins), bins - 1))
        dens[peak1_bin] += 0.5
        dens[peak2_bin] += 0.5
        return dens
    p_target = np.exp(-0.5 * ((centers - peak1) / sigma) ** 2) + np.exp(-0.5 * ((centers - peak2) / sigma) ** 2)
    p_target /= p_target.sum()
    return p_target

def get_up_down_priors(s_priors, bins):
    dens_upright = _binned_peaked_density(1.0, s_priors, bins)
    dens_updown = _binned_peaked_density(0.0, s_priors, bins)
    return dens_upright, dens_updown

def get_goal_grasp_prior(s_priors, bins):
    return _binned_density_two_peaks(0, 1, s_priors, bins)

def get_init_and_goal_priors_with_traj(s_priors, bins):
    goal_dens_upright, goal_dens_down = get_up_down_priors(s_priors, bins)
    dist_orient_goal_grasp_prior = get_goal_grasp_prior(s_priors, bins)

    goal_dens_start = goal_dens_down.copy()
    goal_dens_end = goal_dens_upright.copy()
    goal_dens_object = _binned_peaked_density(0.5, s_priors, bins)
    init_goals = np.zeros((num_events, 3, bins))
    init_goals[0,0] = 1/bins * np.ones((bins))
    init_goals[1,0] = 1/bins * np.ones((bins))
    init_goals[2,0] = dist_orient_goal_grasp_prior.copy()
    init_goals[3,0] = dist_orient_goal_grasp_prior.copy()
    init_goals[4,0] = goal_dens_upright.copy()
    init_goals[0,1] = goal_dens_start.copy()
    init_goals[1,1] = goal_dens_start.copy()
    init_goals[2,1] = goal_dens_object.copy()
    init_goals[3,1] = goal_dens_object.copy()
    init_goals[4,1] = goal_dens_end.copy()
    init_goals[0,2] = goal_dens_object.copy()
    init_goals[1,2] = goal_dens_object.copy()
    init_goals[2,2] = goal_dens_object.copy()
    init_goals[3, 2] = goal_dens_end.copy()
    init_goals[4, 2] = goal_dens_end.copy()

    dist_goals = np.zeros((num_events, 3, bins))
    dist_goals[0,0] = 1/bins * np.ones((bins))
    dist_goals[1,0] = 1/bins * np.ones((bins))
    dist_goals[2,0] = dist_orient_goal_grasp_prior.copy()
    dist_goals[3,0] = goal_dens_upright.copy()
    dist_goals[4,0] = goal_dens_upright.copy()
    dist_goals[0,1] = goal_dens_start.copy()
    dist_goals[1,1] = goal_dens_start.copy()
    dist_goals[2,1] = goal_dens_object.copy()
    dist_goals[3,1] = goal_dens_end.copy()
    dist_goals[4,1] = goal_dens_end.copy()
    dist_goals[0,2] = goal_dens_object.copy()
    dist_goals[1,2] = goal_dens_object.copy()
    dist_goals[2, 2] = goal_dens_end.copy()
    dist_goals[3, 2] = goal_dens_end.copy()
    dist_goals[4, 2] = goal_dens_end.copy()

    return init_goals, dist_goals


# Go through the model for one condition with given parameters

def run_trials(l_r, noise, num_trials=1, bins=10, b_entropies=1.0,
                timesteps_reach_shorter=100, timesteps_reach_longer=120, decay_par=0.0,
               timestep_bottle_appearance=10, timestep_stim=20, res=1, mod = None, idxes_plot = None, figures_folder=None,
               sfn = None, div = 0, dlr = 0.2, prs = "noprs", timesteps_transport=100):

    timesteps = max(timesteps_reach_shorter, timesteps_reach_longer) + timesteps_transport
    timesteps_base = timesteps

    s_priors = noise
    # For Ablations and modifications
    parts = _mod_parts(mod)
    # thr_Inf removes motor uncertainty from resource allocation.
    motor_uncertainty_threshold = None
    if "thr" in parts:
        threshold_index = parts.index("thr") + 1
        if parts[threshold_index] == "simple":
            threshold_index += 1
        motor_uncertainty_threshold = float(parts[threshold_index])

    goal_dens_upright, goal_dens_down = get_up_down_priors(s_priors, bins)
    init_goals, dist_goals = get_init_and_goal_priors_with_traj(s_priors, bins)
    goal_dens_end = goal_dens_upright.copy()
    goal_dens_object = _binned_peaked_density(0.5, s_priors, bins)


    d_goal = 10 # distance to goal object
    timesteps = timesteps_base

    start_orientation = 0.7 # starting orientation of the hand

    trials = np.zeros((2*2*2,3))
    b_orient = [UPRIGHT, UPSIDE_DOWN]
    stim = [THUMB, INDEX]
    distr = [LEFT, RIGHT]
    for i in range(2):
        for j in range(2):
            for l in range(2):
                trials[i*4 + j*2 + l] = [b_orient[i], stim[j], distr[l]]

    if num_trials > 1:
        if not (mod is not None and "sample_each_step" in mod):
            trials = np.tile(trials, (num_trials, 1))

    # collection of trial data
    trial_datasets = np.zeros((len(trials), timesteps, 24))

    RTs = np.zeros((len(trials),4))

    entropies_all = np.zeros((len(trials), timesteps, num_events, 3))


    # Run the simulation separately, and then just use the data later ...
    # get the distance/position
    x_upright = np.zeros(timesteps_reach_shorter + timesteps_transport)
    x_up_down = np.zeros(timesteps_reach_longer + timesteps_transport)
    for t in range(timesteps_reach_shorter + timesteps_transport):
        if t < timesteps_reach_shorter:
            x_upright[t] = motion_dynamics(t=t, timesteps=timesteps_reach_shorter, max_hand_distance=d_goal)
        else:
            x_upright[t] = motion_dynamics(t=t - timesteps_reach_shorter, timesteps=timesteps_transport,
                                           max_hand_distance=d_goal) + d_goal
    for t in range(timesteps_reach_longer + timesteps_transport):
        if t < timesteps_reach_longer:
            x_up_down[t] = motion_dynamics(t=t, timesteps=timesteps_reach_longer, max_hand_distance=d_goal)
        else:
            x_up_down[t] = motion_dynamics(t=t - timesteps_reach_longer, timesteps=timesteps_transport,
                                           max_hand_distance=d_goal) + d_goal
    # get the orientation
    o_upright = np.zeros(timesteps_reach_shorter + timesteps_transport)
    o_up_down = np.zeros(timesteps_reach_longer + timesteps_transport)
    orient_goal_up = start_orientation
    orient_goal_d = start_orientation
    x_b_up = x_upright[timestep_bottle_appearance]
    x_b_d = x_up_down[timestep_bottle_appearance]
    for t in range(timesteps_reach_shorter + timesteps_transport):
        if t == timestep_bottle_appearance:
            orient_goal_up = orient_grasp_upright
        if t < timesteps_reach_shorter:
            o_upright[t] = get_orientation_combined(t=t, x=x_upright[t], d_goal=d_goal,
                                                    current_grasp_orient=orient_goal_up, start_orientation=start_orientation,
                                                    t_bottle=timestep_bottle_appearance, x_start=x_b_up,
                                                    timesteps_reach=timesteps_reach_shorter)
        else:
            o_upright[t] = get_orientation_simple(x=x_upright[t]-d_goal, current_grasp_orient=orient_grasp_upright,
                                                  start_orientation=orient_grasp_upright)
    for t in range(timesteps_reach_longer + timesteps_transport):
        if t == timestep_bottle_appearance:
            orient_goal_d = orient_grasp_down
        if t < timesteps_reach_longer:
            o_up_down[t] = get_orientation_combined(t=t, x=x_up_down[t], d_goal=d_goal,
                                                    current_grasp_orient=orient_goal_d, start_orientation=start_orientation,
                                                    t_bottle=timestep_bottle_appearance, x_start=x_b_d,
                                                    timesteps_reach=timesteps_reach_longer)
        else:
            o_up_down[t] = get_orientation_simple(x=x_up_down[t]-d_goal, current_grasp_orient=orient_grasp_upright,
                                                  start_orientation=orient_grasp_down)
    # Hand trajectory/angle: below (online)

    # Check if the drift ('divergence') is variable or constant in each timestep
    variable_div = False
    div_base = div
    if (mod and "variable_div" in mod):
        variable_div = True
        divs = [div_base, -div_base]
    if (isinstance(div, str) and 'v' in div):
        variable_div = True
        # get just the number part if it's a string, and 'steps' if there are several
        if "_" in div:
            # Randomly sample from +/- 0 to div in several steps, indicated by the end of the string
            # (for _2, this should be div, div/2, -div/2, -div, etc.)
            div_parts_ = div.split("_")
            div_base = float(div_parts_[0].replace("v", ""))
            len_div_part = int(div_parts_[1])
            divs = []
            for i in range(len_div_part):
                divs.append(div_base * ( (len_div_part - i) / len_div_part))
                divs.append(-div_base * ( (len_div_part - i) / len_div_part))
        else:
            div_base = float(div_base.replace('v', ''))
            divs = [div_base, -div_base]

    def dist_goal(k,l):
        # return the values for the goal distributions, for the component l (init, dynamics, outcome), and event k
        # for dynamics, again determine goal based on whether k is the current event (-> towards observation)
        # or not (-> toward upcoming init)
        if l == 0:
            return init_goals[k]
        elif l == 1:
            if current_event != k:
                assert(k > current_event)# (might still be called even if there's nothing?)
                return init_dist[k]
            else:
                return obs_dens_pi[0:num_dims]
        elif l == 2:
            return dist_goals[k]
        else:
            return None
    def dist_values(k, l):
        # return the values for the distributions, for the component l (init, dynamics, outcome), and event k
        if l == 0:
            return init_dist[k]
        elif l == 1:
            return dist_d[k]
        elif l == 2:
            return outc_dist[k]
        else:
            return None


    # Go through each trial
    for trial_idx, trial in enumerate(trials):

        # print("Trial ", trial_idx + 1,": ", trial)

        # for reproducibility
        np.random.seed(trial_idx)

        bottle_orient_now = trial[0]
        stimulation_now = trial[1]
        distractor_now = trial[2]

        timesteps_reach = timesteps_reach_shorter if bottle_orient_now == UPRIGHT else timesteps_reach_longer
        timesteps = timesteps_reach + timesteps_transport

        # To save some plots for one single trial (as examples)
        if idxes_plot and trial_idx in idxes_plot:
            all_plot_data = np.zeros((5, 3, len(dist_goals[0]), timesteps, bins))

        # (Re-)set distractor, stimulation and bottle presence
        distractor = np.array([0,0])

        stimulation = OFF

        bottle = OFF
        bottle_present = False

        start_orientation = 0.7
        orient_goal = start_orientation # default, before bottle appearance

        response = OFF

        # Inititalizing distributions
        # response side and response densities
        P_S = np.array([0.5,0.5])
        P_R = np.array([0.5,0.5])

        # focus weights
        F = np.zeros(num_events) + 1.0/num_events

        # Starting init goal and outcome goal densities
        dist_orient_goal_grasp_prior = get_goal_grasp_prior(s_priors, bins)
        dist_goals[2,0] = dist_orient_goal_grasp_prior
        dist_goals[2,1] = goal_dens_object
        dist_goals[3,0] = goal_dens_upright
        dist_goals[3,1] = goal_dens_end
        init_goals[2,0] = dist_goals[2,0].copy()
        init_goals[3,0] = dist_goals[2,0].copy()

        # (Re-)set init goals and outcome goals regarding orientation (before bottle appearance)
        init_goals[2,0] = dist_orient_goal_grasp_prior.copy()
        init_goals[3,0] = dist_orient_goal_grasp_prior.copy()
        dist_goals[2,0] = dist_orient_goal_grasp_prior.copy()
        dist_goals[1,0] = dist_orient_goal_grasp_prior.copy()

        # Initial (prior) event densities
        num_dims = 3
        prior_dist_start = np.ones((num_dims, bins)) * (1/bins)
        init_dist = np.ones((num_events, num_dims, bins)) * (1/bins)
        outc_dist = np.ones((num_events, num_dims, bins)) * (1/bins)
        dist_d = np.ones((num_events, num_dims, bins)) * (1/bins)

        # save trial data
        trial_data = []

        # some defaults for the state
        actual_state_start = np.array([0.5, # start with the orientation 'halfway around'
                                       0,   # at start position
                                       0.5, # angled forward - here parameterized at one-half
                                       0.5, # bottle hasn't appeared yet ...
                                       0.5, # bottle at bottle start position, halfway to the end
                                       1,   # final goal orientation - upright
                                       1    # final goal distance, at the end
                                       ])
        actual_state = actual_state_start

        # actual movement data for this trial
        x_all = x_upright if bottle_orient_now == UPRIGHT else x_up_down
        o_all = o_upright if bottle_orient_now == UPRIGHT else o_up_down

        current_event = 0 # None

        # Initialise trajectory/drift estimation density
        obs_div_last = 0.5
        traj_div_dens = np.zeros((num_events, bins))
        if idxes_plot and trial_idx in idxes_plot:
             traj_div_dens_all = np.zeros((timesteps, bins))

        # Adjust evidence accumulation parameters
        alpha_lr = alpha_lr_base
        if _has_mod(mod, "_lra"):
            try:
                lra = _value_after(parts, "lra")
                alpha_lr = float(lra)
            except:
                pass
        threshold = threshold_base
        if _has_mod(mod, "threshold_"):
            try:
                threshold_part = _value_after(parts, "threshold")
                threshold = float(threshold_part)
            except:
                pass

        # Prior for the drift estimation density (-> motor uncertainty)
        prior_s_div = None if prs == "noprs" else prs
        if _has_mod(mod, "prs"):
            if "noprs" in mod:
                prior_s_div = None
            else:
                part = _part_containing(parts, "prs")
                if part:
                    try:
                        prior_s_div = float(part.replace('prs', ''))
                    except:
                        pass
        if prior_s_div is not None:
            # if we move the prior around a different 'center' point (peak) ...
            if _has_mod(mod, "_dp"):
                part_ = next(part for part in parts if part.startswith("dp"))
                prior_div_m = float(part_.replace("dp", ""))
            else:
                prior_div_m = 0.5
            prior_div_dens = _binned_peaked_density(prior_div_m, prior_s_div, bins)
            traj_div_dens = prior_div_dens

        # Go through the trial, each timestep
        for t in range(timesteps):

            # Set stimulation and visual distractor
            if t == timestep_stim:
                distractor = to_one_hot(distractor_now)
                stimulation = to_one_hot(stimulation_now)

            # Movement - observation
            # hand orientation
            if t >= timesteps_reach:
                start_orientation = orient_grasp_upright if bottle == UPRIGHT else orient_grasp_down
                orient_goal = orient_grasp_upright
            else:
                if bottle_present:
                    orient_goal = orient_grasp_upright if bottle == UPRIGHT else orient_grasp_down

            # actual (simulated) state (of the hand)
            actual_state[0] = o_all[t]
            x_actual = x_all[t]
            actual_state[1] = x_actual/(2*d_goal)

            # Trajectory: using the drift, during reach
            if t > 0 and t < timesteps_reach:
                div = div_base
                # if we have a variable drift, sample randomly from the possibilities
                if variable_div:
                    div = np.random.choice(divs)
                if mod and ("driftrev" in mod or "drrev" in mod):
                    if current_event != 1:
                        div = 0
            else:
                div = 0


            # Actual trajectory with drift and corrective motor action

            peak_traj_div = np.argmax(traj_div_dens) / (bins - 1)
            expected_div_past = peak_traj_div - 0.5
            if t >= timesteps_reach:
                # hand moves to the right
                actual_state[2] = 1.0
                expected_correction = (obs_div_last - 1.0) + expected_div_past
            else:
                # reach: hand (should be) moving forward
                expected_correction = (obs_div_last - 0.5) + expected_div_past
            if mod and "recon_base" in mod:
                # No scaling by focus
                div_corrected_part = expected_correction
            else:
                F_event = F[current_event]
                if mod and "traj04_2" in mod:
                    if t < timesteps_reach:
                        F_event = F[1] # reach
                    elif t == timesteps_reach:
                        F_event = F[2] # grasp (here just the actual time point?)
                    else:
                        F_event = F[3] # transport
                div_corrected_part = expected_correction * F_event
            # The actual current trajectory (before noise)
            div_next = actual_state[2] + div - div_corrected_part
            actual_state[2] = div_next

            if t == timestep_bottle_appearance:
                actual_state[3] = max(0,min(1, bottle_orient_now))
            if t > timesteps_reach:
                actual_state[3] = actual_state[0] # same orientation as the hand
                actual_state[4] = x_actual/(2*d_goal)

            # observation with noise
            dim_obs = len(actual_state)
            noise_obs = np.zeros(dim_obs)

            if isinstance(noise, (int, float)):
                noise_ = noise
                extra_noise = None
            else:
                noise_ = noise[0]
                extra_noise = [noise[1], noise[2]]
            noise_obs[:] = noise_

            # add noise to the observation
            obs_pi = actual_state + np.random.normal(0, noise_obs)

            if extra_noise is not None and t < timesteps_reach:
                if extra_noise[0] is not None:
                    obs_pi[2] += np.random.normal(0, extra_noise[0])
                if extra_noise[1] is not None:
                    obs_pi[2] += -np.abs(np.random.normal(0, extra_noise[1]))

            # make sure observation is within the bounds
            obs_pi = np.clip(obs_pi, 0, 1)

            # if bottle appeared - set goal densities
            if not bottle_present and(actual_state[3] == 0 or actual_state[3] == 1):
            #if t == timestep_bottle_appearance:
                bottle_present = True
                # bottle orientation:
                bottle = UPRIGHT if actual_state[3] == 1 else UPSIDE_DOWN
                #bottle_state = max(0,min(1, bottle_orient_now))
                #bottle = UPRIGHT if bottle_state == 1 else UPSIDE_DOWN

                # hand orientation for grasp and transport goals properly set after bottle appearance
                init_goals[2,0] = goal_dens_upright if bottle == UPRIGHT else goal_dens_down
                init_goals[3,0] = goal_dens_upright if bottle == UPRIGHT else goal_dens_down
                dist_goals[2,0] = goal_dens_upright if bottle == UPRIGHT else goal_dens_down

                dist_goals[1,0] = goal_dens_upright if bottle == UPRIGHT else goal_dens_down


            # calculate the current event at this timestep
            if t == 0:
                current_event = 0
            elif t < timesteps_reach - 5:
                current_event = 1
            elif t < timesteps_reach + 5:
                current_event = 2
            elif t < timesteps_reach + timesteps_transport - 5:
                current_event = 3
            else:
                current_event = 4

            # Current observation and noise
            obs_updated = obs_pi[0:dim_obs]
            variance_updated = np.ones(num_dims) * noise_
            # Turn this into a density (for each dimension)
            obs_dens_pi = np.zeros((num_dims, bins))
            for j in range(num_dims):
                # binned distribution with mean and stdev noise
                edges = np.linspace(0,1,bins+1)
                probs = stats.norm.cdf(edges[1:], loc=obs_updated[j], scale=variance_updated[j]) \
                        - stats.norm.cdf(edges[:-1], loc=obs_updated[j], scale=variance_updated[j])
                obs_dens_pi[j] = probs / np.sum(probs)



            # variance for the drift estimation density
            var_traj_div_dens = 0.001
            if mod and "vartdd" in mod:
                part = _part_containing(parts, "vartdd")
                if part:
                    try:
                        var_traj_div_dens = float(part.replace('vartdd', ''))
                    except:
                        pass

            # drift estimation
            # (try and 'reconstruct' what the 'actual' divergence/drift would have been (with last time's
            # motor force subtracted))
            div_obs_cur_est = 0.5 + (obs_pi[2] - obs_div_last + div_corrected_part)
            obs_div_last = obs_pi[2]

            # Update the trajectory divergence density with this new estimate
            if np.sum(traj_div_dens) == 0:
                traj_div_dens = _binned_peaked_density(div_obs_cur_est, var_traj_div_dens, bins)
            else:
                # Get the learning rate to use here (standard, scaled by focus on current event)
                if not (mod and "nolrd" in mod):
                    if mod and ("trajdensev" in mod or "trdsev" in mod):
                        if t < timesteps_reach:
                            F_event = F[1] # reach
                        elif t == timesteps_reach:
                            F_event = F[2] # grasp (here just the actual time point?)
                        else:
                            F_event = F[3] # transport
                        dlr_t = dlr * F_event
                    else:
                        dlr_t = dlr * F[current_event]
                    # Update the density
                    traj_div_dens = (1 - dlr_t) * traj_div_dens + \
                                            dlr_t * _binned_peaked_density(div_obs_cur_est, var_traj_div_dens, bins)
                else:
                    # (no scaling)
                    traj_div_dens = (1 - dlr) * traj_div_dens + \
                                                dlr * _binned_peaked_density(div_obs_cur_est, var_traj_div_dens, bins)


            # Forward model
            # Projected next state, based on current observation (what we expect one timestep in the future)
            x_obs_cur = obs_pi[1] * (2*d_goal)
            x_next_proj = get_next_position_differential(x_obs_cur, max_hand_distance=d_goal)
            orient_cur = obs_pi[0]
            orient_next_proj = get_next_orientation_direct(orient_cur, orient_goal, start_orientation, timesteps=timesteps_reach, t_current=t+1)

            # Default: expecting no change to angle
            div_next_proj = obs_pi[2]
            proj_obs = np.array([orient_next_proj, x_next_proj/(2*d_goal), div_next_proj])

            # forward model noise
            if isinstance(sfn, (int, float)):
                sampling_forward_noise = np.ones(len(proj_obs)) * sfn
            else:
                sampling_forward_noise = np.array(sfn)
            # use the variance of the drift estimation density as forward model noise for the third dimension
            sampling_forward_noise[-1] = stdev_from_density(traj_div_dens)
            # Ablation: using fixed sd for all dimensions
            if mod and "sfnall" in mod:
                sampling_forward_noise[-1] = sampling_forward_noise[0]
            # now, turn this into a density as well
            obs_fwd_dens = np.zeros((len(proj_obs), bins))
            for j in range(len(proj_obs)):
                # binned distribution with mean and stdev noise
                edges = np.linspace(0,1,bins+1)
                probs = stats.norm.cdf(edges[1:], loc=proj_obs[j], scale=sampling_forward_noise[j]) \
                         - stats.norm.cdf(edges[:-1], loc=proj_obs[j], scale=sampling_forward_noise[j])
                obs_fwd_dens[j] = probs / np.sum(probs)

            # Forward model update: update the current dynamics with this density.
            if not (mod and "no_fwd" in mod):
                dist_d[current_event] = update_binned_distributions(dist_now = dist_d[current_event],
                                                    dist_goal = obs_fwd_dens, w_e = 1, lr = l_r)


            # Focus/update calculation (planning)
            # sample several in each timestep, potentially
            per_step = num_trials if (mod and "sample_each_step" in mod) else 1
            sampling_full = mod is not None and "sampling_full" in mod
            sampling = mod is not None and ("sampling" in mod or "sample_each_step" in mod) and not sampling_full
            to_update_all = np.zeros((per_step, num_events, num_dims))
            for step in range(per_step):
                # distribute resource budget (probability mass) heuristically to components
                k = i = current_event
                r = res
                to_update = np.zeros((num_events, num_dims))
                l = 1

                # Ablation: only the present event component updated - no anticipation
                if mod and "no_anticipation" in mod:
                    to_update[current_event, 1] += r
                    to_update_all[step,:,:] = to_update
                    break

                while k < num_events:
                    # go through each event and component, starting at the dynamics of the current event
                    entropy_current = np.sum([stats.entropy(dist_values(k, l)[j]) for j in range(num_dims)])
                    k_next = k + 1 if l == 2 else k
                    l_next = l + 1 if l <= 1 else 0

                    if k_next == 5:
                        to_update[k, l] += r
                        break

                    entropy_next = np.sum([stats.entropy(dist_values(k_next, l_next)[j]) for j in range(num_dims)])

                    if dlr is not None and dlr != 0:
                        # add the motor uncertainty, for the current event dynamics
                        if l == 1 and k == current_event:
                            u_div_fwd_val = stats.entropy(traj_div_dens)
                            # with a threshold (only add to the event entropy if it's above the threshold)
                            if (motor_uncertainty_threshold is not None
                                    and u_div_fwd_val < motor_uncertainty_threshold):
                                u_div_fwd_val = 0
                            entropy_current += u_div_fwd_val

                    # compare entropies -> minimize anticipated uncertainty
                    if b_entropies is not None:
                        [p_this, p_next] = softmax_vals(np.array([entropy_current, entropy_next]), b=b_entropies)
                    else:
                        p_this, p_next = np.array([entropy_current, entropy_next]) / np.sum(np.array([entropy_current, entropy_next]))

                    # Ablation: distribute resource budget half to current and half to next upcoming component always
                    if mod and "ant_half" in mod:
                        p_this = 0.5
                        p_next = 0.5

                    # direct distribution of the 'resource budget'
                    r_add = r * p_this
                    r_left = r * p_next
                    # with sampling, always 1 or 0 based on the probability again
                    if sampling:
                        if np.random.rand() < p_this:
                            to_update[k, l] += r
                            break
                        else:
                            # (pass forward)
                            r_add = 0
                            r_left = r

                    to_update[k, l] += r_add
                    r = r_left

                    k = k_next
                    l = l_next
                else:
                    to_update[i, 1] += r

                if sampling_full:
                    # Sample one component from the fully allocated resource fractions
                    update_probs = to_update.ravel()
                    total_update = np.sum(update_probs)
                    if total_update > 0:
                        update_probs = update_probs / total_update
                        sampled_idx = np.random.choice(update_probs.size, p=update_probs)
                        to_update = np.zeros_like(to_update)
                        to_update.flat[sampled_idx] = total_update

                to_update_all[step,:,:] = to_update

            to_update = np.mean(to_update_all, axis=0)

            # now do the actual updates
            for i in range(num_events):
                if to_update[i,1] > 0:
                    dist_d[i] = update_binned_distributions(dist_now = dist_d[i], dist_goal = dist_goal(i, 1), w_e = to_update[i,1], lr=l_r)
                if to_update[i,0] > 0:
                    init_dist[i] = update_binned_distributions(dist_now = init_dist[i], dist_goal = init_goals[i], w_e = to_update[i,0], lr=l_r)
                if to_update[i,2] > 0:
                    outc_dist[i] = update_binned_distributions(dist_now = outc_dist[i], dist_goal = dist_goals[i], w_e = to_update[i,2], lr=l_r)

            # get the actual focus values (for events)
            F = np.zeros(num_events)
            for i in range(num_events):
                F[i] = np.sum(to_update[i,:])
            # normalize to one
            if res != 1:
               F = F / np.sum(F)

            # add a decay, for all distributions (increasing entropy for all)
            if decay_par is not None:
                if isinstance(decay_par, str):
                    # variable decay, depending on focus weight (inversely)
                    variable_decay = "v" in decay_par or "variable" in decay_par
                    decay_par_actual = float(decay_par.replace("v","").replace("variable",""))
                    if variable_decay:
                        decay_par_given_event = decay_par_actual * (1 - F)
                    else:
                        decay_par_given_event = np.ones(num_events) * decay_par
                else:
                    decay_par_given_event = np.ones(num_events) * decay_par
                for i in range(num_events):
                    init_dist[i] = update_binned_distributions(dist_now = init_dist[i], dist_goal = prior_dist_start, w_e = decay_par_given_event[i], lr=l_r)
                    dist_d[i] = update_binned_distributions(dist_now = dist_d[i], dist_goal = prior_dist_start, w_e = decay_par_given_event[i], lr=l_r)
                    outc_dist[i] = update_binned_distributions(dist_now = outc_dist[i], dist_goal = prior_dist_start, w_e = decay_par_given_event[i], lr=l_r)

            # cognitive resources for updating
            # visual and tactile input
            if bottle_present:
                if bottle == UPSIDE_DOWN:
                    M_grasp = M_upsidedown
                else:
                    M_grasp = M_upright
            else:
                M_grasp = M_default
            V_in = 0
            M = [M_idle, M_reach, M_grasp, M_transport, M_putdown]
            for i in range(5):
                V_in = V_in + F[i] * M[i] @ distractor
            T_in = stimulation
            # integration and update response side/response densities to get reaction time
            MP = normalize(W_vis * V_in + W_tac * T_in)
            G_S = np.array(np.mean(MP, axis=0))
            P_S = P_S + alpha_lr * G_S
            P_S = P_S/sum(P_S)
            G_R = P_S
            P_R = P_R + alpha_lr * G_R
            P_R = P_R/sum(P_R)

            # if response density crossed the threshold, generate a response
            if np.max(P_R) >= threshold:
                # find if the response is closer to INDEX or THUMB
                response = np.argmax(P_R)+1 #(+ 1, so it fits with the constants)
                # store RTs
                if RTs[trial_idx,0] == 0:
                    RTs[trial_idx,0] = t
                    RTs[trial_idx,1:] = [bottle, stimulation_now, distractor_now]

            # save trial data
            entropies = np.zeros((num_events, num_dims))
            for i in range(num_events):
                entropies[i,0] = np.sum([stats.entropy(init_dist[i,j]) for j in range(num_dims)])
                entropies[i,1] = np.sum([stats.entropy(dist_d[i,j]) for j in range(num_dims)])
                entropies[i,2] = np.sum([stats.entropy(outc_dist[i,j]) for j in range(num_dims)])
            entropies_all[trial_idx, t] = entropies

            trial_data.append([bottle, stimulation_now, distractor_now,
                               timestep_bottle_appearance, timestep_stim, timesteps_reach,
                              P_S[0], P_S[1], P_R[0], P_R[1], response,
                                actual_state[0], actual_state[1], actual_state[2], actual_state[3], actual_state[4], actual_state[5], actual_state[6],
                              current_event, F[0], F[1], F[2], F[3], F[4]])


            # Some plots for the first trial(s)
            if idxes_plot and trial_idx in idxes_plot:
                for i in range(num_events):
                    for j in range(num_dims):
                        all_plot_data[i,0,j,t,:] = init_dist[i,j]
                        all_plot_data[i,1,j,t,:] = dist_d[i,j]
                        all_plot_data[i,2,j,t,:] = outc_dist[i,j]
                traj_div_dens_all[t,:] = traj_div_dens

            # At the end of the trial, get (a) plot(s)
            if t == timesteps - 1 and idxes_plot and trial_idx in idxes_plot:
                from plotting import events_over_trial_plot_all, plot_single_density
                events_over_trial_plot_all(all_plot_data, save=figures_folder, id=trial_idx, font_size=6)
                plot_single_density(traj_div_dens_all, save=figures_folder, id=trial_idx,
                                    density_name="traj_div_dens", show_title=False, font_size=8)
                plot_single_density(all_plot_data[1,1,2,:,:], save=figures_folder, id=trial_idx,
                                    density_name="dyn_reach_tr", show_title=False, font_size=8)

        try:
            trial_datasets[trial_idx,:,:] = np.array(trial_data)
        except:
            trial_datasets[trial_idx,:,:] = np.pad(np.array(trial_data), ((0, timesteps_base-t-1), (0,0)))


    # remove trials with no RTs
    RTs = RTs[~np.isnan(RTs[:,0])]

    return RTs, trial_datasets, entropies_all





