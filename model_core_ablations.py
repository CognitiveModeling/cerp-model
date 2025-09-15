
# Core parts of the aCCE model
# August 2025

# Modified for some ablations

import numpy as np
import scipy.stats as stats


# some constants
OFF = 0
LEFT = 1
RIGHT = 2
THUMB = 1
INDEX = 2
UPRIGHT = 1
UPSIDE_DOWN = -1

# normalize a matrix row-wise or column-wise
def normalize(matrix, type="rowwise"):
    if type == "rowwise":
        # normalize row-wise
        m = matrix / matrix.sum(axis=1)#[:, np.newaxis]
        # turn nans to zero
        m[np.isnan(m)] = 0
        return m
    elif type == "columnwise":
        # normalize column-wise
        m = matrix / matrix.sum(axis=0)#[np.newaxis, :]
        # turn nans to zero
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

# Convert a one-hot vector to a scalar value
def to_scalar(value):
    # if this is already a scalar, return the value
    if type(value) == int:
        return value
    if value[0] == 1:
        return LEFT
    elif value[1] == 1:
        return RIGHT
    else:
        return OFF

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
def motion_dynamics(d_goal=1,t=0,x=0,k=0.12, timesteps=150, max_hand_distance=10):
    # logistic function
    x = max_hand_distance / (1 + np.exp(-k * (t - (timesteps/2))))
    return x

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
        # For now, try and basically get x minus x_start plus a variable part depending on how far we are in the reach
        x_prime = (x - x_start) + x_start / (1 + np.exp(-k * ((t - t_bottle) - ((timesteps_reach - t_bottle)/2))))
        mu_0 = start_orientation + (x_prime/d_goal) * (current_grasp_orient - start_orientation)
        return mu_0

def softmax_vals(x, b):
    # softmax function with normalization trick and base b, for 1D vectors
    e_x = np.exp(b *x - np.max(x))
    return e_x/e_x.sum()

# model updating
def update_binned_distributions(dist_now, dist_goal, w_e, lr):
    # update the binned distribution with general learning rate lr and (focus) weight depending on current event w_e
    dist = dist_now * (1-lr) + lr * (dist_now * (1-w_e) + w_e * dist_goal)
    dist = np.clip(dist, 1e-3, None)
    return dist

# get a binned distribution for a (scalar) value
def to_binned_distribution(value, bins):
    assert 0 <= value <= 1, "Value must be between 0 and 1."
    # Calculate the bin index for the value
    bin_index = value * (bins - 1)
    distribution = np.zeros(bins)
    # if the value is a whole number:
    #if value % 1 == 0:
    # instead, if it's divisible with the number of bins etc.
    if bin_index % 1 == 0:
        distribution[int(bin_index)] = 1
    # else, distribute the value depending on how far it is to either bin
    else:
        lower_bin = int(np.floor(bin_index))
        upper_bin = int(np.ceil(bin_index))
        upper_proportion = bin_index - lower_bin
        lower_proportion = 1 - upper_proportion
        distribution[lower_bin] = lower_proportion
        distribution[upper_bin] = upper_proportion

    return distribution


num_events = 5

# mappings of stimulated finger to distractor side (depending on event)
M_none = np.zeros((2,2))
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
alpha_lr = 0.05 # learning rate for visuotactile integration/response times

timestep_bottle_appearance = 10
timestep_stim = 20
threshold = 0.9

# grasp orientation depending on bottle orientation
orient_grasp_upright = 1
orient_grasp_down = 0

timesteps_transport = 100

# go through the model for one trial (each)

def run_trials(l_r, noise, no_transition_probs, num_trials=1, bins=10, b_entropies=1.0, b_emprobs=1.0,
                timesteps_reach_shorter=100, timesteps_reach_longer=120, decay_par=0.0, extra_noise=None,
               timestep_bottle_appearance=10, timestep_stim=20, res=1, e_tr = 1e-4, mod = None):

    timesteps = max(timesteps_reach_shorter, timesteps_reach_longer) + timesteps_transport
    timesteps_base = timesteps

    # with the bins, get other values for the distributions (priors)
    goal_dens_upright = np.zeros((bins))
    goal_dens_upright[-1] = 1
    goal_dens_down = np.zeros((bins))
    goal_dens_down[0] = 1
    goal_dens_start = goal_dens_down.copy()
    goal_dens_end = goal_dens_upright.copy()
    goal_dens_object = to_binned_distribution(0.5, bins)
    goal_dens_st_angle = goal_dens_object.copy()
    dist_orient_goal_grasp_prior = np.zeros((bins))
    dist_orient_goal_grasp_prior[0] = 0.5
    dist_orient_goal_grasp_prior[-1] = 0.5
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
    init_goals[0,2] = goal_dens_st_angle.copy()
    init_goals[1,2] = goal_dens_st_angle.copy()
    init_goals[2,2] = goal_dens_st_angle.copy()
    init_goals[3,2] = goal_dens_st_angle.copy()
    init_goals[4,2] = goal_dens_end.copy()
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
    dist_goals[0,2] = goal_dens_st_angle.copy()
    dist_goals[1,2] = goal_dens_st_angle.copy()
    dist_goals[2,2] = goal_dens_st_angle.copy()
    dist_goals[3,2] = goal_dens_end.copy()
    dist_goals[4,2] = goal_dens_end.copy()


    d_goal = 10 # distance to goal object
    timesteps = timesteps_base

    trials = np.zeros((2*2*2,3))
    b_orient = [UPRIGHT, UPSIDE_DOWN]
    stim = [THUMB, INDEX]
    distr = [LEFT, RIGHT]
    for i in range(2):
        for j in range(2):
            for l in range(2):
                trials[i*4 + j*2 + l] = [b_orient[i], stim[j], distr[l]]

    if num_trials > 1:
        trials = np.tile(trials, (num_trials, 1))

    # collection of trial data
    trial_datasets = np.zeros((len(trials), timesteps, 24))

    RTs = np.zeros((len(trials),4))

    entropies_all = np.zeros((len(trials), timesteps, num_events, 3))

    for trial_idx, trial in enumerate(trials):

        #print("Testing, trial nr: ", trial_idx, " Trial: ", trial)

        # for reproducibility ...
        np.random.seed(trial_idx)

        bottle_orient_now = trial[0]
        stimulation_now = trial[1]
        distractor_now = trial[2]

        timesteps_reach = timesteps_reach_shorter if bottle_orient_now == UPRIGHT else timesteps_reach_longer
        timesteps = timesteps_reach + timesteps_transport


        distractor = np.array([0,0])

        stimulation = OFF

        bottle = OFF
        bottle_present = False

        start_orientation = 0.7 # 0.5
        orient_goal = start_orientation # default, before bottle appearance

        response = OFF

        # Ablation: Reverse the sides
        if mod == "reverse_sides":
            if distractor_now == LEFT:
                distractor_now = RIGHT
            elif distractor_now == RIGHT:
                distractor_now = LEFT

        # inititalizing distributions

        P_S = np.array([0.5,0.5])
        P_R = np.array([0.5,0.5])

        dist_goals[2,0] = dist_orient_goal_grasp_prior
        dist_goals[2,1] = goal_dens_object
        dist_goals[2,2] = goal_dens_st_angle

        dist_goals[3,0] = goal_dens_upright
        dist_goals[3,1] = goal_dens_end
        dist_goals[3,2] = goal_dens_end

        init_goals[2,0] = dist_goals[2,0].copy()
        init_goals[3,0] = dist_goals[2,0].copy()

        num_dims = 3
        prior_dist_start = np.ones((num_dims, bins)) * (1/bins)
        init_dist = np.ones((num_events, num_dims, bins)) * (1/bins)
        outc_dist = np.ones((num_events, num_dims, bins)) * (1/bins)
        dist_d = np.ones((num_events, num_dims, bins)) * (1/bins)

        # (re-)set init goals and goals
        init_goals[2,0] = dist_orient_goal_grasp_prior.copy()
        init_goals[3,0] = dist_orient_goal_grasp_prior.copy()
        dist_goals[2,0] = dist_orient_goal_grasp_prior.copy()
        dist_goals[1,0] = dist_orient_goal_grasp_prior.copy()

        # save trial data
        trial_data = []

        x_actual = 0
        # for the orientation, store position at bottle apperance
        x_b = 0

        # some defaults for the state
        actual_state_start = np.array([0.5, # start with the orientation 'halfway around'
                                       0,   # at start position
                                       0.5, # angled forward - here parameterized at one-half
                                       0.5, # bottle hasn't appeared yet ...
                                       0.5, # bottle at bottle start position, halfway to the end
                                       1,   # final goal orientation - upright
                                       1])  # final goal distance, at the end
        actual_state = actual_state_start

        # goals for the other dimensions, per events (not used right now!)
        goals_later_dims = np.zeros((num_events, len(actual_state_start)-3))
        goals_later_dims[:,0] = [0.5, 0.5, 0.5, 1, 1]
        goals_later_dims[:,1] = [0.5, 0.5, 0.5, 1, 1]
        goals_later_dims[:,2] = 1
        goals_later_dims[:,3] = 1


        inferred_event = None

        # transition probabilities
        transition_probs = np.array([[no_transition_probs, e_tr, e_tr, e_tr, 1 - no_transition_probs - 3*e_tr],
                                     [1 - no_transition_probs - 3*e_tr, no_transition_probs, e_tr, e_tr, e_tr],
                                     [e_tr, 1 - no_transition_probs - 3*e_tr, no_transition_probs, e_tr, e_tr],
                                     [e_tr, e_tr, 1 - no_transition_probs - 3*e_tr, no_transition_probs, e_tr],
                                     [e_tr, e_tr, e_tr, 1 - no_transition_probs - 3*e_tr, no_transition_probs]])
        # Ablation: No transitions
        if mod == "no_transitions":
            transition_probs = np.eye(num_events)
        # Ablation: allowing for all transitions
        if mod == "full_transitions":
            transition_probs = np.ones((num_events, num_events)) * (1/num_events)

        def dist_goal(k,l):
            # return the values for the goal distributions, for the component l (init, dynamics, outcome), and event k
            # for dynamics, again determine goal based on whether k is the inferred event (-> towards observation)
            # or not (-> toward outcomes)
            if l == 0:
                return init_goals[k]
            elif l == 1:
                if inferred_event != k:
                    assert(k > inferred_event)# (might still be called even if there's nothing?)
                    return init_dist[k]
                else:
                    return obs_dens_pi[k,0:3]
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


        # go through each timestep
        for t in range(timesteps):

            if t == timestep_bottle_appearance:
                bottle_present = True
                # orientation:
                bottle = bottle_orient_now

                # hand orientation for grasp and transport goals properly set after bottle appearance
                init_goals[2,0] = goal_dens_upright if bottle == UPRIGHT else goal_dens_down
                init_goals[3,0] = goal_dens_upright if bottle == UPRIGHT else goal_dens_down
                dist_goals[2,0] = goal_dens_upright if bottle == UPRIGHT else goal_dens_down

                goals_later_dims[2,0] = orient_grasp_upright if bottle == UPRIGHT else orient_grasp_down

                dist_goals[1,0] = goal_dens_upright if bottle == UPRIGHT else goal_dens_down
                goals_later_dims[1,0] = orient_grasp_upright if bottle == UPRIGHT else orient_grasp_down


            # Set stimulation and visual distractor
            if t == timestep_stim:
                distractor = to_one_hot(distractor_now)
                stimulation = to_one_hot(stimulation_now)
                # Ablation: Without stimulation
                if mod == "no_stimulation":
                    stimulation = to_one_hot(OFF)
                # Ablation: Without distractor
                if mod == "no_distractor":
                    distractor = to_one_hot(OFF)

            # Movement - observation
            # Ablation: Different values for k - faster or slower movement, etc. (changing slope, not the total time for the event)
            if mod is not None and mod.startswith("mod_movement_k"):
                try:
                    k = float(mod.split("mod_movement_k")[1])
                except:
                    k = 0.12
                if t < timesteps_reach:
                    x_actual = motion_dynamics(d_goal=d_goal, t=t, x=x_actual, k=k, timesteps=timesteps_reach)
                else:
                    x_actual = motion_dynamics(d_goal=d_goal, t=t-timesteps_reach, x=x_actual-d_goal, k=k, timesteps=timesteps-timesteps_reach)+d_goal
            elif mod == "linear_movement":
                if t < timesteps_reach:
                    x_actual = d_goal * (t / timesteps_reach)
                else:
                    x_actual = d_goal + (d_goal * ((t - timesteps_reach) / (timesteps - timesteps_reach)))
            else:
                if t < timesteps_reach:
                    x_actual = motion_dynamics(d_goal, t, x_actual, timesteps=timesteps_reach)
                else:
                    x_actual = motion_dynamics(d_goal, t-timesteps_reach, x_actual-d_goal, timesteps=timesteps-timesteps_reach)+d_goal


            # depending on when bottle appears - get x for t of bottle appearance
            if t == timestep_bottle_appearance:
                x_b = x_actual

            # trajectory angle (forward, then to the right)
            a_cur = 0.5
            if x_actual > d_goal:
                a_cur = 1

            # hand orientation
            if t >= timesteps_reach:
                start_orientation = orient_grasp_upright if bottle == UPRIGHT else orient_grasp_down
                orient_goal = orient_grasp_upright
            else:
                if bottle_present:
                    orient_goal = orient_grasp_upright if bottle == UPRIGHT else orient_grasp_down
                #start_orientation = 0.6 # 0.5

            if t < timesteps_reach:
                # depending on when bottle appears - get x for t of bottle appearance
                mu_0 = get_orientation_combined(t=t, x=x_actual, d_goal=d_goal, current_grasp_orient=orient_goal,x_start=x_b,
                            start_orientation=start_orientation, t_bottle=timestep_bottle_appearance, timesteps_reach=timesteps_reach)
            else:
                mu_0 = get_orientation_simple(x=x_actual-d_goal, current_grasp_orient = orient_goal, start_orientation=start_orientation)


            # actual (simulated) state (of the hand)
            actual_state[0] = mu_0
            actual_state[1] = x_actual/(2*d_goal)
            actual_state[2] = a_cur
            if t <= timesteps_reach:
                actual_state[3] = orient_goal
            else:
                actual_state[3] = mu_0
                actual_state[4] = x_actual/(2*d_goal)

            # policies for observation noise
            dim_obs = len(actual_state)
            noise_obs = np.zeros((num_events, dim_obs))

            if isinstance(noise, (int, float)):
                noise_ = noise
                extra_noise = None
            else:
                noise_ = noise[0]
                extra_noise = [noise[1], noise[2]]
            noise_obs[:,:] = noise_

            # add noise to the observation
            obs_pi = np.zeros(dim_obs)
            obs_pi = actual_state + np.random.normal(0, noise_obs)

            if extra_noise is not None and t < timesteps_reach:
                if extra_noise[0] is not None:
                    extra_noise_to_add = np.random.normal(0, extra_noise[0], (num_events, 3))
                    obs_pi[:,0:3] += extra_noise_to_add
                if extra_noise[1] is not None:
                    extra_noise_to_add = np.random.normal(0, extra_noise[1], (num_events, 3))
                    obs_pi[:,0:3] += -np.abs(extra_noise_to_add) # (todo: ??)

            obs_pi = np.clip(obs_pi, 0, 1)

            # calculate the inferred event at this timestep
            if t == 0: # prior probability, initial
               alpha_x_t = np.ones(num_events) * 0.2
            else:
                emission_probs = np.ones(num_events)
                for i in range(num_events):
                    emission_probs[i] = dist_d[i, 0, min(int(obs_pi[i][0] * bins), bins - 1)] + \
                                       dist_d[i, 1, min(int(obs_pi[i][1] * bins), bins - 1)] + \
                                       dist_d[i, 2, min(int(obs_pi[i][2] * bins), bins - 1)]
                    emission_probs[i] += init_dist[i, 0, min(int(obs_pi[i][0] * bins), bins - 1)] + \
                                            init_dist[i, 1, min(int(obs_pi[i][1] * bins), bins - 1)] + \
                                            init_dist[i, 2, min(int(obs_pi[i][2] * bins), bins - 1)]
                    emission_probs[i] += outc_dist[i, 0, min(int(obs_pi[i][0] * bins), bins - 1)] + \
                                            outc_dist[i, 1, min(int(obs_pi[i][1] * bins), bins - 1)] + \
                                            outc_dist[i, 2, min(int(obs_pi[i][2] * bins), bins - 1)]
                    # Ablation: Only using dynamics
                    if mod == "dynamics_only":
                        emission_probs[i] = np.sum([dist_d[i, j, min(int(obs_pi[i][j] * bins), bins - 1)] for j in range(num_dims)])
                    # Ablation: Only using orientation
                    if mod == "orientation_only":
                        emission_probs[i] = dist_d[i, 0, min(int(obs_pi[i][0] * bins), bins - 1)]
                        emission_probs[i] += init_dist[i, 0, min(int(obs_pi[i][0] * bins), bins - 1)]
                        emission_probs[i] += outc_dist[i, 0, min(int(obs_pi[i][0] * bins), bins - 1)]

                emission_probs = softmax_vals(emission_probs, b=b_emprobs)
                alpha_x_t = emission_probs.T * (transition_probs @ alpha_x_t_minus_1)
            inferred_event = np.argmax(alpha_x_t)
            alpha_x_t_minus_1 = alpha_x_t

            # Ablation: set the model randomly to one of the events
            if mod == "inf_event_random":
                inferred_event = np.random.randint(0, num_events)
            # Ablation (?): give the model the (correct) event
            elif mod == "set_inf_event":
                if t < timesteps_reach - 5:
                    inferred_event = 1
                elif t < timesteps_reach + 5:
                    inferred_event = 2
                elif t < timesteps_reach + timesteps_transport - 5:
                    inferred_event = 3
                else:
                    inferred_event = 4
                # todo: switch this, interpretation with a bit less pointed grasp etc.?

            # observation (with noise) as binned density, too
            obs_dens_pi = np.zeros((num_events, len(actual_state), bins))
            obs_pi[:,:] = np.clip(obs_pi[:,:], 0, 1)
            for i in range(num_events):
                for j in range(len(actual_state)):
                    obs_dens_pi[i,j] = to_binned_distribution(obs_pi[i,j], bins)


            # focus/update calculation
            k = i = inferred_event
            r = res
            to_update = np.zeros((num_events, 3))
            l = 1
            s = 0 # (counter)
            #b = .1 # 1
            while k < num_events:
                # go through each event and component, starting at the dynamics of the current event

                entropy_current = np.sum([stats.entropy(dist_values(k, l)[j]) for j in range(num_dims)])
                k_next = k + 1 if l == 2 else k
                l_next = l + 1 if l <= 1 else 0

                # Ablation: only dynamics component used (updated)
                if mod == "dynamics_only":
                    l_next = l = 1
                    k_next = k + 1

                if k_next == 5:
                    to_update[k, l] += r
                    break

                entropy_next = np.sum([stats.entropy(dist_values(k_next, l_next)[j]) for j in range(num_dims)])

                # Ablation: Only use orientation dimension
                if mod == "orientation_only":
                    entropy_current = stats.entropy(dist_values(k, l)[0])
                    entropy_next = stats.entropy(dist_values(k_next, l_next)[0])

                # compare entropies -> minimize anticipated uncertainty
                if b_entropies is not None:
                    [p_this, p_next] = softmax_vals(np.array([entropy_current, entropy_next]), b=b_entropies)
                else:
                    p_this, p_next = np.array([entropy_current, entropy_next]) / np.sum(np.array([entropy_current, entropy_next]))

                # Ablation: without anticipating the future
                if mod == "current_only":
                    p_this = 1
                    p_next = 0
                # Ablation: always the same, without considering current entropy
                elif mod == "anticipation_half":
                    p_this = 0.5
                    p_next = 0.5
                elif mod == "anticipation_quarter":
                    p_this = 0.75
                    p_next = 0.25
                # Ablation: only the current and next event
                elif mod == "anticipation_half_next":
                    to_update[inferred_event, l] += r * 0.5
                    to_update[k_next, l_next] += r * 0.5
                    break
                elif mod == "anticipation_quarter_next":
                    to_update[inferred_event, l] += r * 0.75
                    to_update[k_next, l_next] += r * 0.25
                    break
                # Ablation: switching the relative weights of the entropies
                elif mod == "reverse_entropy_focus":
                    temp = p_this
                    p_this = p_next
                    p_next = temp

                # direct distribution of the 'resource budget'
                to_update[k, l] += r * p_this
                r = p_next * r

                k = k_next
                l = l_next
                s = s + 1
            else:
                to_update[i, 1] += r


            # now do the actual updates
            for i in range(num_events):
                if to_update[i,1] > 0:
                    dist_d[i] = update_binned_distributions(dist_now = dist_d[i], dist_goal = dist_goal(i, 1), w_e = to_update[i,1], lr=l_r)
                if to_update[i,0] > 0:
                    init_dist[i] = update_binned_distributions(dist_now = init_dist[i], dist_goal = init_goals[i], w_e = to_update[i,0], lr=l_r)
                if to_update[i,2] > 0:
                    outc_dist[i] = update_binned_distributions(dist_now = outc_dist[i], dist_goal = dist_goals[i], w_e = to_update[i,2], lr=l_r)


            # get the actual focus values
            F = np.zeros(num_events)
            for i in range(num_events):
                F[i] = np.sum(to_update[i,:])
            # normalize to one
            if res != 1:
               F = F / np.sum(F)
            # Ablation: equal focus for all events
            if mod == "equal_focus":
                F = np.ones(num_events) / num_events
            # Ablation: focus only on the current event
            elif mod == "current_focus":
                F = np.zeros(num_events)
                F[inferred_event] = 1
            # Ablation: focus only on one event (with the highest value)
            elif mod == "single_focus":
                F_ = F.copy()
                F = np.zeros(num_events)
                F[np.argmax(F_)] = 1
            # Ablation: focus on specific event
            elif mod == "fixed_focus_reach":
                F = np.zeros(num_events)
                F[1] = 1
            elif mod == "fixed_focus_grasp":
                F = np.zeros(num_events)
                F[2] = 1

            # add a new 'decay' part, for all distributions
            if decay_par is not None and decay_par > 0:
                for i in range(num_events):
                    init_dist[i] = update_binned_distributions(dist_now = init_dist[i], dist_goal = prior_dist_start, w_e = decay_par, lr=l_r)
                    dist_d[i] = update_binned_distributions(dist_now = dist_d[i], dist_goal = prior_dist_start, w_e = decay_par, lr=l_r)
                    outc_dist[i] = update_binned_distributions(dist_now = outc_dist[i], dist_goal = prior_dist_start, w_e = decay_par, lr=l_r)


            # cognitive resources for updating
            # visual and tactile input
            if bottle_present:
                if bottle == UPSIDE_DOWN:
                    M_grasp = M_upsidedown
                else:
                    M_grasp = M_upright
            else:
                M_grasp = M_default
            # Ablation: Always the same mapping for grasp
            if mod == "mapping_grasp_same_up":
                M_grasp = M_upright
            elif mod == "mapping_grasp_same_down":
                M_grasp = M_upsidedown
            V_in = 0
            M = [M_idle, M_reach, M_grasp, M_transport, M_putdown]
            # Ablation: always the same mapping for all events?
            if mod == "mapping_same_default":
                M = [M_default, M_default, M_default, M_default, M_default]
            elif mod == "mapping_same_even":
                M = [M_even, M_even, M_even, M_even, M_even]
            # Ablation: reverse mapping
            elif mod == "reverse_mapping":
                M = [np.fliplr(m) for m in M]
            elif mod == "reverse_mapping_2":
                M = [np.flipud(m) for m in M]
            for i in range(5):
                V_in = V_in + F[i] * M[i] @ distractor
            T_in = stimulation
            # integration and update response side/response densities to get reaction time
            MP = normalize(W_vis * V_in + W_tac * T_in)
            # Ablation: only visual or tactile input, setting weight of other to 0
            if mod == "visual_only":
                MP = normalize(W_vis * V_in + np.array([0,0]) * T_in)
            elif mod == "tactile_only":
                MP = normalize(np.array([0,0]) * V_in + W_tac * T_in)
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

            entropies = np.zeros((num_events, 3))
            for i in range(num_events):
                entropies[i,0] = np.sum([stats.entropy(init_dist[i,j]) for j in range(num_dims)])
                entropies[i,1] = np.sum([stats.entropy(dist_d[i,j]) for j in range(num_dims)])
                entropies[i,2] = np.sum([stats.entropy(outc_dist[i,j]) for j in range(num_dims)])
            entropies_all[trial_idx, t] = entropies

            trial_data.append([bottle, stimulation_now, distractor_now,
                               timestep_bottle_appearance, timestep_stim, timesteps_reach,
                              P_S[0], P_S[1], P_R[0], P_R[1], response,
                                actual_state[0], actual_state[1], actual_state[2], actual_state[3], actual_state[4], actual_state[5], actual_state[6],
                              inferred_event, F[0], F[1], F[2], F[3], F[4]])

        try:
            trial_datasets[trial_idx,:,:] = np.array(trial_data)
        except:
            trial_datasets[trial_idx,:,:] = np.pad(np.array(trial_data), ((0, timesteps_base-t-1), (0,0))) #(?)

    # remove trials with no RTs
    #RTs = RTs[RTs[:,0] != 0]
    RTs = RTs[~np.isnan(RTs[:,0])]

    return RTs, trial_datasets, entropies_all



