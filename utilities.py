# Utility functions for the aCCE model scripts.

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

import model_core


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
        return trial[2] == RIGHT
    if trial[1] == THUMB:
        return trial[2] == RIGHT
    return trial[2] == LEFT


def get_rt_df_(RTs):
    is_congr = np.array([is_congruent(trial) for trial in RTs[:, 1:]])
    congruent_upright_rts = RTs[:, 0][is_congr & (RTs[:, 1] == UPRIGHT)]
    incongruent_upright_rts = RTs[:, 0][~is_congr & (RTs[:, 1] == UPRIGHT)]
    congruent_upside_down_rts = RTs[:, 0][is_congr & (RTs[:, 1] == UPSIDE_DOWN)]
    incongruent_upside_down_rts = RTs[:, 0][~is_congr & (RTs[:, 1] == UPSIDE_DOWN)]
    return pd.DataFrame({
        "Condition": (
            ["Congruent Upright"] * len(congruent_upright_rts)
            + ["Incongruent Upright"] * len(incongruent_upright_rts)
            + ["Congruent Upside-Down"] * len(congruent_upside_down_rts)
            + ["Incongruent Upside-Down"] * len(incongruent_upside_down_rts)
        ),
        "RT": np.concatenate([
            congruent_upright_rts,
            incongruent_upright_rts,
            congruent_upside_down_rts,
            incongruent_upside_down_rts,
        ]),
    })


def get_means_datasets(trial_datasets):
    datasets = np.zeros((8, trial_datasets.shape[1], trial_datasets.shape[2]))
    num_runs = trial_datasets.shape[0] // 8

    for i in range(2):
        for j in range(2):
            for k in range(2):
                tr = [i * 4 + j * 2 + k + r * 8 for r in range(num_runs)]
                trial_data_ = trial_datasets[tr, :, :]
                trial_data = np.mean(trial_data_, axis=0)

                response_starts = [
                    np.where(trial_data_[trial_idx, :, 10] != 0)[0]
                    for trial_idx in range(len(trial_data_))
                ]
                response_starts = [starts for starts in response_starts if starts.size != 0]
                response_starts = [starts[0] for starts in response_starts]
                resp = np.mean(response_starts)

                trial_data[:, 10] = 0
                try:
                    trial_data[int(np.round(resp)), 10] = 1
                except:
                    trial_data[0, 10] = 1

                datasets[i * 4 + j * 2 + k, :, :] = trial_data

    return datasets


def get_means_entropies(entropies):
    datasets = np.zeros((8, entropies.shape[1], entropies.shape[2], entropies.shape[3]))
    num_runs = entropies.shape[0] // 8

    for i in range(2):
        for j in range(2):
            for k in range(2):
                tr = [i * 4 + j * 2 + k + r * 8 for r in range(num_runs)]
                datasets[i * 4 + j * 2 + k, :, :, :] = np.mean(entropies[tr, :, :, :], axis=0)

    return datasets


def get_means_further_trials(trial_datasets):
    trial_data = np.mean(trial_datasets, axis=0)
    response_starts = [
        np.where(trial_datasets[trial_idx, :, 10] != 0)[0]
        for trial_idx in range(len(trial_datasets))
    ]
    response_starts = [starts for starts in response_starts if starts.size != 0]
    response_starts = [starts[0] for starts in response_starts]
    resp = np.mean(response_starts)

    trial_data[:, 10] = 0
    try:
        trial_data[int(np.round(resp)), 10] = 1
    except:
        trial_data[0, 10] = 1
    return trial_data


def get_file_name(test, dlr_curr, prs_curr, div_curr, r_curr, decay_par_curr, b_curr,
                  bins_curr, l_r_curr, sfn_curr, noise_curr,
                  timesteps_reach_shorter_curr, timesteps_reach_longer_curr,
                  timestep_bottle_appearance_curr, timestep_stim_curr, len_reps_curr,
                  timesteps_transport_curr):
    test_curr = test
    test_curr += f"dlr{dlr_curr}_"
    test_curr += (f"prs{prs_curr}_" if prs_curr != "noprs" else "noprs_")
    test_curr += f"div_{div_curr}_r_{r_curr}_decay{decay_par_curr}_b{b_curr}_{bins_curr}bins_t_"
    test_curr += f"lr_{str(l_r_curr)}_sfn_{str(sfn_curr)}_"

    if not isinstance(noise_curr, list):
        test_curr += f"nb_{str(noise_curr)}_"
    else:
        test_curr += f"nb_{str(noise_curr[0])}_"
        if noise_curr[1] is not None:
            test_curr += f"r_{str(noise_curr[1])}_"
        if noise_curr[2] is not None:
            test_curr += f"uni_{str(noise_curr[2])}_"

    if timesteps_reach_shorter_curr != 100 or timesteps_reach_longer_curr != 120:
        test_curr += f"t_reach_{timesteps_reach_shorter_curr}_{timesteps_reach_longer_curr}_"
    if timesteps_transport_curr != 100:
        test_curr += f"t_tr_{timesteps_transport_curr}_"
    test_curr += f"t_bottle_{timestep_bottle_appearance_curr}_stim_{timestep_stim_curr}"
    if len_reps_curr != 100:
        test_curr += f"_reps_{len_reps_curr}"
    return test_curr

def summarize_rt_block(rows, timestep, trial_drifts):
    """Summarize RT latencies and aCCE, weighting stimulus-by-drift cells equally."""
    cells, cell_index = np.unique(
        np.column_stack((rows[:, 1:], trial_drifts)), axis=0, return_inverse=True
    )
    latency = rows[:, 0] - timestep
    valid = np.isfinite(latency) & (latency > 0)
    planned = np.bincount(cell_index, minlength=len(cells))
    responded = np.bincount(cell_index[valid], minlength=len(cells))
    totals = np.bincount(cell_index[valid], weights=latency[valid], minlength=len(cells))
    cell_rt = np.divide(totals, responded, out=np.full(len(cells), np.nan), where=responded > 0)
    congruent = np.array([is_congruent(cell[:3]) for cell in cells], dtype=bool)

    result = {}
    for orientation, mask in (
        ("upright", cells[:, 0] == UPRIGHT),
        ("upsidedown", cells[:, 0] == UPSIDE_DOWN),
        ("overall", np.ones(len(cells), dtype=bool)),
    ):
        c = cell_rt[mask & congruent]
        i = cell_rt[mask & ~congruent]
        rt_congruent = float(c.mean()) if len(c) else np.nan
        rt_incongruent = float(i.mean()) if len(i) else np.nan
        result[orientation] = {
            "n_trials": int(planned[mask].sum()),
            "n_valid": int(responded[mask].sum()),
            "rt_congruent": rt_congruent,
            "rt_incongruent": rt_incongruent,
            "acce": rt_incongruent - rt_congruent,
        }
    return result

_RT_SEQUENCE_HEADER = "CERP RT sequence "


def _archive_hash(path):
    """Use a content fingerprint so caches remain valid after moving a dataset."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_rt_sequence_cache(path):
    """Read the numeric sequence and its optional provenance comment."""
    with path.open(encoding="utf-8") as file:
        first_line = file.readline()
    prefix = "# " + _RT_SEQUENCE_HEADER
    metadata = json.loads(first_line[len(prefix):]) if first_line.startswith(prefix) else None
    sequence = np.loadtxt(path, delimiter="\t", ndmin=2)
    return sequence, metadata


def _write_rt_sequence_cache(path, sequence, metadata):
    """Write provenance in a NumPy-compatible comment and replace the cache atomically."""
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as file:
            temporary_path = Path(file.name)
            np.savetxt(file, sequence, delimiter="\t",
                       header=_RT_SEQUENCE_HEADER + json.dumps(metadata, sort_keys=True))
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _rt_sequence_metadata(settings, source, source_hash, compressed, trial_datasets, rt_data, compact_archive):
    metadata = {**settings, "compressed": compressed, "source_hash": source_hash}
    if source != compact_archive and not compressed and compact_archive.is_file() and len(trial_datasets) % 8 == 0:
        try:
            with np.load(compact_archive, allow_pickle=True) as compact:
                # The compact file must represent the same trajectories and stimulus timing.
                replay_inputs = np.concatenate((trial_datasets[:, :, :6], trial_datasets[:, :, -5:]), axis=2)
                expected_inputs = replay_inputs.reshape(-1, 8, trial_datasets.shape[1], 11).mean(axis=0)
                compact_data = compact["res_data"]
                compact_inputs = np.concatenate((compact_data[:, :, :6], compact_data[:, :, -5:]), axis=2)
                if (np.array_equal(compact["rt_data"], rt_data, equal_nan=True)
                        and np.array_equal(compact_inputs, expected_inputs, equal_nan=True)):
                    metadata["compact_hash"] = _archive_hash(compact_archive)
        except (OSError, ValueError, KeyError) as error:
            print(f"Could not verify the compact archive {compact_archive.name}: {error}")
    return metadata


def _calculate_rt_sequence(trial_datasets, alpha_lr, threshold, steps):
    """Replay the model's response rule separately on each stored trajectory."""
    if not len(trial_datasets):
        return np.full((steps, 17), np.nan)
    trials = np.arange(len(trial_datasets))
    appearance = trial_datasets[:, 0, 3].astype(int)
    original_stim = trial_datasets[:, 0, 4].astype(int)
    bottle = trial_datasets[trials, appearance, 0]
    fingers, lights = trial_datasets[trials, original_stim, 1:3].T
    stimuli = np.column_stack((bottle, fingers, lights))
    congruent = np.array([is_congruent(trial) for trial in stimuli], dtype=bool)
    upright = bottle == model_core.UPRIGHT
    groups = (
        congruent, ~congruent, upright, ~upright,
        upright & congruent, ~upright & congruent,
        upright & ~congruent, ~upright & ~congruent,
    )
    recorded_steps = np.count_nonzero(trial_datasets[:, :, 5] > 0, axis=1)
    tactile = np.array([model_core.to_one_hot(value) for value in fingers])
    distractor = np.array([model_core.to_one_hot(value) for value in lights])
    mappings = np.stack((model_core.M_idle, model_core.M_reach, model_core.M_default,
                         model_core.M_transport, model_core.M_putdown))
    targets = np.einsum("eij,nj->nei", mappings, distractor)
    grasp = np.where((bottle == model_core.UPSIDE_DOWN)[:, None],
                     distractor @ model_core.M_upsidedown.T, distractor @ model_core.M_upright.T)
    focus = trial_datasets[:, :, -5:]
    n_times = focus.shape[1]
    # The stimulus identities are fixed; only their onset times change during replay.
    visual = np.einsum("nte,nei->nti", focus, targets)
    grasp_change = grasp - targets[:, 2]
    visible = np.arange(n_times)[None, :] >= appearance[:, None]
    visual += (focus[:, :, 2] * visible)[:, :, None] * grasp_change[:, None, :]
    signal = model_core.W_vis * visual[:, :, None, :] + model_core.W_tac * tactile[:, None, None, :]
    # Preserve the normalization used in model_core.normalize, including zero input.
    with np.errstate(divide="ignore", invalid="ignore"):
        signal /= signal.sum(axis=-1)[:, :, None, :]
    signal[np.isnan(signal)] = 0
    evidence_input = signal.mean(axis=-2)

    sequence = np.full((steps, 17), np.nan)
    for timestep_stim in range(steps):
        rt_steps = np.full(len(trials), np.nan)
        P_S = np.full((len(trials), 2), 0.5)
        P_R = P_S.copy()
        for t in range(timestep_stim, n_times):
            pending = np.isnan(rt_steps) & (t < recorded_steps)
            if not np.any(pending):
                break
            P_S[pending] += alpha_lr * evidence_input[pending, t]
            P_S[pending] /= P_S[pending].sum(axis=1, keepdims=True)
            P_R[pending] += alpha_lr * P_S[pending]
            P_R[pending] /= P_R[pending].sum(axis=1, keepdims=True)
            rt_steps[pending & (P_R.max(axis=1) >= threshold)] = t

        responded = np.isfinite(rt_steps)
        for column, group in enumerate(groups, start=1):
            group_rts = rt_steps[group & responded]
            if group_rts.size:
                sequence[timestep_stim, column] = group_rts.mean()
                sequence[timestep_stim, column + 8] = group_rts.std()
        sequence[timestep_stim, 0] = sequence[timestep_stim, 2] - sequence[timestep_stim, 1]
        print("Finished timestep_stim = ", timestep_stim, "(acce = ", sequence[timestep_stim, 0], ")")
    return sequence


def run_rts_over_time(testfolder, folder="Exp-Data/", alpha_lr=model_core.alpha_lr,
                      threshold=model_core.threshold, t_to_run=None, *, return_info=False):
    """Load a matching cache or replay the best available simulation archive.

    With return_info=True, also return the actual cache path and compression flag.
    Legacy caches without provenance are rebuilt whenever source data are available.
    """
    folder = Path(folder)
    cache_dir = folder / "RTs_sequence"
    cache_dir.mkdir(parents=True, exist_ok=True)
    full_archive = folder / f"{testfolder}_all.npz"
    compact_archive = folder / f"{testfolder}.npz"
    full_cache = cache_dir / f"{testfolder}_RTs_seq_all.csv"
    compact_cache = cache_dir / f"{testfolder}_RTs_seq_c.csv"
    source = next((path for path in (full_archive, compact_archive) if path.is_file()), None)
    source_hash = _archive_hash(source) if source is not None else None
    steps = 100 if t_to_run is None else len(range(t_to_run))
    settings = {"version": 1, "alpha_lr": float(alpha_lr), "threshold": float(threshold), "steps": steps}

    legacy = None
    for path, compressed in ((full_cache, False), (compact_cache, True)):
        if not path.is_file():
            continue
        try:
            sequence, metadata = _read_rt_sequence_cache(path)
        except (OSError, ValueError):
            continue
        if sequence.shape != (steps, 17):
            continue
        if metadata is None:
            if source is not None or (alpha_lr, threshold) != (model_core.alpha_lr_base, model_core.threshold_base):
                continue
            # A legacy _all.csv can also contain replay of eight condition means.
            orientation_means = sequence[:, 5:9] * 2
            compressed = compressed or not np.any(
                np.isfinite(orientation_means) & ~np.isclose(orientation_means, np.round(orientation_means))
            )
            if legacy is None or (legacy[2] and not compressed):
                legacy = (sequence, str(path), compressed)
            continue
        else:
            if not isinstance(metadata, dict) or any(metadata.get(key) != value for key, value in settings.items()):
                continue
            if metadata.get("compressed") != compressed:
                continue
            matches_source = metadata.get("source_hash") == source_hash
            # A verified full cache can be distributed with its matching compact archive.
            matches_compact = (source == compact_archive and not compressed
                               and metadata.get("compact_hash") == source_hash)
            if source is not None and not (matches_source or matches_compact):
                continue
            print(f"Loaded existing RTs_seq data ({'compressed' if compressed else 'uncompressed'})")
        return (sequence, str(path), compressed) if return_info else sequence

    if source is None:
        if legacy is not None:
            print(f"Loaded legacy RT sequence {legacy[1]}; trajectory resolution is unverified")
            return legacy if return_info else legacy[0]
        raise FileNotFoundError(f"No simulation archive or compatible RT sequence for {testfolder}")

    with np.load(source, allow_pickle=True) as data:
        trial_datasets = data["res_data"]
        rt_data = data["rt_data"]
    compressed = len(trial_datasets) < len(rt_data)
    path = compact_cache if compressed else full_cache
    print(f"Replaying {'averaged' if compressed else 'individual'} trajectories from {source.name}")
    sequence = _calculate_rt_sequence(trial_datasets, alpha_lr, threshold, steps)
    metadata = _rt_sequence_metadata(settings, source, source_hash, compressed,
                                     trial_datasets, rt_data, compact_archive)
    _write_rt_sequence_cache(path, sequence, metadata)
    return (sequence, str(path), compressed) if return_info else sequence
