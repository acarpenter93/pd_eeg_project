"""Regression tests for bugs found on the real ds007526 files (fabricated fixtures only; no participant data)."""
import copy
import json
import re

import mne
import numpy as np
import pandas as pd
import pytest

from pd_eeg.audit import convert_covariate, run_audit
from pd_eeg.preprocess import _bad_annotation_mask, epoch_starts, read_recording, select_channels

EGI_LIKE = ["F10", "AF4", "Fp1", "F9", "T9", "TP9", "P10", "Oz", "EOG1", "EOG2", "EOG3", "EOG4", "VREF"]
SCALP_PATTERN = "(?!EOG\\d+$|VREF$).+"   # configs/core.yaml


def _raw(names, seconds=20.0, sf=250.0):
    info = mne.create_info(names, sf, "eeg")
    return mne.io.RawArray(np.zeros((len(names), int(seconds * sf))), info, verbose=False)


def test_discontinuity_events_mark_onset_only():
    """ds007526: 'break cnt' durations can span the whole file; only the onset is a discontinuity."""
    raw = _raw(["A", "B"])
    raw.set_annotations(mne.Annotations(onset=[0.0, 0.6, 10.0, 5.0], duration=[2.0, 19.0, 0.8, 1.0],
                                        description=["boundary", "break cnt", "boundary", "BAD_x"]))
    m = _bad_annotation_mask(raw)
    on = np.flatnonzero(m)
    assert m[150] and m[2500]                      # 0.6 s and 10 s onsets marked
    assert not m[0]                                # boundary at the first sample is not a discontinuity
    assert m[1250:1500].all()                      # BAD_ span keeps full duration
    assert len(on) == 2 + 250                      # the 19 s 'break cnt' duration is NOT treated as bad
    starts = epoch_starts(raw.n_times, 1000, 500, m)
    assert all(not (s <= 2500 < s + 1000) and not (s <= 150 < s + 1000) for s in starts)
    assert starts                                  # windows between discontinuities survive


def test_scalp_pattern_excludes_eog_and_reference():
    raw = _raw(EGI_LIKE)
    cfg = {"data": {"scalp_channel_pattern": SCALP_PATTERN}}
    eeg, _ = select_channels(raw, cfg)
    assert eeg == ["F10", "AF4", "Fp1", "F9", "T9", "TP9", "P10", "Oz"]
    assert not any(re.fullmatch(SCALP_PATTERN, c) for c in ["EOG1", "EOG12", "VREF"])


def test_covariate_unit_conversion():
    assert convert_covariate("disease_duration_years", 18, "months") == pytest.approx(1.5)
    assert convert_covariate("age_years", "67", None) == 67.0
    assert np.isnan(convert_covariate("disease_duration_years", "n/a", "months"))
    assert convert_covariate("sex", "F", None) == "F"
    with pytest.raises(ValueError):
        convert_covariate("age_years", 3, "fortnights")


def test_bids_read_failure_is_not_silent(tmp_path):
    """A BIDS dataset must be read with mne-bids; a failure must raise, not fall back without electrode positions."""
    (tmp_path / "dataset_description.json").write_text('{"Name": "x", "BIDSVersion": "1.10.0"}')
    f = tmp_path / "sub-001" / "eeg" / "sub-001_task-rest_eeg.set"
    f.parent.mkdir(parents=True)
    f.write_text("not an eeglab file")
    with pytest.raises(Exception):
        read_recording(f, {"data": {"raw_root": str(tmp_path), "eog_channels": []}})


def test_audit_on_ds007526_like_layout(tmp_path, monkeypatch, cfg):
    """BOM header, 'n/a' missing values, months-valued duration, no sessions, POSIX paths in outputs."""
    root = tmp_path / "data" / "raw" / "ds"
    rows = [("sub-001", "HC", "3.0", "n/a"), ("sub-002", "PD", "20.0", "24"), ("sub-003", "PD", "n/a", "12"),
            ("sub-004", "PD", "41.0", "6")]
    txt = "﻿participant_id\tgroup\tupdrs_part_iii\tage\tsex\tdisease_duration\n" + "".join(
        f"{p}\t{g}\t{t}\t60\tM\t{d}\n" for p, g, t, d in rows)
    root.mkdir(parents=True)
    (root / "participants.tsv").write_text(txt, encoding="utf-8")
    for p, *_ in rows:
        e = root / p / "eeg"
        e.mkdir(parents=True)
        (e / f"{p}_task-rest_eeg.set").write_bytes(b"x")
    c = copy.deepcopy(cfg)
    c["project"]["profile"] = "fixture"
    c["data"].update(raw_root=str(root), group_column="group", pd_group_value="PD", target_column="updrs_part_iii",
                     target_definition="t", target_instrument="MDS-UPDRS-III", target_range=[0, 132],
                     clinical_table="participants.tsv", clinical_join_keys={"participant": "participant_id", "visit": None},
                     covariate_columns={"age_years": "age", "sex": "sex", "disease_duration_years": "disease_duration"},
                     covariate_units={"disease_duration_years": "months"}, medication_state_column=None)
    monkeypatch.chdir(tmp_path)
    rep = run_audit(c)
    assert rep["n_pd"] == 3 and rep["n_included_pre_qc"] == 2
    assert rep["exclusion_counts"] == {"not_PD": 1, "missing_target": 1}
    a = pd.read_csv(tmp_path / "data/metadata/fixture/participants_audit.tsv", sep="\t").set_index("participant_id")
    assert a.loc["sub-002", "disease_duration_years"] == pytest.approx(2.0)
    assert a.loc["sub-004", "disease_duration_years"] == pytest.approx(0.5)
    paths = json.loads(a.loc["sub-002", "rest_file_paths_json"])
    assert paths and all("\\" not in p for p in paths)


def test_raw_psd_qc_is_freqs_then_power(cfg):
    """Regression: psd_array_welch returns (psds, freqs); the stored QC raw PSD must be (freqs, median power)."""
    from pd_eeg.preprocess import preprocess_recording

    sf, secs = 250.0, 70.0
    t = np.arange(int(sf * secs)) / sf
    rng = np.random.default_rng(0)
    X = 10e-6 * np.sin(2 * np.pi * 10 * t) + rng.normal(0, 2e-6, (8, t.size))
    raw = mne.io.RawArray(X, mne.create_info([f"c{i}" for i in range(8)], sf, "eeg"), verbose=False)
    c = copy.deepcopy(cfg)
    c["data"]["scalp_channel_pattern"] = None
    _, qc = preprocess_recording(raw, c)
    f, p = map(np.asarray, qc["psd_raw"])
    assert f.ndim == 1 and p.shape == f.shape and np.all(np.diff(f) > 0)
    assert 1 <= f[0] and f[-1] <= 45
    assert abs(f[np.argmax(p)] - 10) <= 0.5 and np.all(p > 0)


def test_nan_reference_position_does_not_break_interpolation():
    """Regression (ds007526): VREF position 'n/a' -> NaN dig point -> sphere fit SVD failure in interpolate_bads."""
    from pd_eeg.preprocess import drop_nonfinite_dig

    std = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "Fz", "Pz", "T7", "T8", "VREF"]
    rng = np.random.default_rng(0)
    raw = mne.io.RawArray(rng.normal(0, 1e-5, (len(names), 2500)), mne.create_info(names, 250.0, "eeg"), verbose=False)
    pos = {n: std[n] for n in names[:-1]}
    pos["VREF"] = np.array([np.nan, np.nan, np.nan])
    raw.set_montage(mne.channels.make_dig_montage(ch_pos=pos, coord_frame="head"), on_missing="ignore")
    assert drop_nonfinite_dig(raw) == ["VREF"]
    assert all(np.isfinite(d["r"]).all() for d in raw.info["dig"])
    r = raw.copy().pick(names[:-1])
    r.info["bads"] = ["C3"]
    r.interpolate_bads(reset_bads=True, verbose=False)            # raised "SVD did not converge" before the fix
    np.testing.assert_allclose(r.get_montage().get_positions()["ch_pos"]["Fz"], std["Fz"])
