import numpy as np
import pytest

from pd_eeg.features import band_features, epoch_psd, integrate_band, participant_feature_vectors, REGIONS
from pd_eeg.preprocess import check_units, epoch_starts, union_duration

BANDS = {"delta": (1., 4.), "theta": (4., 8.), "alpha": (8., 13.), "low_beta": (13., 20.), "high_beta": (20., 30.), "gamma": (30., 45.)}


def sine_epochs(freq, amp_v, n_ep=4, ch=2, sf=250.):
    t = np.arange(1000) / sf
    x = amp_v * np.sin(2 * np.pi * freq * t)
    return np.tile(x, (n_ep, ch, 1))


@pytest.mark.parametrize("freq,band", [(10.0, "alpha"), (20.5, "high_beta")])
def test_known_frequency_concentrates_power(freq, band):
    psd, fr = epoch_psd(sine_epochs(freq, 20e-6))
    bf = band_features(psd, fr, BANDS)
    rel = {b: v[1].mean() for b, v in bf.items()}
    assert max(rel, key=rel.get) == band and rel[band] > 0.9
    assert abs(sum(rel.values()) - 1) < 1e-9                     # relative powers sum to one per epoch/channel
    total = integrate_band(psd, fr, 1, 45)
    parts = sum(integrate_band(psd, fr, lo, hi) for lo, hi in BANDS.values())
    np.testing.assert_allclose(total, parts, rtol=1e-9)           # bands partition the 1-45 Hz integral


def test_unit_conversion_microvolt_sine():
    # 20 uV amplitude sine -> variance A^2/2 = 200 uV^2 = 2e-10 V^2 ; integrated PSD must match in volts
    psd, fr = epoch_psd(sine_epochs(10.0, 20e-6))
    p = integrate_band(psd, fr, 1, 45).mean()
    assert p == pytest.approx(2e-10, rel=0.25)
    assert check_units(sine_epochs(10.0, 20e-6)[0]) is None
    assert check_units(sine_epochs(10.0, 20.0)[0]) is not None    # microvolts mistaken for volts must fail QC


def test_unique_clean_duration_counts_overlap_once():
    sf = 250
    iv = [(0, 4 * sf), (2 * sf, 6 * sf), (4 * sf, 8 * sf)]
    assert union_duration(iv, sf) == 8.0                         # not 12
    assert union_duration([], sf) == 0.0


def test_epochs_half_open_and_bad_span():
    assert epoch_starts(2500, 1000, 500) == [0, 500, 1000, 1500]
    assert all(s + 1000 <= 2500 for s in epoch_starts(2500, 1000, 500))
    mask = np.zeros(2500, bool); mask[1200] = True
    assert epoch_starts(2500, 1000, 500, mask) == [0, 1500]     # windows touching the bad sample are skipped


def test_one_supervised_row_per_participant_regardless_of_epochs():
    ch = ["Fp1", "C3", "P3", "O1", "T7"]
    region_of = {"Fp1": "frontal", "C3": "central", "P3": "parietal", "O1": "occipital", "T7": "temporal"}
    rng = np.random.default_rng(0)
    for n_ep in (3, 30):
        psd = np.abs(rng.standard_normal((n_ep, 5, 89))) * 1e-12 + 1e-13
        fr = np.linspace(1, 45, 89)
        vec, _ = participant_feature_vectors(psd, fr, ch, region_of, BANDS)
        assert len(vec["channel"]) == 5 * 6 * 2 and len(vec["region"]) == len(REGIONS) * 12 and len(vec["band"]) == 12
