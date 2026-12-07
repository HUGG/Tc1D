"""Tests for the thermochronometer age calculations (using tcages and MadTrax)."""

import numpy as np
import pytest
import tcages

from tc1d.tc1d import (
    calculate_ages_and_tcs,
    ft_ages,
    he_ages,
    init_params,
    myr2sec,
    write_ft_length_file,
)

# Linear cooling from 250 °C to 5 °C over 10 Myr with 2001 model time steps
N_STEPS = 2001
TIME_HISTORY = np.linspace(0.0, myr2sec(10.0), N_STEPS)  # Seconds since model start
TEMP_HISTORY = np.linspace(250.0, 5.0, N_STEPS)
ZEROS = np.zeros(N_STEPS)

# Names of the values returned by calculate_ages_and_tcs()
AGE_RESULT_NAMES = [
    "corr_ahe_age",
    "ahe_age",
    "ahe_temp",
    "aft_age",
    "aft_mean_ftl",
    "aft_temp",
    "corr_zhe_age",
    "zhe_age",
    "zhe_temp",
    "zft_age",
    "zft_temp",
    "aft_ftl_dist",
]

# Reference values for the history above with default parameters, calculated
# with Tc1D 0.6.0. These are identical to the values from Tc1D 0.5.0, which
# used its own builds of the RDAAM and ketch codes.
REFERENCE = {
    "corr_ahe_age": 2.5689239501953125,
    "ahe_age": 1.9182968139648438,
    "ahe_temp": 67.93863677978516,
    "aft_age": 4.444220682137267,
    "aft_mean_ftl": 13.960710718804542,
    "aft_temp": 113.88340671236304,
    "corr_zhe_age": 4.8090362548828125,
    "zhe_age": 3.8649368286132812,
    "zhe_temp": 122.82138824462892,
    "zft_age": 9.433681207174121,
    "zft_temp": 236.12518957576597,
}


def calculate_ages(
    time_history, temp_history, depth_history, pressure_history, **param_updates
):
    """Calculates ages for a thermal history using calculate_ages_and_tcs().

    The parameter values can be changed using keyword arguments. The values
    returned by calculate_ages_and_tcs() are returned in a dictionary using the
    names in AGE_RESULT_NAMES.
    """
    params = init_params(verbose=0, **param_updates)
    results = calculate_ages_and_tcs(
        params, time_history, temp_history, depth_history, pressure_history
    )
    return dict(zip(AGE_RESULT_NAMES, results))


def run_age_calculation(**param_updates):
    """Calculates ages for the test history above (see calculate_ages())."""
    return calculate_ages(TIME_HISTORY, TEMP_HISTORY, ZEROS, ZEROS, **param_updates)


def linear_cooling_ages(temp_start, duration, n_points, depth_start, **param_updates):
    """Calculates ages for linear cooling from temp_start to 10 °C (see
    calculate_ages()).

    Cooling occurs over `duration` Myr with `n_points` points in the thermal
    history, and the depth decreases linearly from `depth_start` (m) to zero.
    """
    time_history = np.linspace(0.0, myr2sec(duration), n_points)
    temp_history = np.linspace(temp_start, 10.0, n_points)
    depth_history = np.linspace(depth_start, 0.0, n_points)
    pressure_history = depth_history * 2700.0 * 9.81
    return calculate_ages(
        time_history, temp_history, depth_history, pressure_history, **param_updates
    )


@pytest.fixture(autouse=True)
def run_in_tmp_path(tmp_path, monkeypatch):
    """Runs each test in an empty temporary directory."""
    monkeypatch.chdir(tmp_path)


def test_ages_match_reference():
    results = run_age_calculation()
    for name, expected in REFERENCE.items():
        assert results[name] == pytest.approx(expected, rel=1e-3), name


def test_age_order():
    results = run_age_calculation()
    assert (
        results["corr_ahe_age"]
        < results["aft_age"]
        < results["corr_zhe_age"]
        < results["zft_age"]
    )


def test_padding_succeeds_and_only_affects_zhe():
    """Padding used to repeat the oldest time point, which made RDAAM fail.

    With 2001 steps the output interval divides the history evenly, which
    triggered the failure. Padding at the starting temperature (250 °C) should
    only change the ZHe age, as the other systems are fully reset.
    """
    unpadded = run_age_calculation()
    padded = run_age_calculation(pad_time=10.0)
    assert padded["corr_ahe_age"] == pytest.approx(unpadded["corr_ahe_age"])
    assert padded["aft_age"] == pytest.approx(unpadded["aft_age"])
    assert padded["corr_zhe_age"] > unpadded["corr_zhe_age"]


@pytest.mark.parametrize("pad_time", [0.5, 2.5, 50.0])
def test_padding_added_to_unreset_ages(pad_time):
    """Ages that are not reset (cooling from 40 °C) should be older by about the
    padding time, also when it is not a whole number of Myr. The AHe and Ketcham
    AFT ages are not tested, as they are partially reset at 40 °C during the
    padding time."""
    ages = {}
    for pad in [0.0, pad_time]:
        ages[pad] = linear_cooling_ages(
            40.0, 20.0, 201, 5000.0, madtrax_aft=True, ketch_aft=False, pad_time=pad
        )
    for age in ["corr_zhe_age", "zft_age", "aft_age"]:
        increase = ages[pad_time][age] - ages[0.0][age]
        assert increase == pytest.approx(pad_time, rel=0.02), age


def test_padding_does_not_change_reset_madtrax_ages():
    """MadTrax AFT and ZFT ages that are reset (cooling from 400 °C) should not
    change with time padding. MadTrax uses at least 100 time steps, so the ages
    differ slightly as the padding makes the time steps longer."""
    ages = {}
    for pad in [0.0, 50.0]:
        ages[pad] = linear_cooling_ages(
            400.0, 20.0, 201, 5000.0, madtrax_aft=True, ketch_aft=False, pad_time=pad
        )
    assert ages[50.0]["aft_age"] == pytest.approx(ages[0.0]["aft_age"], abs=0.5)
    assert ages[50.0]["zft_age"] == pytest.approx(ages[0.0]["zft_age"], abs=0.5)


def test_track_length_file(tmp_path):
    results = run_age_calculation()
    write_ft_length_file(tmp_path / "ft_length.csv", results["aft_ftl_dist"])
    lines = (tmp_path / "ft_length.csv").read_text().splitlines()
    assert lines[0] == "Track length (um),Probability"
    data = np.loadtxt(tmp_path / "ft_length.csv", delimiter=",", skiprows=1)
    assert data.shape == (200, 2)
    assert data[0, 0] == pytest.approx(0.05)
    assert data[-1, 0] == pytest.approx(19.95)
    # Probability density integrates to 1 over 0.1 um bins
    assert data[:, 1].sum() * 0.1 == pytest.approx(1.0, abs=1e-3)
    # Mean length from the distribution matches the reported mean length
    mean_length = (data[:, 0] * data[:, 1]).sum() * 0.1
    assert mean_length == pytest.approx(results["aft_mean_ftl"], rel=1e-3)


def madtrax_aft_ages(madtrax_aft):
    """Returns the ages for linear cooling from 200 to 10 °C over 50 Myr using the
    MadTrax (madtrax_aft=True) or Ketcham AFT model."""
    return linear_cooling_ages(
        200.0, 50.0, 501, 8000.0, madtrax_aft=madtrax_aft, ketch_aft=not madtrax_aft
    )


def test_madtrax_aft_age_in_ma():
    madtrax = madtrax_aft_ages(madtrax_aft=True)
    ketcham = madtrax_aft_ages(madtrax_aft=False)
    # Age should be in Ma and comparable to the Ketcham age
    assert 0.0 < madtrax["aft_age"] < 50.0
    assert madtrax["aft_age"] == pytest.approx(ketcham["aft_age"], rel=0.2)
    assert 60.0 < madtrax["aft_temp"] < 150.0
    assert 0.0 < madtrax["aft_mean_ftl"] < 17.0


def test_madtrax_track_length_distribution():
    """The MadTrax track-length distribution uses 1-µm bins (see
    test_track_length_file for the Ketcham model)."""
    results = madtrax_aft_ages(madtrax_aft=True)
    length = results["aft_ftl_dist"][:, 0]
    prob = results["aft_ftl_dist"][:, 1]
    # 1-µm bins from 0-1 µm to 16-17 µm
    assert len(length) == 17
    assert length[0] == 0.5
    assert length[-1] == 16.5
    # Probability densities should integrate to one, and the mean length should
    # match the mean length from the age model
    assert prob.sum() == pytest.approx(1.0, abs=1e-3)
    assert (length * prob).sum() == pytest.approx(results["aft_mean_ftl"], abs=0.05)


def test_wrappers_match_tcages():
    times = [0.0, 5.0, 10.0]
    temps = [5.0, 100.0, 250.0]
    grains = dict(
        ap_rad=60.0,
        ap_uranium=10.0,
        ap_thorium=40.0,
        zr_rad=60.0,
        zr_uranium=100.0,
        zr_thorium=40.0,
    )
    he = tcages.he_ages(
        times,
        temps,
        ap_rad=60.0,
        ap_u=10.0,
        ap_th=40.0,
        zr_rad=60.0,
        zr_u=100.0,
        zr_th=40.0,
    )
    assert he_ages(times, temps, **grains) == (he.ahe, he.ahe_corr, he.zhe, he.zhe_corr)
    aft = tcages.aft_age(times, temps)
    aft_age, aft_mean_length, aft_ftl_dist = ft_ages(times, temps)
    assert (aft_age, aft_mean_length) == (aft.age, aft.mean_length)
    assert np.array_equal(aft_ftl_dist[:, 0], aft.lengths)
    assert np.array_equal(aft_ftl_dist[:, 1], aft.pdf)


def test_failed_age_calculation_raises():
    """A failed RDAAM calculation raises an exception instead of exiting."""
    with pytest.raises(tcages.TcagesError):
        he_ages(
            [0.0, 5.0, 10.0, 10.0],
            [5.0, 100.0, 250.0, 250.0],
            ap_rad=60.0,
            ap_uranium=10.0,
            ap_thorium=40.0,
            zr_rad=60.0,
            zr_uranium=100.0,
            zr_thorium=40.0,
        )
