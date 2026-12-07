import numpy as np
import pytest
import argparse
import tcages
import ast
import inspect
import textwrap
import tc1d.tc1d_cli as tc1d_cli
from pathlib import Path
from tc1d.tc1d import yr2sec, myr2sec, kilo2base, milli2base, micro2base
from tc1d.tc1d import (
    BATCH_ONLY_PARAMS,
    SINGLE_VALUE_PARAMS,
    mmyr2ms,
    deg2rad,
    round_to_base,
    calculate_eu,
    calculate_explicit_stability,
    read_ero_stages_from_yaml,
    erosion_constant,
    erosion_linear,
    erosion_exponential,
    calculate_erosion_rate,
    calculate_exhumation_magnitude,
    calculate_ages_and_tcs,
    calculate_misfit,
    calculate_num_steps,
    check_erosion_start_time,
    check_measured_ages,
    check_run_type,
    check_starting_depths,
    define_bc_rows,
    disable_output_for_inversions,
    exceeds_ero_type2_limits,
    find_lab_depth,
    format_lab_depth,
    get_file_suffix,
    get_history_indices,
    get_pad_times,
    get_tt_path,
    get_particle_temp_and_pressure,
    init_params,
    linear_interpolator,
    prep_model,
    read_age_data_file,
    run_model,
    save_ttdp_history,
    set_aft_model,
    set_run_flags,
    temp_ss_implicit,
    temp_transient_crank_nicolson,
    temp_transient_explicit,
    temp_transient_implicit,
    update_materials,
    UnstableSolutionError,
)
from tc1d.tc1d_cli import (
    _apply_yaml_to_args,
    _cli_warning,
    _validate_yaml_keys,
    _load_yaml_dict,
    YAML_ALLOWED_KEYS,
    YAML_INVERSION_ALLOWED_KEYS,
)

"""
Functions in tc1d.py with their own tests (*) and without (-). Functions without
their own tests may still be covered by tests of other functions or by tests that
run models (noted in parentheses). Tests for the age calculations are in
test_ages.py.

# Screen output
- vprint
- echo_model_info
- echo_model_inputs (through TestScreenOutput)

# Conversions
* yr2sec
* myr2sec
* kilo2base
* milli2base
* micro2base
* mmyr2ms
* deg2rad
* round_to_base
* linear_interpolator
- tt_hist_to_ma

# Thermal
- calculate_heat_flow
* calculate_explicit_stability
- calculate_peclet_number
- calculate_nd_heat_prod
- adiabat
- _define_interior_matrix_coefficients
* define_bc_rows
- _build_banded_array_with_bcs
* temp_ss_implicit
* temp_transient_explicit
* temp_transient_implicit
* temp_transient_crank_nicolson
- create_intrusion
- apply_intrusion
* get_particle_temp_and_pressure
* check_starting_depths
* calculate_num_steps

# Materials
* update_materials
* find_lab_depth
* format_lab_depth
- calculate_crust_solidus
- calculate_mantle_solidus

# Density
- calculate_pressure
- update_density
- calculate_isostatic_elevation (through TestElevationHistory)

# Chronometers
* calculate_eu
* he_ages (test_ages.py)
* ft_ages (test_ages.py)
- calculate_closure_temp
* calculate_ages_and_tcs
* set_aft_model
* calculate_misfit
* check_measured_ages

# Erosion
- init_ero_types
- parse_ero_stage_row (through read_ero_stages_from_yaml tests)
* read_ero_stages_from_yaml
- _stage_idx_from_na_param_name (through inversion tests for ero_type 0)
- _get_stage_param_value (through check_run_type tests)
- _collect_ero_stage_duration_bounds (through check_run_type tests)
- _collect_ero_stage_param_bounds (through check_run_type tests)
- _apply_na_stage_durations
- _apply_na_stage_params (through inversion tests for ero_type 0)
- _rebuild_ero_stages_from_sample (through inversion tests for ero_type 0)
* erosion_constant
* erosion_linear
* erosion_exponential
* calculate_erosion_rate
* calculate_exhumation_magnitude
* check_erosion_start_time

# Plotting
- plot_predictions_no_data
- plot_predictions_with_data
- plot_measurements

# Input/output
- get_write_increment
* get_history_indices
* get_pad_times
* get_tt_path
- save_tt_history
* save_ttdp_history
- get_file_prefix (through TestBatchOutputFiles)
* get_file_suffix
- write_thermal_histories (through TestTimeSteps, TestPastAges)
* write_ft_length_file (test_ages.py)
* read_age_data_file
- create_output_directory
- log_output (through TestLogFile)

# Inversions
* exceeds_ero_type2_limits
* log_prior
* log_likelihood
- log_probability (through MCMC runs in TestLogFile and TestSingleParameterInversion)

# Structure
* init_params
- _input_names (through check_run_type tests)
* check_run_type
* set_run_flags
* disable_output_for_inversions
- copy_params_for_silent_run (through batch and inversion runs)
* prep_model
- batch_run (through batch runs in TestLogFile, TestBatchOutputFiles, TestPrepModel)
- batch_run_na (through NA runs in TestInversionLimits, TestLogFile, TestCrashFixes)
- batch_run_mcmc (through MCMC runs in TestLogFile and TestSingleParameterInversion)
* run_model
"""


def prep_model_batch_keys():
    """Returns the names of the parameters that can have more than one value
    (batch_keys in prep_model()) without running prep_model()."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(prep_model)))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "batch_keys"
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("Could not find batch_keys in prep_model().")


def run_forward(monkeypatch, tmp_path, **kwargs):
    """Runs a short forward model in tmp_path and returns its parameters.

    By default, the model runs for 1 Myr with 2 km of erosion at a constant rate.
    Any of the default values can be changed using keyword arguments.
    """
    monkeypatch.chdir(tmp_path)
    model = dict(
        time=1.0,
        dt=20000.0,
        nx=21,
        ero_type=1,
        ero_option1=2.0,
        plot_results=False,
        verbose=0,
    )
    model.update(kwargs)
    params = init_params(**model)
    prep_model(params)
    return params


# Measured ages used for inversions in the tests
SAMPLE_DATA_FILE = str(Path(__file__).parent.parent / "data" / "sample_data.csv")


def cli_config(run_type, erosion_model, general=None, **sections):
    """Returns the contents of a tc1d-cli YAML input file as a dictionary.

    Additional values for the general section can be given in `general`, and
    other sections can be given as keyword arguments. Inversions (NA and MCMC)
    use the measured ages in SAMPLE_DATA_FILE unless the observations section
    is given.
    """
    config = {
        "general": {"run_type": run_type, **(general or {})},
        "erosion_model": erosion_model,
    }
    if run_type in ["na", "mcmc"]:
        config["observations"] = {"obs_age_file": SAMPLE_DATA_FILE}
    config.update(sections)
    return config


def run_cli(monkeypatch, tmp_path, config, run_drivers=False):
    """Runs tc1d-cli in tmp_path using a YAML input file with the given contents.

    Unless run_drivers is True, run_model() and the batch, NA, and MCMC drivers
    are not run, and the parameters passed to them are returned.
    """
    import yaml
    import tc1d.tc1d as tc1d_module

    input_file = tmp_path / "input.yaml"
    input_file.write_text(yaml.safe_dump(config))

    captured = {}

    def fake_driver(params, batch_params=None):
        captured["params"] = params

    if not run_drivers:
        for driver in ["run_model", "batch_run", "batch_run_na", "batch_run_mcmc"]:
            monkeypatch.setattr(tc1d_module, driver, fake_driver)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["tc1d-cli", "--input-file", str(input_file)])
    tc1d_cli.main()
    return captured.get("params")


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


def linear_cooling_ages(temp_start, duration, n_points, depth_start, **param_updates):
    """Returns the ages for linear cooling from temp_start to 10 °C.

    Cooling occurs over `duration` Myr with `n_points` points in the thermal
    history, and the depth decreases linearly from `depth_start` (m) to zero. The
    values returned by calculate_ages_and_tcs() are returned in a dictionary
    using the names in AGE_RESULT_NAMES.
    """
    time_history = np.linspace(0.0, myr2sec(duration), n_points)
    temp_history = np.linspace(temp_start, 10.0, n_points)
    depth_history = np.linspace(depth_start, 0.0, n_points)
    pressure_history = depth_history * 2700.0 * 9.81
    params = init_params(verbose=0, **param_updates)
    results = calculate_ages_and_tcs(
        params,
        time_history,
        temp_history,
        depth_history,
        pressure_history,
    )
    return dict(zip(AGE_RESULT_NAMES, results))


class TestConversions:
    def test_yr2sec(self):
        year_in_seconds = 31557600.0
        assert yr2sec(time_yr=1.0) == year_in_seconds

    def test_myr2sec(self):
        myr_in_seconds = 31557600000000.0
        assert myr2sec(time_myr=1.0) == myr_in_seconds

    def test_kilo2base(self):
        kilo = 1000.0
        assert kilo2base(value=1.0) == kilo

    def test_milli2base(self):
        milli = 1.0e-3
        assert milli2base(value=1.0) == milli

    def test_micro2base(self):
        micro = 1.0e-6
        assert micro2base(value=1.0) == micro

    def test_mmyr2ms(self):
        mmyr_in_ms = 3.168808781e-11
        assert round(mmyr2ms(rate=1.0), 20) == mmyr_in_ms

    def test_deg2rad(self):
        deg2rad_test_value1 = np.pi
        deg2rad_test_value2 = np.pi / 3.0
        deg2rad_test_value3 = 2.0 * np.pi
        assert round(deg2rad(value=180.0), 20) == round(deg2rad_test_value1, 20)
        assert round(deg2rad(value=60.0), 20) == round(deg2rad_test_value2, 20)
        assert round(deg2rad(value=360.0), 20) == round(deg2rad_test_value3, 20)

    def test_round_to_base(self):
        round_to_base_test_value1 = 750.0
        round_to_base_test_value2 = 10.0
        round_to_base_test_value3 = 5000.0
        assert round_to_base(x=747.39, base=50) == round_to_base_test_value1
        assert round_to_base(x=14.9, base=10) == round_to_base_test_value2
        assert round_to_base(x=4500.1, base=1000) == round_to_base_test_value3


# class TestThermal:


class TestChronometers:
    def test_calculate_eu(self):
        calculate_eu_test_value1 = 100.0
        calculate_eu_test_value2 = 23.8
        calculate_eu_test_value3 = 247.6
        assert (
            round(calculate_eu(uranium=100.0, thorium=0.0), 10)
            == calculate_eu_test_value1
        )
        assert (
            round(calculate_eu(uranium=0.0, thorium=100.0), 10)
            == calculate_eu_test_value2
        )
        assert (
            round(calculate_eu(uranium=200.0, thorium=200.0), 10)
            == calculate_eu_test_value3
        )


class TestErosionType0:
    # Test: constant stage law returns the constant rate regardless of time.
    def test_erosion_constant(self):
        assert erosion_constant(0.0, 0.12) == 0.12
        assert erosion_constant(5.0, -0.03) == -0.03

    # Test: linear stage law interpolates correctly at start, mid, and end of the stage.
    def test_erosion_linear(self):
        assert erosion_linear(0.0, 0.0, 1.0, 10.0) == 0.0
        assert erosion_linear(10.0, 0.0, 1.0, 10.0) == 1.0
        assert erosion_linear(5.0, 0.0, 1.0, 10.0) == 0.5

    # Test: exponential stage law equals r_start at t=0 and approaches r_target for large time.
    def test_erosion_exponential(self):
        r = erosion_exponential(0.0, 1.0, 0.0, 2.0)
        assert abs(r - 1.0) < 1e-12

        r = erosion_exponential(1e6, 1.0, 0.0, 2.0)
        assert abs(r - 0.0) < 1e-12

    def test_read_ero_stages_from_yaml_erosion_rate(self):
        raw = [
            {
                "type": "constant",
                "unit": "erosion_rate",
                "duration_myr": 5.0,
                "parameter1": 0.1,
            },
            {
                "type": "linear",
                "unit": "erosion_rate",
                "duration_myr": 5.0,
                "parameter1": 0.1,
                "parameter2": 0.3,
            },
            {
                "type": "exponential",
                "unit": "erosion_rate",
                "duration_myr": 5.0,
                "parameter1": 0.3,
                "parameter2": 2.0,
                "parameter3": 0.1,
            },
        ]

        stages = read_ero_stages_from_yaml(raw)
        assert len(stages) == 3
        assert stages[0]["type"] == "constant"
        assert stages[0]["unit"] == "erosion_rate"
        assert stages[0]["duration_myr"] == 5.0
        assert stages[0]["input_params"] == [0.1, None, None]
        assert stages[2]["input_params"] == [0.3, 2.0, 0.1]

    def test_read_ero_stages_from_yaml_thickness(self):
        raw = [
            {
                "type": "constant",
                "unit": "thickness",
                "duration_myr": 5.0,
                "parameter1": 0.5,
            },
            {
                "type": "linear",
                "unit": "thickness",
                "duration_myr": 5.0,
                "parameter1": 1.0,
                "parameter2": 0.6,
            },
            {
                "type": "exponential",
                "unit": "thickness",
                "duration_myr": 5.0,
                "parameter1": 1.5,
                "parameter2": 2.0,
                "parameter3": 0.5,
            },
        ]

        stages = read_ero_stages_from_yaml(raw)
        assert len(stages) == 3
        assert stages[1]["input_params"] == [1.0, 0.6, None]
        assert stages[2]["input_params"] == [1.5, 2.0, 0.5]

    def test_read_ero_stages_from_yaml_errors(self):
        # tau <= 0 should fail
        raw = [
            {
                "type": "exponential",
                "unit": "erosion_rate",
                "duration_myr": 5.0,
                "parameter1": 0.1,
                "parameter2": 0.0,
                "parameter3": 0.2,
            }
        ]
        with pytest.raises(ValueError):
            read_ero_stages_from_yaml(raw)

        # s out of bounds should fail
        raw2 = [
            {
                "type": "linear",
                "unit": "thickness",
                "duration_myr": 5.0,
                "parameter1": 1.0,
                "parameter2": 1.2,
            }
        ]
        with pytest.raises(ValueError):
            read_ero_stages_from_yaml(raw2)

    def test_read_ero_stages_from_yaml_bad_float(self):
        raw = [
            {
                "type": "constant",
                "unit": "erosion_rate",
                "duration_myr": 5.0,
                "parameter1": "abc",
            }
        ]
        with pytest.raises(ValueError):
            read_ero_stages_from_yaml(raw)

    # Test: calculate_exhumation_magnitude for type0 constant rate (no truncation): r_const * duration.
    def test_calculate_exhumation_magnitude_type0_constant_rate(self):
        raw = [
            {
                "type": "constant",
                "unit": "erosion_rate",
                "duration_myr": 10.0,
                "parameter1": 0.2,
            }
        ]
        stages = read_ero_stages_from_yaml(raw)

        t_total_sec = myr2sec(10.0)
        mag_km, fw = calculate_exhumation_magnitude(
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            t_total_sec,
            stages,
        )
        assert abs(mag_km - 2.0) < 1e-10
        assert fw is False

    # Test: calculate_exhumation_magnitude truncates integration when total stage duration exceeds t_total.
    def test_calculate_exhumation_magnitude_type0_truncation_constant(self):
        raw = [
            {
                "type": "constant",
                "unit": "erosion_rate",
                "duration_myr": 10.0,
                "parameter1": 0.2,
            }
        ]
        stages = read_ero_stages_from_yaml(raw)

        t_total_sec = myr2sec(5.0)
        # The stage (10 Myr) is longer than the model (5 Myr)
        with pytest.warns(RuntimeWarning, match="exceeds t_total"):
            mag_km, fw = calculate_exhumation_magnitude(
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                t_total_sec,
                stages,
            )
        assert abs(mag_km - 1.0) < 1e-10
        assert fw is False

    # Test: calculate_exhumation_magnitude for type0 linear rate matches analytic integral (mean rate * duration).
    def test_calculate_exhumation_magnitude_type0_linear_rate(self):
        raw = [
            {
                "type": "linear",
                "unit": "erosion_rate",
                "duration_myr": 10.0,
                "parameter1": 0.0,
                "parameter2": 1.0,
            }
        ]
        stages = read_ero_stages_from_yaml(raw)

        t_total_sec = myr2sec(10.0)
        mag_km, fw = calculate_exhumation_magnitude(
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            t_total_sec,
            stages,
        )
        assert abs(mag_km - 5.0) < 1e-10
        assert fw is False

    # Test: calculate_exhumation_magnitude for type0 exponential rate matches analytic integral.
    def test_calculate_exhumation_magnitude_type0_exponential_rate(self):
        raw = [
            {
                "type": "exponential",
                "unit": "erosion_rate",
                "duration_myr": 10.0,
                "parameter1": 1.0,
                "parameter2": 2.0,
                "parameter3": 0.0,
            }
        ]
        stages = read_ero_stages_from_yaml(raw)

        t_total_sec = myr2sec(10.0)
        mag_km, fw = calculate_exhumation_magnitude(
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            t_total_sec,
            stages,
        )

        expected = 2.0 * (1.0 - np.exp(-5.0))
        assert abs(mag_km - expected) < 1e-10
        assert fw is False

    # Test: calculate_erosion_rate returns zero after the last stage when sum(stage durations) < t_total.
    def test_calculate_erosion_rate_tail_to_zero(self):
        # One stage: 5 Myr at 0.2 km/Myr, but model time longer -> tail=0
        raw = [
            {
                "type": "constant",
                "unit": "erosion_rate",
                "duration_myr": 5.0,
                "parameter1": 0.2,
            }
        ]
        stages = read_ero_stages_from_yaml(raw)

        params = {
            "ero_type": 0,
            "ero_stages": stages,
            "ero_total_stage_sec": sum(st["dt_sec"] for st in stages),
            "crustal_uplift": False,
        }

        x = np.array([0.0, 1000.0])
        vx_array = np.zeros_like(x)

        t_total_sec = myr2sec(20.0)
        dt_sec = myr2sec(0.01)
        current_time = myr2sec(10.0)
        moho_depth = 0.0

        vx_array, vx_surf, vx_max, fault_depth = calculate_erosion_rate(
            params,
            dt_sec,
            t_total_sec,
            current_time,
            x,
            vx_array,
            0.0,
            moho_depth,
            False,
            0.0,
        )

        assert abs(vx_surf - 0.0) < 1e-30

    # Test: calculate_erosion_rate switches stages correctly around a stage boundary (no off-by-one).
    def test_calculate_erosion_rate_stage_switching(self):
        raw = [
            {
                "type": "constant",
                "unit": "erosion_rate",
                "duration_myr": 5.0,
                "parameter1": 0.2,
            },
            {
                "type": "constant",
                "unit": "erosion_rate",
                "duration_myr": 5.0,
                "parameter1": 0.0,
            },
        ]
        stages = read_ero_stages_from_yaml(raw)

        params = {
            "ero_type": 0,
            "ero_stages": stages,
            "ero_total_stage_sec": sum(st["dt_sec"] for st in stages),
            "crustal_uplift": False,
        }

        x = np.array([0.0, 1000.0])
        vx_array = np.zeros_like(x)
        t_total_sec = myr2sec(20.0)
        dt_sec = myr2sec(0.001)  # small dt to reduce boundary ambiguity
        moho_depth = 0.0

        # Just before boundary (still stage 1)
        vx_array, vx_surf, vx_max, fault_depth = calculate_erosion_rate(
            params,
            dt_sec,
            t_total_sec,
            myr2sec(4.999),
            x,
            vx_array,
            0.0,
            moho_depth,
            False,
            0.0,
        )
        assert abs(vx_surf - mmyr2ms(0.2)) < 1e-25

        # Just after boundary (stage 2)
        vx_array, vx_surf, vx_max, fault_depth = calculate_erosion_rate(
            params,
            dt_sec,
            t_total_sec,
            myr2sec(5.001),
            x,
            vx_array,
            0.0,
            moho_depth,
            False,
            0.0,
        )
        assert abs(vx_surf - 0.0) < 1e-30


class TestConfigurationConsistency:
    PARAM_ALIASES = {
        "length": "max_depth",
        "time": "t_total",
        "mantle_adiabat": "mantle_adiabat",
        "calc_ages": "calc_ages",
        "plot_results": "plot_results",
        "display_plots": "display_plots",
        "plot_ma": "plot_ma",
        "debug": "verbose",
    }

    def test_yaml_additional_cli_mappings(self):
        """
        Test that YAML parameters with corresponding CLI arguments are
        correctly transferred to the argparse Namespace.
        """

        # Minimal argparse-like namespace containing the parameters
        # tested here.
        args = argparse.Namespace(
            mantle_velocity=[0.0],
            plot_density=False,
            plot_elevation_history=False,
            plot_peclet_number=False,
            plot_ft_length_dist=False,
        )

        # Minimal YAML-like dictionary.
        yaml_config = {
            "erosion_model": {
                "mantle_velocity": 1.5,
            },
            "plotting": {
                "plot_density": True,
                "plot_elevation_history": True,
                "plot_peclet_number": True,
                "plot_ft_length_dist": True,
            },
        }

        _apply_yaml_to_args(args, yaml_config)

        assert args.mantle_velocity == [1.5]
        assert args.plot_density is True
        assert args.plot_elevation_history is True
        assert args.plot_peclet_number is True
        assert args.plot_ft_length_dist is True

    def test_yaml_unknown_key_raises_error(self):
        yaml_config = {
            "thermal_model": {
                "explicit": False,
            }
        }

        with pytest.raises(ValueError, match="explicit"):
            _validate_yaml_keys(yaml_config)

    def test_yaml_unknown_section_raises_error(self):
        yaml_config = {
            "old_thermal_options": {
                "temp_base": 1300.0,
            }
        }

        with pytest.raises(ValueError, match="old_thermal_options"):
            _validate_yaml_keys(yaml_config)

    def test_reference_yaml_schema_is_valid(self):
        """
        Test that the complete reference YAML only contains sections and keys
        supported by the current tc1d-cli YAML interface.
        """

        yaml_path = (
            Path(__file__).parent.parent / "data" / "tc1d_reference_complete.yaml"
        )

        yaml_config = _load_yaml_dict(yaml_path)

        # Raises ValueError if an unsupported section or key is present.
        _validate_yaml_keys(yaml_config)

    def test_init_params_matches_internal_parameter_dict(self):
        """
        Check that user-facing parameters defined by tc1d.init_params()
        are represented in the internal Tc1D parameter dictionary.
        """

        # Get argument names from the Python API.
        signature = inspect.signature(init_params)
        api_params = set(signature.parameters.keys())

        # Translate intentionally different API/internal names.
        translated_api_params = {
            self.PARAM_ALIASES.get(name, name) for name in api_params
        }

        # Get the actual internal parameter keys returned by init_params().
        actual_params = set(init_params().keys())

        # Every API parameter should have an internal representation.
        missing = translated_api_params - actual_params

        assert not missing, (
            "Parameters defined in init_params() are missing from the "
            f"internal params dictionary: {sorted(missing)}"
        )

    def _get_cli_params_dict_keys(self):
        """
        Extract the keys of the params dictionary built inside tc1d_cli.main()
        without executing the CLI.
        """

        source = inspect.getsource(tc1d_cli.main)
        tree = ast.parse(textwrap.dedent(source))

        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "params":
                        if isinstance(node.value, ast.Dict):
                            return {
                                key.value
                                for key in node.value.keys
                                if isinstance(key, ast.Constant)
                                and isinstance(key.value, str)
                            }

        raise AssertionError(
            "Could not find the params dictionary inside tc1d_cli.main()."
        )

    def _get_cli_argument_dests(self):
        """
        Extract argparse destination names defined in tc1d_cli.main()
        without executing the CLI.
        """

        source = inspect.getsource(tc1d_cli.main)
        tree = ast.parse(textwrap.dedent(source))

        dests = set()

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue

            # Look only for calls such as:
            # group.add_argument(...)
            # parser.add_argument(...)
            if not (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
            ):
                continue

            # Prefer an explicit argparse dest=...
            dest = None

            for keyword in node.keywords:
                if (
                    keyword.arg == "dest"
                    and isinstance(keyword.value, ast.Constant)
                    and isinstance(keyword.value.value, str)
                ):
                    dest = keyword.value.value
                    break

            # If dest= is absent, derive it from the long option.
            # Example: --debug -> debug
            if dest is None:
                long_options = [
                    arg.value
                    for arg in node.args
                    if isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and arg.value.startswith("--")
                ]

                if long_options:
                    dest = long_options[0][2:].replace("-", "_")

            if dest is not None:
                dests.add(dest)

        return dests

    def _get_yaml_keys_referenced_by_apply_function(self):
        """
        Extract YAML key names referenced inside _apply_yaml_to_args()
        without executing the function.
        """

        source = inspect.getsource(_apply_yaml_to_args)
        tree = ast.parse(textwrap.dedent(source))

        referenced_keys = set()

        # Collect string constants appearing in the function.
        # YAML keys are explicitly referenced either in:
        #   if "key" in section:
        # or in tuples such as:
        #   for k in ("key1", "key2", ...)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                referenced_keys.add(node.value)

        # ero_option1..10 are generated dynamically in _apply_yaml_to_args()
        # using f"ero_option{i}", so they do not appear as literal strings
        # in the function source inspected above.
        referenced_keys.update({f"ero_option{i}" for i in range(1, 11)})

        return referenced_keys

    def test_cli_params_match_internal_params(self):
        """
        Check that the parameter dictionary built by tc1d-cli is consistent
        with the internal parameter dictionary returned by init_params().
        """

        cli_params = self._get_cli_params_dict_keys()
        internal_params = set(init_params().keys())

        # Parameters intentionally created only by the CLI.
        cli_only = {
            "cmd_line_call",
            "ero_stages_template",
        }

        missing_from_cli = internal_params - cli_params
        unexpected_in_cli = cli_params - internal_params - cli_only

        assert not missing_from_cli, (
            "Internal Tc1D parameters missing from tc1d-cli params dictionary: "
            f"{sorted(missing_from_cli)}"
        )

        assert not unexpected_in_cli, (
            "Unexpected parameters in tc1d-cli params dictionary: "
            f"{sorted(unexpected_in_cli)}"
        )

    def test_cli_arguments_are_represented_in_yaml_schema(self):
        """
        Check that user-configurable CLI arguments are represented in the
        YAML schema, except for arguments intentionally specific to the CLI.
        """

        cli_args = self._get_cli_argument_dests()

        yaml_keys = set()

        for section, keys in YAML_ALLOWED_KEYS.items():
            if section == "inversion":
                continue

            yaml_keys.update(keys)

        for keys in YAML_INVERSION_ALLOWED_KEYS.values():
            yaml_keys.update(keys)

        cli_only = {
            "version",
            "input_file",
        }

        missing_from_yaml = cli_args - yaml_keys - cli_only

        assert not missing_from_yaml, (
            f"CLI arguments missing from the YAML schema: {sorted(missing_from_yaml)}"
        )

    def test_yaml_schema_keys_are_applied_by_cli(self):
        """
        Check that every key declared valid in the YAML schema is referenced
        by _apply_yaml_to_args(), preventing valid YAML keys from being
        silently ignored.
        """

        referenced_keys = self._get_yaml_keys_referenced_by_apply_function()

        # Flatten all standard YAML keys.
        schema_keys = set()

        for section, keys in YAML_ALLOWED_KEYS.items():
            if section == "inversion":
                continue

            schema_keys.update(keys)

        # Add the nested inversion parameter keys.
        for keys in YAML_INVERSION_ALLOWED_KEYS.values():
            schema_keys.update(keys)

        missing_from_apply = schema_keys - referenced_keys

        assert not missing_from_apply, (
            "YAML schema keys not handled by _apply_yaml_to_args(): "
            f"{sorted(missing_from_apply)}"
        )

    def _get_cli_list_arguments(self):
        """
        Extract the argparse destination names and value types of the CLI
        arguments that accept more than one value (nargs="+") without executing
        the CLI.
        """

        source = inspect.getsource(tc1d_cli.main)
        tree = ast.parse(textwrap.dedent(source))

        list_args = {}
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
            ):
                continue
            keywords = {keyword.arg: keyword.value for keyword in node.keywords}
            nargs = keywords.get("nargs")
            if isinstance(nargs, ast.Constant) and nargs.value == "+":
                if "dest" in keywords:
                    dest = keywords["dest"].value
                else:
                    # Derive dest from the long option (e.g., --t-plots -> t_plots)
                    dest = next(
                        arg.value[2:].replace("-", "_")
                        for arg in node.args
                        if isinstance(arg, ast.Constant)
                        and str(arg.value).startswith("--")
                    )
                value_type = {"int": int, "float": float}[keywords["type"].id]
                list_args[dest] = value_type

        return list_args

    @pytest.mark.parametrize(
        "yaml_value, expected", [([1, 2], [1, 2]), (1, [1])], ids=["list", "scalar"]
    )
    def test_yaml_lists_for_cli_list_arguments(self, yaml_value, expected):
        """
        Check that every CLI argument that accepts more than one value (e.g., for
        batch runs and inversions) also accepts a list in YAML input files, and
        that single values are stored as one-element lists, as on the command
        line.
        """

        list_args = self._get_cli_list_arguments()

        yaml_config = {}
        for section, keys in YAML_ALLOWED_KEYS.items():
            for key in keys & set(list_args):
                yaml_config.setdefault(section, {})[key] = yaml_value

        # Every CLI list argument should be in the YAML schema
        yaml_list_keys = {key for keys in yaml_config.values() for key in keys}
        assert yaml_list_keys == set(list_args)

        args = argparse.Namespace()
        _apply_yaml_to_args(args, yaml_config)

        for key, value_type in list_args.items():
            value = getattr(args, key)
            assert value == expected, key
            assert all(type(v) is value_type for v in value), key

    def test_yaml_lists_in_batch_run(self, monkeypatch, tmp_path):
        """A batch run defined in a YAML input file with lists of values in the
        geometry_time and thermal_model sections runs a model for each
        combination of values."""
        config = cli_config(
            "batch",
            {"ero_type": 1, "ero_option1": 2.0},
            general={"verbose": 0},
            geometry_time={"time": 1.0, "dt": 20000.0, "nx": [21, 31]},
            thermal_model={"temp_surf": [0.0, 10.0]},
            age_prediction={"no_calc_ages": True},
            plotting={"no_plot_results": True, "no_display_plots": True},
        )
        run_cli(monkeypatch, tmp_path, config, run_drivers=True)
        header, data = TestLogFile._read_log(tmp_path / "csv" / "tc1d_batch_log.csv")
        nx = header.index("Node points")
        temp_surf = header.index("Surface temperature (C)")
        models = {(int(row[nx]), float(row[temp_surf])) for row in data}
        assert models == {(21, 0.0), (21, 10.0), (31, 0.0), (31, 10.0)}


class TestRunModeFlags:
    """Check the run flags set by prep_model() for each run type."""

    @pytest.mark.parametrize("run_type", ["na", "mcmc"])
    def test_inverse_mode_with_stage_ranges_only(self, monkeypatch, tmp_path, run_type):
        """Inverse mode should be set for NA/MCMC runs even when the only
        inverted parameters are ero_type 0 stage ranges."""
        erosion_model = {
            "ero_type": 0,
            "ero_stages": [
                {
                    "type": "constant",
                    "unit": "erosion_rate",
                    "duration_myr": 50.0,
                    "parameter1": [0.1, 1.0],
                }
            ],
        }
        params = run_cli(monkeypatch, tmp_path, cli_config(run_type, erosion_model))

        assert params["run_type"] == run_type
        assert params["inverse_mode"] is True
        assert params["batch_mode"] is True
        assert (tmp_path / "csv").is_dir()


class TestCheckRunType:
    """Check that run types that do not match the parameter values are caught."""

    STAGES_WITH_RANGE = [
        {
            "type": "constant",
            "unit": "erosion_rate",
            "duration_myr": 50.0,
            "parameter1": [0.1, 1.0],
        }
    ]

    @staticmethod
    def _params(run_type, ero_type=1, ero_stages_template=None, **kwargs):
        # Inversions require measured ages
        if run_type in ["na", "mcmc"]:
            kwargs.setdefault("obs_ahe", [5.0])
            kwargs.setdefault("obs_ahe_stdev", [0.5])
        params = init_params(run_type=run_type, ero_type=ero_type, **kwargs)
        params["ero_stages_template"] = ero_stages_template
        return params

    def test_invalid_run_type(self):
        with pytest.raises(ValueError, match="Invalid run type"):
            check_run_type(self._params("inverse"), {"ero_option1": [5.0]})

    def test_forward(self):
        check_run_type(self._params("forward"), {"ero_option1": [5.0]})
        with pytest.raises(ValueError, match="Run type 'forward'.*ero_option1"):
            check_run_type(self._params("forward"), {"ero_option1": [5.0, 10.0]})
        # Parameters are given using their input names (length, not max_depth)
        with pytest.raises(ValueError, match="multiple values were given for: length"):
            check_run_type(self._params("forward"), {"max_depth": [100.0, 125.0]})

    def test_batch(self):
        check_run_type(self._params("batch"), {"ero_option1": [5.0, 10.0, 20.0]})
        with pytest.raises(ValueError, match="Run type 'batch' requires"):
            check_run_type(self._params("batch"), {"ero_option1": [5.0]})

    @pytest.mark.parametrize("run_type", ["na", "mcmc"])
    def test_inversions(self, run_type):
        # Parameter range
        check_run_type(self._params(run_type), {"ero_option1": [5.0, 10.0]})

        # Erosion stage range only (ero_type 0)
        check_run_type(
            self._params(run_type, 0, self.STAGES_WITH_RANGE), {"ero_option1": [0.0]}
        )

        # Nothing to invert
        with pytest.raises(ValueError, match="at least one parameter range"):
            check_run_type(self._params(run_type), {"ero_option1": [5.0]})

        # Range with more than two values
        with pytest.raises(ValueError, match="ero_option1 has 3 values"):
            check_run_type(self._params(run_type), {"ero_option1": [5.0, 10.0, 20.0]})

    @pytest.mark.parametrize("run_type", ["na", "mcmc"])
    @pytest.mark.parametrize(
        "kwargs, message",
        [
            # Measured ages given as parameters or in an age data file
            ({"obs_aft": [5.0], "obs_aft_stdev": [0.5]}, None),
            ({"obs_age_file": SAMPLE_DATA_FILE}, None),
            # No measured ages
            ({}, "requires measured ages"),
            # Ages are not calculated
            (
                {"obs_ahe": [5.0], "obs_ahe_stdev": [0.5], "calc_ages": False},
                "requires thermochronometer ages to be calculated",
            ),
        ],
    )
    def test_inversions_require_measured_ages(self, run_type, kwargs, message):
        params = init_params(run_type=run_type, **kwargs)
        batch_params = {"ero_option1": [5.0, 10.0]}
        if message is None:
            check_run_type(params, batch_params)
        else:
            with pytest.raises(ValueError, match=message):
                check_run_type(params, batch_params)

    def test_parameter_groups_are_batch_parameters(self):
        # Every parameter in BATCH_ONLY_PARAMS and SINGLE_VALUE_PARAMS can be
        # given more than one value in prep_model()
        batch_keys = set(prep_model_batch_keys())
        assert set(BATCH_ONLY_PARAMS) <= batch_keys
        assert set(SINGLE_VALUE_PARAMS) <= batch_keys

    @pytest.mark.parametrize("key", prep_model_batch_keys())
    def test_parameter_ranges(self, key):
        """Batch-only parameters can have more than one value in batch runs, but
        cannot be inverted. All other parameters (except those that must have a
        single value) can also be inverted."""
        if key in SINGLE_VALUE_PARAMS:
            pytest.skip("Parameters with a single value are tested separately")
        batch_params = {key: [1.0, 2.0]}
        check_run_type(self._params("batch"), batch_params)
        name = {"max_depth": "length", "t_total": "time"}.get(key, key)
        for run_type in ["na", "mcmc"]:
            if key in BATCH_ONLY_PARAMS:
                with pytest.raises(
                    ValueError, match=rf"'{run_type}' cannot invert for {name}\."
                ):
                    check_run_type(self._params(run_type), batch_params)
            else:
                check_run_type(self._params(run_type), batch_params)

    @pytest.mark.parametrize("run_type", ["forward", "batch", "na", "mcmc"])
    def test_single_value_params(self, run_type):
        batch_params = {"ero_type": [1, 2], "ero_option1": [1.0, 2.0]}
        with pytest.raises(
            ValueError, match="Only one value can be given for ero_type"
        ):
            check_run_type(self._params(run_type), batch_params)

    @pytest.mark.parametrize(
        "run_type, sections, message",
        [
            ("mcmc", {"geometry_time": {"nx": [21, 31]}}, "cannot invert for nx"),
            ("na", {"age_prediction": {"ap_rad": [40.0, 80.0]}}, "invert for ap_rad"),
            ("batch", {"erosion_model": {"ero_type": [1, 2]}}, "for ero_type"),
        ],
    )
    def test_cli_parameter_ranges(
        self, monkeypatch, tmp_path, run_type, sections, message
    ):
        erosion_model = {"ero_type": 1, "ero_option1": [1.0, 5.0]}
        erosion_model.update(sections.pop("erosion_model", {}))
        config = cli_config(run_type, erosion_model, **sections)
        with pytest.raises(ValueError, match=message):
            run_cli(monkeypatch, tmp_path, config)

    @pytest.mark.parametrize("run_type", ["na", "mcmc"])
    def test_cli_inversion_without_measured_ages(self, monkeypatch, tmp_path, run_type):
        config = cli_config(
            run_type, {"ero_type": 1, "ero_option1": [1.0, 5.0]}, observations={}
        )
        with pytest.raises(ValueError, match="requires measured ages"):
            run_cli(monkeypatch, tmp_path, config)

    @pytest.mark.parametrize("run_type", ["na", "mcmc"])
    def test_cli_inversion_age_file_checked(self, monkeypatch, tmp_path, run_type):
        """Problems with the age data file should be found before the inversion
        starts (the inversion drivers are not run here)."""
        age_file = tmp_path / "ages.csv"
        age_file.write_text(TestAgeDataFile.HEADER)
        config = cli_config(
            run_type,
            {"ero_type": 1, "ero_option1": [1.0, 5.0]},
            observations={"obs_age_file": str(age_file)},
        )
        with pytest.raises(ValueError, match="No measured ages found"):
            run_cli(monkeypatch, tmp_path, config)

    def test_prep_model_function_call(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)

        # Multiple values require run_type="batch"
        params = init_params(run_type="forward", ero_option1=[5.0, 10.0])
        with pytest.raises(ValueError, match="Run type 'forward'"):
            prep_model(params)

        # Inversions are only supported using tc1d-cli
        with pytest.raises(ValueError, match="only supported using tc1d-cli"):
            prep_model(init_params(run_type="na"))


class TestDeprecatedModeFlags:
    """batch_mode and inverse_mode are ignored, but accepted in YAML input files
    for backwards compatibility."""

    RANGES = {"ero_type": 1, "ero_option1": [5.0, 20.0]}

    @pytest.mark.parametrize(
        "run_type, general",
        [
            ("mcmc", {"batch_mode": False, "inverse_mode": True}),
            ("na", {"batch_mode": False, "inverse_mode": True}),
            ("batch", {"batch_mode": True, "inverse_mode": False}),
            ("batch", {"batch_mode": False, "inverse_mode": False}),
        ],
    )
    def test_matching_values_are_accepted_silently(
        self, monkeypatch, tmp_path, capsys, run_type, general
    ):
        params = run_cli(
            monkeypatch, tmp_path, cli_config(run_type, self.RANGES, general)
        )
        assert params["run_type"] == run_type
        assert params["inverse_mode"] is (run_type in ["na", "mcmc"])
        assert "will be ignored" not in capsys.readouterr().err

    @pytest.mark.parametrize(
        "run_type, general, flag",
        [
            ("mcmc", {"inverse_mode": False}, "inverse_mode=False"),
            ("batch", {"inverse_mode": True}, "inverse_mode=True"),
            ("mcmc", {"batch_mode": True}, "batch_mode=True"),
        ],
    )
    def test_mismatched_values_are_ignored_with_warning(
        self, monkeypatch, tmp_path, capsys, run_type, general, flag
    ):
        params = run_cli(
            monkeypatch, tmp_path, cli_config(run_type, self.RANGES, general)
        )
        assert params["run_type"] == run_type
        assert params["inverse_mode"] is (run_type in ["na", "mcmc"])
        err = capsys.readouterr().err
        assert flag in err and "will be ignored" in err

    @pytest.mark.parametrize("option", ["--inverse-mode", "--batch-mode"])
    def test_cli_options_removed(self, monkeypatch, capsys, option):
        monkeypatch.setattr("sys.argv", ["tc1d-cli", "--run-type", "mcmc", option])
        with pytest.raises(SystemExit) as exit_info:
            tc1d_cli.main()
        assert exit_info.value.code == 2
        assert f"unrecognized arguments: {option}" in capsys.readouterr().err


class TestSetRunFlags:
    @pytest.mark.parametrize(
        "run_type, batch_mode, inverse_mode",
        [
            ("forward", False, False),
            ("batch", True, False),
            ("na", True, True),
            ("mcmc", True, True),
            ("MCMC", True, True),
        ],
    )
    def test_flags_from_run_type(self, run_type, batch_mode, inverse_mode):
        params = init_params(run_type=run_type)
        set_run_flags(params)
        assert params["batch_mode"] is batch_mode
        assert params["inverse_mode"] is inverse_mode

    def test_forward_run_from_cli(self, monkeypatch, tmp_path):
        params = run_cli(
            monkeypatch,
            tmp_path,
            cli_config("forward", {"ero_type": 1, "ero_option1": 5.0}),
        )
        assert params["run_type"] == "forward"
        assert params["batch_mode"] is False
        assert params["inverse_mode"] is False


class TestTimeSteps:
    def test_calculate_num_steps(self):
        dt = yr2sec(5000.0)
        assert calculate_num_steps(myr2sec(10.0), dt) == 2000
        # Floating-point error should not change the number of steps
        assert calculate_num_steps(myr2sec(10.0) * (1.0 + 1.0e-12), dt) == 2000
        assert calculate_num_steps(myr2sec(10.0) * (1.0 - 1.0e-12), dt) == 2000
        # Partial time steps are rounded up
        assert calculate_num_steps(myr2sec(10.0), yr2sec(7000.0)) == 1429

    @staticmethod
    def _run_forward(monkeypatch, tmp_path, **kwargs):
        """Runs a short forward model and returns its tTdp history."""
        run_forward(monkeypatch, tmp_path, write_ttdp_history=True, **kwargs)
        # With past ages, the history for 0 Ma has the surface age in its filename
        history_file = sorted((tmp_path / "csv").glob("time_temp_depth_pressure*.csv"))
        return np.loadtxt(history_file[0], delimiter=",", skiprows=1)

    def test_time_step_not_dividing_model_time(self, monkeypatch, tmp_path):
        # 1 Myr is not a whole number of 7000 year time steps
        with pytest.warns(UserWarning, match="Time step adjusted"):
            history = self._run_forward(monkeypatch, tmp_path, dt=7000.0)

        # Youngest point (first row) is at the surface at 0 Ma
        assert history[0, 0] == pytest.approx(0.0)
        assert history[0, 2] == pytest.approx(0.0, abs=1.0)

    def test_past_age_increment_not_dividing_time_steps(self, monkeypatch, tmp_path):
        # With past ages every 0.35 Myr in a 1 Myr model, the surface times are 0,
        # 0.35, and 0.7 Ma. The 0.35 Ma particle reaches the surface after 0.65 Myr,
        # which is not a whole number of 4000 year time steps (162.5).
        self._run_forward(monkeypatch, tmp_path, dt=4000.0, past_age_increment=0.35)
        history = np.loadtxt(
            tmp_path / "csv" / "time_temp_depth_pressure_hist_0.35Ma.csv",
            delimiter=",",
            skiprows=1,
        )
        # The history is rounded up to whole time steps (163 steps), and starts
        # at the start of the model and ends at the surface
        assert history[0, 2] == pytest.approx(0.0, abs=1.0)
        assert history[-1, 0] == pytest.approx(163 * 0.004)


class TestThermalHistories:
    def test_get_history_indices(self):
        # Youngest point first, every write_increment-th point, oldest included
        assert get_history_indices(11, 2) == [10, 8, 6, 4, 2, 0]
        assert get_history_indices(10, 2) == [9, 7, 5, 3, 1, 0]
        assert get_history_indices(500, 50)[0] == 499
        assert get_history_indices(500, 50)[-1] == 0
        assert get_history_indices(1, 2) == [0]

    def test_history_covers_full_model_time(self, monkeypatch, tmp_path):
        # 1 Myr with 200 time steps and 2 km of erosion
        history = TestTimeSteps._run_forward(monkeypatch, tmp_path, dt=5000.0)

        # Youngest point (first row) is at the surface at 0 Ma
        assert history[0, 0] == pytest.approx(0.0)
        assert history[0, 2] == pytest.approx(0.0, abs=1.0)

        # Oldest point (last row) is the initial state at the start of the model
        assert history[-1, 0] == pytest.approx(1.0)
        assert history[-1, 2] == pytest.approx(2000.0, rel=1.0e-6)


class TestParticleTempAndPressure:
    @staticmethod
    def _interp(slope):
        return lambda depth: slope * depth

    def test_surface_temperature(self):
        # Particles at the surface have the surface temperature and zero pressure
        temp, pressure = get_particle_temp_and_pressure(
            0.0, 35.0e3, False, 10.0, self._interp(0.02), self._interp(3.0e4)
        )
        assert temp == 10.0
        assert pressure == 0.0

    def test_temperature_at_depth(self):
        temp, pressure = get_particle_temp_and_pressure(
            5.0e3, 35.0e3, False, 10.0, self._interp(0.02), self._interp(3.0e4)
        )
        assert temp == pytest.approx(100.0)
        assert pressure == pytest.approx(1.5e8)

    def test_fixed_moho(self):
        # Particles below a fixed Moho have the Moho temperature and pressure
        temp, pressure = get_particle_temp_and_pressure(
            40.0e3, 35.0e3, True, 10.0, self._interp(0.02), self._interp(3.0e4)
        )
        assert temp == pytest.approx(700.0)
        assert pressure == pytest.approx(1.05e9)


class TestPastAges:
    def test_past_sample_reaches_surface_at_surface_time(self, monkeypatch, tmp_path):
        # 1 Myr model with 2 km of erosion and a past surface time of 0.5 Ma
        TestTimeSteps._run_forward(
            monkeypatch, tmp_path, dt=5000.0, past_age_increment=0.5
        )
        history = np.loadtxt(
            tmp_path / "csv" / "time_temp_depth_pressure_hist_0.5Ma.csv",
            delimiter=",",
            skiprows=1,
        )

        # Youngest point (first row) is at the surface at the surface time
        # (times in the history are relative to the surface time)
        assert history[0, 0] == pytest.approx(0.0)
        assert history[0, 2] == pytest.approx(0.0, abs=1.0)

        # Oldest point is at the start of the model, 0.5 Myr before the
        # surface time, at the depth eroded in that time (1 km)
        assert history[-1, 0] == pytest.approx(0.5)
        assert history[-1, 2] == pytest.approx(1000.0, rel=1.0e-6)

    def test_measured_ages_use_present_day_history(self, monkeypatch, tmp_path):
        """Measured ages without depositional ages should be compared to the
        present-day sample, also when past ages are calculated."""
        monkeypatch.chdir(tmp_path)
        obs_age_file = Path(__file__).parent.parent / "data" / "sample_data.csv"

        def misfit(**kwargs):
            params = init_params(
                time=2.0,
                dt=5000.0,
                nx=21,
                ero_type=1,
                ero_option1=4.0,
                obs_age_file=str(obs_age_file),
                plot_results=False,
                verbose=0,
                **kwargs,
            )
            return run_model(params)

        assert misfit(past_age_increment=0.5) == pytest.approx(misfit())


class TestCrustalUplift:
    """The Moho should move with the crust in crustal uplift models, unless
    the Moho is fixed."""

    @staticmethod
    def _final_moho_depth(monkeypatch, tmp_path, capsys, **kwargs):
        run_forward(
            monkeypatch,
            tmp_path,
            dt=5000.0,
            init_moho_depth=50.0,
            calc_ages=False,
            echo_info=False,
            verbose=1,
            **kwargs,
        )
        for line in capsys.readouterr().out.splitlines():
            if line.startswith("- Final Moho depth:"):
                return float(line.split()[-2])
        raise AssertionError("Final Moho depth not found in model output")

    @pytest.mark.parametrize("nx", [51, 201])
    @pytest.mark.parametrize("mantle_velocity", [0.0, 0.5])
    def test_moho_moves_with_crust(
        self, monkeypatch, tmp_path, capsys, nx, mantle_velocity
    ):
        moho_depth = self._final_moho_depth(
            monkeypatch,
            tmp_path,
            capsys,
            nx=nx,
            crustal_uplift=True,
            mantle_velocity=mantle_velocity,
        )
        # 2 km of erosion moves the Moho from 50 to 48 km
        assert moho_depth == pytest.approx(48.0)

    def test_fixed_moho(self, monkeypatch, tmp_path, capsys):
        moho_depth = self._final_moho_depth(
            monkeypatch, tmp_path, capsys, nx=51, crustal_uplift=True, fixed_moho=True
        )
        assert moho_depth == pytest.approx(50.0)


class TestPastAgeSurfaceTimes:
    @staticmethod
    def _surface_times(monkeypatch, tmp_path, time, past_age_increment):
        """Returns the surface times (Ma) written to past_ages.csv."""
        run_forward(
            monkeypatch,
            tmp_path,
            time=time,
            dt=5000.0,
            past_age_increment=past_age_increment,
            write_past_ages=True,
        )
        past_ages = np.loadtxt(
            tmp_path / "csv" / "past_ages.csv", delimiter=",", skiprows=1
        )
        return np.atleast_2d(past_ages)[:, 0]

    @pytest.mark.parametrize(
        "time, increment, expected",
        [
            (1.0, 0.2, [0.8, 0.6, 0.4, 0.2, 0.0]),
            # Increments that do not divide the model duration
            (1.0, 0.3, [0.9, 0.6, 0.3, 0.0]),
            (1.0, 0.4, [0.8, 0.4, 0.0]),
            # Floating-point division of 0.3 / 0.1 gives 2.9999999999999996
            (0.3, 0.1, [0.2, 0.1, 0.0]),
        ],
    )
    def test_surface_times(self, monkeypatch, tmp_path, time, increment, expected):
        surface_times = self._surface_times(monkeypatch, tmp_path, time, increment)
        assert surface_times == pytest.approx(expected)

    def test_header(self, monkeypatch, tmp_path):
        self._surface_times(monkeypatch, tmp_path, 1.0, 0.5)
        header = (tmp_path / "csv" / "past_ages.csv").read_text().splitlines()[0]
        assert header.startswith("Time (Ma),Predicted Apatite (U-Th)/He age (Ma)")

    def test_increment_longer_than_model(self, monkeypatch, tmp_path):
        with pytest.warns(UserWarning, match="Only present-day ages"):
            surface_times = self._surface_times(monkeypatch, tmp_path, 1.0, 1.5)
        assert surface_times == pytest.approx([0.0])


class TestCrashFixes:
    """Input combinations that previously crashed."""

    def test_ero_type2_integer_time(self, monkeypatch, tmp_path):
        run_forward(
            monkeypatch,
            tmp_path,
            time=1,
            ero_type=2,
            ero_option1=1.0,
            ero_option2=0.5,
            ero_option3=1.0,
        )

    def test_single_value_lists(self, monkeypatch, tmp_path):
        params = run_forward(monkeypatch, tmp_path, ero_option1=[2.0], log_output=True)
        # The parameters passed to prep_model() are not changed
        assert params["ero_option1"] == [2.0]
        header, data = TestLogFile._read_log(tmp_path / "csv" / "tc1d_run_log.csv")
        assert float(dict(zip(header, data[0]))["Total exhumation (km)"]) == 2.0

    def test_tuples_for_batch_runs(self, monkeypatch, tmp_path):
        run_forward(monkeypatch, tmp_path, run_type="batch", ero_option1=(1.0, 2.0))
        log = (tmp_path / "csv" / "tc1d_batch_log.csv").read_text().splitlines()
        assert len(log) == 3  # header and two models

    @pytest.mark.parametrize("run_type", ["forward", "batch"])
    def test_log_output_without_ages(self, monkeypatch, tmp_path, run_type):
        ero_option2 = [0.0, 1.0] if run_type == "batch" else 0.0
        run_forward(
            monkeypatch,
            tmp_path,
            run_type=run_type,
            ero_option2=ero_option2,
            calc_ages=False,
            log_output=True,
        )
        log_file = "tc1d_batch_log.csv" if run_type == "batch" else "tc1d_run_log.csv"
        log = (tmp_path / "csv" / log_file).read_text().splitlines()
        # Header plus one row per model, with -9999.0 for the age values
        assert len(log) == (3 if run_type == "batch" else 2)
        assert "-9999.0000" in log[1]

    @pytest.mark.parametrize("depo_age", [1.0, 2.0])
    def test_depositional_age_not_younger_than_model(
        self, monkeypatch, tmp_path, depo_age
    ):
        # Depositional ages equal to or older than the model start (1 Ma)
        age_file = tmp_path / "ages.csv"
        age_file.write_text(
            "Age type, Age (Ma), Standard deviation (Ma), eU concentration (ppm), "
            "Grain radius (um), Sample ID, Depositional age (Ma)\n"
            f"AHe, 9.0, 0.5, 40.0, 60.0, S1, {depo_age}\n"
        )
        with pytest.raises(
            ValueError, match="must be younger than the model starting time"
        ):
            run_forward(monkeypatch, tmp_path, obs_age_file=str(age_file))

    def test_age_file_with_blank_lines(self, monkeypatch, tmp_path):
        # Blank lines between samples and at the end of the file
        age_file = tmp_path / "ages.csv"
        age_file.write_text(
            "Age type, Age (Ma), Standard deviation (Ma), eU concentration (ppm), "
            "Grain radius (um), Sample ID, Depositional age (Ma)\n"
            "AHe, 9.0, 0.5, 40.0, 60.0, S1,\n"
            "\n"
            "ZHe, 28.0, 1.5, 900.0, 60.0, S1,\n"
            "\n"
            "   \n"
        )
        run_forward(
            monkeypatch, tmp_path, obs_age_file=str(age_file), write_age_output=True
        )
        summary = (tmp_path / "csv" / "age_summary.csv").read_text().splitlines()
        assert len(summary) == 3  # header and the two samples

    @pytest.mark.parametrize(
        "error", [ValueError, UnstableSolutionError, tcages.TcagesError]
    )
    def test_na_continues_after_failed_model(self, monkeypatch, tmp_path, error):
        """Models that fail during an NA inversion should be rejected, not stop
        the inversion. The search and appraisal are replaced by simple stand-ins
        so that only the objective function is tested."""
        import matplotlib
        import tc1d.tc1d as tc1d_module

        matplotlib.use("Agg")

        # Forward model stand-in: fails for ero_option1 > 5, otherwise returns
        # ero_option1 as the misfit
        def fake_run_model(params):
            if params["ero_option1"] > 5.0:
                raise error("test model failure")
            return params["ero_option1"]

        class FakeSearcher:
            def __init__(self, objective, ns, nr, ni, n, bounds):
                self.objective = objective
                self.ni = ni
                self.bounds = bounds

            def run(self):
                self.samples = np.array(
                    [[2.0, 1.0], [8.0, 2.0], [4.0, 3.0], [9.0, 1.5], [3.0, 2.5]]
                )
                self.objectives = np.array([self.objective(x) for x in self.samples])

        class FakeAppraiser:
            def __init__(self, initial_ensemble, log_ppd, bounds, **kwargs):
                self.samples = initial_ensemble
                self.mean = initial_ensemble.mean(axis=0)
                self.sample_mean_error = np.zeros(2)
                self.covariance = np.cov(initial_ensemble.T)
                self.sample_covariance_error = np.zeros((2, 2))

            def run(self):
                pass

        monkeypatch.setattr(tc1d_module, "run_model", fake_run_model)
        monkeypatch.setattr(tc1d_module, "NASearcher", FakeSearcher)
        monkeypatch.setattr(tc1d_module, "NAAppraiser", FakeAppraiser)

        config = cli_config(
            "na",
            {"ero_type": 1, "ero_option1": [1.0, 10.0], "ero_option2": [0.0, 5.0]},
            general={"verbose": 0},
            plotting={"no_display_plots": True},
        )
        run_cli(monkeypatch, tmp_path, config, run_drivers=True)

        # Failed models (ero_option1 = 8 and 9) get a large misfit
        results = np.loadtxt(
            tmp_path / "csv" / "na_searcher_results.csv", delimiter=",", skiprows=1
        )
        np.testing.assert_allclose(results[:, -1], [2.0, 1.0e10, 4.0, 1.0e10, 3.0])


class TestMisfit:
    def test_misfit_type2(self):
        # Sum of squared normalized residuals divided by (N - num_params - 1)
        measured = np.array([10.0, 12.0, 14.0])
        predicted = np.array([11.0, 12.0, 12.0])
        stdev = np.array([1.0, 1.0, 1.0])
        assert calculate_misfit(predicted, measured, stdev, 2, 1) == pytest.approx(5.0)

    @pytest.mark.parametrize("n_ages, num_params", [(1, 0), (2, 1), (2, 2)])
    def test_misfit_type2_too_few_ages(self, n_ages, num_params):
        ages = np.linspace(10.0, 20.0, n_ages)
        with pytest.raises(ValueError, match="Misfit type 2 requires more"):
            calculate_misfit(ages + 1.0, ages, ages / 10.0, 2, num_params)


class TestLogFile:
    """Every row in the log file should have one value per header column."""

    OBS_AGE_FILE = str(Path(__file__).parent.parent / "data" / "sample_data.csv")

    @staticmethod
    def _read_log(log_file):
        import csv

        with log_file.open() as f:
            rows = list(csv.reader(f))
        header, data = rows[0], rows[1:]
        assert len(data) > 0
        for row in data:
            assert len(row) == len(header)
        return header, data

    def test_forward_log(self, monkeypatch, tmp_path):
        run_forward(
            monkeypatch,
            tmp_path,
            temp_surf=5.0,
            log_output=True,
            model_id="RUN1",
        )
        header, data = self._read_log(tmp_path / "csv" / "tc1d_run_log.csv")
        values = dict(zip(header, data[0]))
        assert values["Model ID"] == "RUN1"
        assert values["Node points"] == "21"
        assert float(values["Surface temperature (C)"]) == 5.0
        assert float(values["Total exhumation (km)"]) == pytest.approx(2.0)

    def test_batch_log_with_failed_model(self, monkeypatch, tmp_path):
        # The explicit solution (type 1) is unstable for these grid and time steps,
        # but the batch run should continue and log both models
        run_forward(
            monkeypatch,
            tmp_path,
            run_type="batch",
            nx=101,
            dt=50000.0,
            solution_type=[1, 2],
        )
        _, data = self._read_log(tmp_path / "csv" / "tc1d_batch_log.csv")
        assert [row[0] for row in data] == ["M0001", "M0002"]

    def test_batch_continues_after_failed_age_calculation(
        self, monkeypatch, tmp_path, capsys
    ):
        """A failed age calculation (tcages.TcagesError) should make only that
        model fail in a batch run."""
        import tc1d.tc1d as tc1d_module

        he_ages = tc1d_module.he_ages
        calls = []

        # Age calculation stand-in: fails for the first model only
        def failing_he_ages(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise tcages.TcagesError("test age calculation failure")
            return he_ages(*args, **kwargs)

        monkeypatch.setattr(tc1d_module, "he_ages", failing_he_ages)
        run_forward(
            monkeypatch, tmp_path, run_type="batch", ero_option1=[1.0, 2.0], verbose=1
        )
        output = capsys.readouterr().out
        assert "Model 1/2 (ero_option1=1.0): FAILED (test age calculation" in output
        assert "1 succeeded,    1 failed" in output
        header, data = self._read_log(tmp_path / "csv" / "tc1d_batch_log.csv")
        assert [row[0] for row in data] == ["M0001", "M0002"]
        # Output values are only written for the model that succeeded
        final_moho = header.index("Final Moho depth (km)")
        assert data[0][final_moho] == ""
        assert float(data[1][final_moho]) > 0.0

    @pytest.mark.parametrize("run_type", ["na", "mcmc"])
    def test_inversion_log(self, monkeypatch, tmp_path, run_type):
        import matplotlib

        matplotlib.use("Agg")
        config = cli_config(
            run_type,
            {
                "ero_type": 2,
                "ero_option1": [0.5, 2.0],
                "ero_option2": 0.5,
                "ero_option3": [0.5, 2.0],
            },
            general={"verbose": 0},
            geometry_time={"time": 1.0, "dt": 20000.0, "nx": 21},
            observations={"obs_age_file": self.OBS_AGE_FILE},
            plotting={"no_plot_results": True, "no_display_plots": True},
            inversion={
                "neighbourhood_algorithm": {
                    "na_ns": 2,
                    "na_nr": 1,
                    "na_ni": 2,
                    "na_n": 1,
                    "na_n_resample": 4,
                    "na_n_walkers": 1,
                },
                "mcmc": {
                    "mcmc_nwalkers": 4,
                    "mcmc_nsteps": 1,
                    "mcmc_discard": 0,
                    "mcmc_thin": 1,
                },
            },
        )
        run_cli(monkeypatch, tmp_path, config, run_drivers=True)

        _, data = self._read_log(tmp_path / "csv" / "tc1d_batch_log.csv")
        # Models run during inversions are not given model IDs
        assert set(row[0] for row in data) == {""}

    def test_no_misfit_without_measured_ages(self, monkeypatch, tmp_path):
        """The placeholder misfit in the log file (-9999.0) should not be returned
        as the misfit when there are no measured ages."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "csv").mkdir()
        params = init_params(
            time=1.0,
            dt=20000.0,
            nx=21,
            ero_type=1,
            ero_option1=2.0,
            plot_results=False,
            verbose=0,
            log_output=True,
        )
        assert run_model(params) is None
        header, data = self._read_log(tmp_path / "csv" / params["log_file"])
        assert float(dict(zip(header, data[0]))["Misfit"]) == -9999.0

    @pytest.mark.parametrize("age_types", [["AHe", "ZHe"], ["ZHe"]])
    def test_measured_ages_in_log(self, monkeypatch, tmp_path, age_types):
        """Measured ages from an age data file are written to the matching log
        columns, including when there are no AHe ages."""
        ages = {
            "AHe": "AHe, 9.0, 0.5, 40.0, 60.0, S1,\n",
            "ZHe": "ZHe, 28.0, 1.5, 900.0, 60.0, S1,\n",
        }
        age_file = tmp_path / "ages.csv"
        age_file.write_text(
            "Age type, Age (Ma), Standard deviation (Ma), eU concentration (ppm), "
            "Grain radius (um), Sample ID, Depositional age (Ma)\n"
            + "".join(ages[age_type] for age_type in age_types)
        )
        run_forward(monkeypatch, tmp_path, obs_age_file=str(age_file), log_output=True)
        header, data = self._read_log(tmp_path / "csv" / "tc1d_run_log.csv")
        values = dict(zip(header, data[0]))
        if "AHe" in age_types:
            assert float(values["Measured apatite (U-Th)/He age (Ma)"]) == 9.0
        else:
            assert float(values["Measured apatite (U-Th)/He age (Ma)"]) == -9999.0
        assert float(values["Measured zircon (U-Th)/He age (Ma)"]) == 28.0
        assert float(values["Measured zircon (U-Th)/He standard deviation (Ma)"]) == 1.5


class TestCliWarning:
    @pytest.mark.parametrize(
        "details, expected",
        [
            (None, "tc1d-cli: warning: Something to note.\n"),
            (
                ["  - detail 1", "  - detail 2"],
                "tc1d-cli: warning: Something to note.\n  - detail 1\n  - detail 2\n",
            ),
        ],
    )
    def test_cli_warning(self, capsys, details, expected):
        if details is None:
            _cli_warning("Something to note.")
        else:
            _cli_warning("Something to note.", details)
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == expected


class TestScreenOutput:
    def test_no_pass_number_for_single_pass(self, monkeypatch, tmp_path, capsys):
        # The pass number is only shown when the model uses more than one pass
        run_forward(monkeypatch, tmp_path, verbose=1, echo_info=False)
        output = capsys.readouterr().out
        assert "--- Calculating transient thermal model ---" in output
        assert "(Pass" not in output

    def test_erosion_model_label(self, monkeypatch, tmp_path, capsys):
        stages = [
            {
                "type": "constant",
                "unit": "erosion_rate",
                "duration_myr": 1.0,
                "parameter1": 1.0,
            }
        ]
        run_forward(monkeypatch, tmp_path, ero_type=0, ero_stages=stages, verbose=1)
        output = capsys.readouterr().out
        assert "- Erosion model: Multi-stage erosion from YAML" in output

    @pytest.mark.parametrize("echo_inputs, verbose", [(True, 1), (True, 0), (False, 1)])
    def test_echo_inputs(self, monkeypatch, tmp_path, capsys, echo_inputs, verbose):
        run_forward(
            monkeypatch,
            tmp_path,
            echo_inputs=echo_inputs,
            verbose=verbose,
            temp_surf=5.0,
        )
        output = capsys.readouterr().out
        if echo_inputs and verbose >= 1:
            assert "--- Model input values ---" in output
            assert "- temp_surf: 5.0" in output
            assert "- t_total: 1.0" in output
            assert "- batch_mode:" not in output
        else:
            assert "--- Model input values ---" not in output


class TestMadTraxAft:
    """AFT ages and track lengths from MadTrax."""

    @staticmethod
    def _aft_results(madtrax_aft):
        # Linear cooling from 200 to 10 °C over 50 Myr
        return linear_cooling_ages(
            200.0,
            50.0,
            501,
            8000.0,
            madtrax_aft=madtrax_aft,
            ketch_aft=not madtrax_aft,
        )

    def test_madtrax_aft_age_in_ma(self):
        madtrax = self._aft_results(madtrax_aft=True)
        ketcham = self._aft_results(madtrax_aft=False)
        # Age should be in Ma and comparable to the Ketcham age
        assert 0.0 < madtrax["aft_age"] < 50.0
        assert madtrax["aft_age"] == pytest.approx(ketcham["aft_age"], rel=0.2)
        assert 60.0 < madtrax["aft_temp"] < 150.0
        assert 0.0 < madtrax["aft_mean_ftl"] < 17.0


class TestAftTrackLengths:
    """AFT track-length distributions from the Ketcham and MadTrax models."""

    @pytest.mark.parametrize("madtrax_aft", [True, False])
    def test_track_length_distribution(self, madtrax_aft):
        results = TestMadTraxAft._aft_results(madtrax_aft)
        mean_ftl = results["aft_mean_ftl"]
        length = results["aft_ftl_dist"][:, 0]
        prob = results["aft_ftl_dist"][:, 1]
        if madtrax_aft:
            # 1-µm bins from 0-1 µm to 16-17 µm
            assert len(length) == 17
            assert length[0] == 0.5
            assert length[-1] == 16.5
        # Probability densities should integrate to one, and the mean length
        # should match the mean length from the age model
        bin_width = length[1] - length[0]
        assert prob.sum() * bin_width == pytest.approx(1.0, abs=1e-3)
        assert (length * prob).sum() * bin_width == pytest.approx(mean_ftl, abs=0.05)

    @pytest.mark.parametrize(
        "madtrax_aft, write_ft_lengths", [(True, True), (False, False)]
    )
    def test_track_length_plot(
        self, monkeypatch, tmp_path, madtrax_aft, write_ft_lengths
    ):
        # The plot should not depend on writing the track lengths to file
        run_forward(
            monkeypatch,
            tmp_path,
            time=10.0,
            ero_option1=5.0,
            madtrax_aft=madtrax_aft,
            write_ft_lengths=write_ft_lengths,
            plot_results=True,
            plot_ft_length_dist=True,
            save_plots=True,
            display_plots=False,
        )
        assert (tmp_path / "png" / "apatite_ft_length_dist.png").exists()
        ftl_files = [f.name for f in tmp_path.rglob("ft_length*.csv")]
        if write_ft_lengths:
            assert ftl_files == ["ft_length.csv"]
        else:
            assert ftl_files == []

    def test_track_length_files_for_past_ages(self, monkeypatch, tmp_path):
        run_forward(
            monkeypatch,
            tmp_path,
            time=10.0,
            ero_option1=5.0,
            past_age_increment=5.0,
            write_ft_lengths=True,
        )
        files = sorted(f.name for f in tmp_path.rglob("ft_length*.csv"))
        assert files == ["ft_length_0.0Ma.csv", "ft_length_5.0Ma.csv"]


class TestAftModelSelection:
    """Only one AFT model is used at a time."""

    @pytest.mark.parametrize(
        "madtrax_aft, ketch_aft, calc_ages, expected_ketch_aft",
        [
            # MadTrax replaces Ketcham
            (True, True, True, False),
            (True, False, True, False),
            # Ketcham by default
            (False, True, True, True),
            # No AFT model is needed if ages are not calculated
            (False, False, False, False),
        ],
    )
    def test_set_aft_model(self, madtrax_aft, ketch_aft, calc_ages, expected_ketch_aft):
        params = {
            "madtrax_aft": madtrax_aft,
            "ketch_aft": ketch_aft,
            "calc_ages": calc_ages,
        }
        set_aft_model(params)
        assert params["madtrax_aft"] is madtrax_aft
        assert params["ketch_aft"] is expected_ketch_aft

    def test_no_aft_model_selected(self):
        params = {"madtrax_aft": False, "ketch_aft": False, "calc_ages": True}
        with pytest.raises(ValueError, match="No AFT age model selected"):
            set_aft_model(params)

    @staticmethod
    def _aft_output(monkeypatch, tmp_path, capsys, **kwargs):
        run_forward(monkeypatch, tmp_path, time=10.0, ero_option1=5.0, **kwargs)
        output = capsys.readouterr().out
        return [line for line in output.splitlines() if "AFT age" in line]

    def test_single_aft_age_printed(self, monkeypatch, tmp_path, capsys):
        ketcham = self._aft_output(monkeypatch, tmp_path, capsys)
        madtrax = self._aft_output(monkeypatch, tmp_path, capsys, madtrax_aft=True)
        assert len(ketcham) == 1
        assert ketcham[0].endswith("(Ketcham)")
        assert len(madtrax) == 1
        assert madtrax[0].endswith("(MadTrax)")
        # The printed age should be the MadTrax age, not the Ketcham age
        assert madtrax[0].split("(")[0] != ketcham[0].split("(")[0]

    @pytest.mark.parametrize(
        "age_prediction, ketch_aft, madtrax_aft",
        [
            ({}, True, False),
            ({"ketch_aft": True, "madtrax_aft": True}, False, True),
        ],
    )
    def test_cli_yaml_options(
        self, monkeypatch, tmp_path, age_prediction, ketch_aft, madtrax_aft
    ):
        config = cli_config(
            "forward",
            {"ero_type": 1, "ero_option1": 1.0},
            age_prediction=age_prediction,
        )
        params = run_cli(monkeypatch, tmp_path, config)
        assert params["ketch_aft"] is ketch_aft
        assert params["madtrax_aft"] is madtrax_aft

    def test_cli_no_aft_model(self, monkeypatch, tmp_path):
        config = cli_config(
            "forward",
            {"ero_type": 1, "ero_option1": 1.0},
            age_prediction={"ketch_aft": False},
        )
        with pytest.raises(ValueError, match="No AFT age model selected"):
            run_cli(monkeypatch, tmp_path, config)


class TestMadTraxPadTime:
    """Time padding is included in MadTrax AFT and ZFT ages."""

    @staticmethod
    def _ages(temp_start, pad_time):
        # Linear cooling from temp_start to 10 °C over 20 Myr
        results = linear_cooling_ages(
            temp_start,
            20.0,
            201,
            5000.0,
            madtrax_aft=True,
            ketch_aft=False,
            pad_time=pad_time,
        )
        # MadTrax AFT and ZFT ages
        return results["aft_age"], results["zft_age"]

    def test_padding_makes_unreset_ages_older(self):
        # Neither age is reset when cooling from 40 °C, so the padding time
        # should be added to both ages
        aft_age, zft_age = self._ages(temp_start=40.0, pad_time=0.0)
        aft_age_pad, zft_age_pad = self._ages(temp_start=40.0, pad_time=50.0)
        assert aft_age_pad > aft_age + 40.0
        assert zft_age_pad > zft_age + 40.0

    def test_padding_does_not_change_reset_ages(self):
        # Both ages are reset when cooling from 400 °C. MadTrax uses at least
        # 100 time steps, so the ages differ slightly as the padding makes the
        # time steps longer.
        aft_age, zft_age = self._ages(temp_start=400.0, pad_time=0.0)
        aft_age_pad, zft_age_pad = self._ages(temp_start=400.0, pad_time=50.0)
        assert aft_age_pad == pytest.approx(aft_age, abs=0.5)
        assert zft_age_pad == pytest.approx(zft_age, abs=0.5)


class TestTimePadding:
    """Time padding of thermal histories."""

    @pytest.mark.parametrize(
        "pad_time, expected",
        [
            (0.0, []),
            (3.0, [11.0, 12.0, 13.0]),
            # The last point is at pad_time, also when it is not a whole number
            (0.5, [10.5]),
            (2.5, [11.0, 12.0, 12.5]),
            (2.95, [11.0, 12.0, 12.95]),
            # Increments within 1 kyr of pad_time are skipped
            (3.0005, [11.0, 12.0, 13.0005]),
        ],
    )
    def test_pad_times(self, pad_time, expected):
        time_ma = np.array([10.0, 5.0, 0.0])
        pad_times = get_pad_times({"pad_time": pad_time}, time_ma)
        assert len(pad_times) == len(expected)
        assert np.allclose(pad_times, expected)

    @pytest.mark.parametrize("pad_time", [0.5, 2.5])
    def test_padding_added_to_unreset_ages(self, pad_time):
        """Ages that are not reset (cooling from 40 °C) should be older by the
        padding time, also when it is not a whole number of Myr."""
        unpadded = linear_cooling_ages(40.0, 20.0, 201, 5000.0)
        padded = linear_cooling_ages(40.0, 20.0, 201, 5000.0, pad_time=pad_time)
        for age in ["corr_zhe_age", "zft_age"]:
            assert padded[age] - unpadded[age] == pytest.approx(pad_time, abs=0.05)

    def test_tt_path_with_padding(self):
        params = init_params(pad_time=2.0)
        time_ma = np.linspace(4.0, 0.0, 5)
        temp_history = np.array([100.0, 80.0, 60.0, 40.0, 20.0])
        time_path, temp_path = get_tt_path(params, time_ma, temp_history)
        # Youngest point first, then the oldest point in the history and the
        # padding points at the temperature of the oldest point
        assert time_path[0] == 0.0
        assert temp_path[0] == 20.0
        assert np.allclose(time_path[-3:], [4.0, 5.0, 6.0])
        assert np.allclose(temp_path[-3:], [100.0, 100.0, 100.0])

    def test_ttdp_history_with_padding(self, tmp_path):
        params = init_params(pad_time=2.0)
        time_history = np.array([0.0, myr2sec(1.0), myr2sec(2.0)])
        temp_history = np.array([100.0, 60.0, 20.0])
        depth_history = np.array([3000.0, 2000.0, 1000.0])
        pressure_history = np.array([80.0e6, 50.0e6, 30.0e6])
        ttdp_file = tmp_path / "ttdp.csv"
        save_ttdp_history(
            params,
            ttdp_file,
            time_history,
            temp_history,
            depth_history,
            pressure_history,
        )
        ttdp = np.genfromtxt(ttdp_file, delimiter=",", skip_header=1)
        # Youngest point first, then the oldest point in the history and the
        # padding points with the values of the oldest point
        assert np.allclose(ttdp[0], [0.0, 20.0, 1000.0, 30.0])
        assert np.allclose(ttdp[-3:, 0], [2.0, 3.0, 4.0])
        for row in ttdp[-3:]:
            assert np.allclose(row[1:], [100.0, 3000.0, 80.0])


class TestInverseOutput:
    """Output files for individual models are not written for inversions."""

    OUTPUT = {
        "write_tt_history": True,
        "write_ttdp_history": True,
        "write_ft_lengths": True,
        "write_temps": True,
        "write_past_ages": True,
        "write_age_output": True,
    }

    def test_disable_output_for_inversions(self):
        params = {"inverse_mode": True, **self.OUTPUT, "write_temps": False}
        disabled = disable_output_for_inversions(params)
        assert "write_temps" not in disabled
        assert len(disabled) == len(self.OUTPUT) - 1
        for key in self.OUTPUT:
            assert params[key] is False

    def test_output_kept_for_other_runs(self):
        params = {"inverse_mode": False, **self.OUTPUT}
        assert disable_output_for_inversions(params) == []
        for key in self.OUTPUT:
            assert params[key] is True

    def test_cli_inversion_disables_output(self, monkeypatch, tmp_path):
        with pytest.warns(UserWarning, match="not written for NA or MCMC"):
            params = run_cli(
                monkeypatch,
                tmp_path,
                cli_config(
                    "na", {"ero_type": 1, "ero_option1": [1.0, 5.0]}, output=self.OUTPUT
                ),
            )
        for key in self.OUTPUT:
            assert params[key] is False


class TestBasalHeatFlux:
    """Basal heat flux boundary condition (bc_type 2)."""

    @pytest.mark.parametrize(
        "heat_prod, vx",
        [(0.0, 0.0), (1.0e-6, 0.0), (0.0, mmyr2ms(1.0)), (0.0, -mmyr2ms(1.0))],
        ids=["conduction", "heat production", "exhumation", "burial"],
    )
    def test_explicit_basal_node(self, heat_prod, vx):
        """For a temperature gradient matching the basal heat flux, the base of
        the model should change temperature at the same rate as the nodes above
        it, including heat production and advection."""
        nx = 6
        dx = 1000.0
        dt = yr2sec(1000.0)
        k = np.full(nx - 1, 2.5)
        rho = np.full(nx, 3000.0)
        cp = np.full(nx, 1000.0)
        flux_base = 0.025
        # Linear temperature profile with the gradient set by the basal heat flux
        temp_prev = 500.0 + np.arange(nx) * dx * flux_base / k[0]
        temp_new = temp_transient_explicit(
            nx,
            dx,
            dt,
            temp_prev,
            np.zeros(nx),
            2,
            temp_prev[0],
            0.0,
            flux_base,
            np.full(nx, vx),
            rho,
            cp,
            k,
            np.full(nx, heat_prod),
        )
        temp_change = temp_new - temp_prev
        assert temp_change[-1] == pytest.approx(temp_change[-2], abs=1.0e-10)

    @staticmethod
    def _basal_temperature(monkeypatch, tmp_path, solution_type):
        # Mantle removal makes the base of the model reach the mantle adiabat,
        # which changes the conductivity at the base to k_a
        run_forward(
            monkeypatch,
            tmp_path,
            time=2.0,
            dt=5000.0,
            nx=51,
            ero_option1=0.001,
            bc_type=2,
            flux_base=20.0,
            removal_fraction=0.5,
            removal_start_time=0.0,
            solution_type=solution_type,
            calc_ages=False,
            write_temps=True,
        )
        temps = np.loadtxt(
            tmp_path / "csv" / "output_temps.csv", delimiter=",", skiprows=1
        )
        return temps[-1, 1]

    @pytest.mark.parametrize("solution_type", [2, 3])
    def test_solutions_match_explicit(self, monkeypatch, tmp_path, solution_type):
        # The implicit and Crank-Nicolson solutions should use the current
        # conductivity at the base of the model, like the explicit solution
        explicit = self._basal_temperature(monkeypatch, tmp_path, 1)
        other = self._basal_temperature(monkeypatch, tmp_path, solution_type)
        assert other == pytest.approx(explicit, abs=1.0)


class TestUpdateMaterials:
    def test_material_properties_follow_moho(self):
        """All material properties, including thermal expansion, should change
        at the current Moho depth."""
        x = np.linspace(0.0, 100.0e3, 11)
        xstag = x[:-1] + 5.0e3
        temp_prev = np.linspace(0.0, 1000.0, 11)
        temp_adiabat = np.full(len(xstag), 2000.0)
        # Material property arrays for a Moho at 55 km
        arrays = {}
        for name, crust, mantle, points in [
            ("rho", 2800.0, 3300.0, x),
            ("cp", 800.0, 1000.0, x),
            ("k", 2.5, 3.5, xstag),
            ("heat_prod", 1.0e-6, 0.0, x),
            ("alphav", 2.0e-5, 4.0e-5, x),
        ]:
            arrays[name] = np.where(points > 55.0e3, mantle, crust)
        # Update the properties for a Moho at 35 km
        moho_depth = 35.0e3
        rho, cp, k, heat_prod, alphav, _ = update_materials(
            x,
            xstag,
            moho_depth,
            2800.0,
            3300.0,
            arrays["rho"],
            800.0,
            1000.0,
            arrays["cp"],
            2.5,
            3.5,
            arrays["k"],
            1.0e-6,
            -1.0,
            0.0,
            arrays["heat_prod"],
            2.0e-5,
            4.0e-5,
            arrays["alphav"],
            temp_adiabat,
            np.full(len(x), 2000.0),
            temp_prev,
            20.0,
        )
        mantle = x > moho_depth
        assert np.all(rho == np.where(mantle, 3300.0, 2800.0))
        assert np.all(cp == np.where(mantle, 1000.0, 800.0))
        assert np.all(k == np.where(xstag > moho_depth, 3.5, 2.5))
        assert np.all(heat_prod == np.where(mantle, 0.0, 1.0e-6))
        assert np.all(alphav == np.where(mantle, 4.0e-5, 2.0e-5))

    @pytest.mark.parametrize(
        "temp_base, expected",
        [
            # Base hotter than the adiabat: LAB where the temperature reaches the
            # adiabat (80 km)
            (1250.0, 80.0e3),
            # Base at the adiabat: LAB at the base of the model
            (1000.0, 100.0e3),
            # Base colder than the adiabat: LAB below the base of the model
            (900.0, np.nan),
        ],
    )
    def test_lab_depth(self, temp_base, expected):
        """LAB depths for a linear geotherm from 0 °C at the surface to temp_base
        at 100 km, with a constant mantle adiabat of 1000 °C."""
        x = np.linspace(0.0, 100.0e3, 11)
        xstag = x[:-1] + 5.0e3
        props = {
            "rho": np.zeros(len(x)),
            "cp": np.zeros(len(x)),
            "k": np.zeros(len(xstag)),
            "heat_prod": np.zeros(len(x)),
            "alphav": np.zeros(len(x)),
        }
        *_, lab_depth = update_materials(
            x,
            xstag,
            35.0e3,
            2800.0,
            3300.0,
            props["rho"],
            800.0,
            1000.0,
            props["cp"],
            2.5,
            3.5,
            props["k"],
            1.0e-6,
            -1.0,
            0.0,
            props["heat_prod"],
            2.0e-5,
            4.0e-5,
            props["alphav"],
            np.full(len(xstag), 1000.0),
            np.full(len(x), 1000.0),
            np.linspace(0.0, temp_base, len(x)),
            20.0,
        )
        assert lab_depth == pytest.approx(expected, nan_ok=True)


class TestBatchOutputFiles:
    def test_output_files_for_each_model(self, monkeypatch, tmp_path):
        """Each model in a batch run should write its own output files."""
        obs_age_file = tmp_path / "ages.csv"
        obs_age_file.write_text(
            "Age type, Age (Ma), Standard deviation (Ma), eU concentration (ppm), "
            "Grain radius (um), Sample ID, Depositional age (Ma)\n"
            "AHe, 0.8, 0.1, 40.0, 60.0, S1,\n"
        )
        run_forward(
            monkeypatch,
            tmp_path,
            run_type="batch",
            ero_option1=[1.0, 2.0],
            past_age_increment=0.5,
            obs_age_file=str(obs_age_file),
            write_temps=True,
            write_past_ages=True,
            write_age_output=True,
        )
        csv_files = {f.name for f in (tmp_path / "csv").glob("*.csv")}
        for name in ["output_temps.csv", "past_ages.csv", "age_summary.csv"]:
            assert name not in csv_files
            assert f"M0001-{name}" in csv_files
            assert f"M0002-{name}" in csv_files
        # The models have different amounts of erosion, so their final
        # temperatures should differ
        temps = [
            np.loadtxt(tmp_path / "csv" / f, delimiter=",", skiprows=1)[:, 1]
            for f in ["M0001-output_temps.csv", "M0002-output_temps.csv"]
        ]
        assert not np.allclose(temps[0], temps[1])


class TestFindLabDepth:
    x = np.linspace(0.0, 100.0e3, 11)

    @pytest.mark.parametrize(
        "temp_base, expected",
        [
            # Crosses the adiabat between nodes (at 1000 / 1200 * 100 km)
            (1200.0, 1000.0 / 1200.0 * 100.0e3),
            # Reaches the adiabat at a node (80 km)
            (1250.0, 80.0e3),
            # Reaches the adiabat at the base of the model
            (1000.0, 100.0e3),
            # Does not reach the adiabat: LAB below the base of the model
            (900.0, np.nan),
        ],
    )
    def test_constant_adiabat(self, temp_base, expected):
        temp = np.linspace(0.0, temp_base, len(self.x))
        temp_adiabat_nodes = np.full(len(self.x), 1000.0)
        lab_depth = find_lab_depth(self.x, temp, temp_adiabat_nodes, 0.0)
        assert lab_depth == pytest.approx(expected, nan_ok=True)

    def test_sloping_adiabat(self):
        # A geotherm of 50 °C at the surface increasing by 15 °C/km and an adiabat
        # of 1000 °C at the surface increasing by 5 °C/km cross at 95 km
        temp = 50.0 + 15.0e-3 * self.x
        temp_adiabat_nodes = 1000.0 + 5.0e-3 * self.x
        lab_depth = find_lab_depth(self.x, temp, temp_adiabat_nodes, 0.0)
        assert lab_depth == pytest.approx(95.0e3)

    def test_shallowest_crossing(self):
        # Temperatures above the adiabat at 40-50 km and below 80 km: the LAB is
        # the shallowest crossing (35 km, halfway between 30 and 40 km)
        temp = np.array([0, 300, 600, 900, 1100, 1100, 900, 900, 1100, 1100, 1100.0])
        temp_adiabat_nodes = np.full(len(self.x), 1000.0)
        lab_depth = find_lab_depth(self.x, temp, temp_adiabat_nodes, 0.0)
        assert lab_depth == pytest.approx(35.0e3)

    @pytest.mark.parametrize(
        "temp_30km, temp_40km, moho_depth, expected",
        [
            # Hot crust (30 km) above a hot mantle (40 km): the LAB is at the Moho
            (1100.0, 1100.0, 35.0e3, 35.0e3),
            # The crossing between 40 km (900 °C) and 50 km (1100 °C) is at 45 km,
            # which is above the Moho at 47 km: the LAB is at the Moho
            (600.0, 900.0, 47.0e3, 47.0e3),
            # The crossing at 45 km is below the Moho at 42 km
            (600.0, 900.0, 42.0e3, 45.0e3),
            # Crust-only model: no LAB in the model
            (600.0, 900.0, 100.0e3, np.nan),
        ],
    )
    def test_lab_not_in_crust(self, temp_30km, temp_40km, moho_depth, expected):
        # Temperatures above the adiabat (1000 °C) below 50 km
        temp = np.array([0, 200, 400, temp_30km, temp_40km] + [1100] * 6, dtype=float)
        temp_adiabat_nodes = np.full(len(self.x), 1000.0)
        lab_depth = find_lab_depth(self.x, temp, temp_adiabat_nodes, moho_depth)
        assert lab_depth == pytest.approx(expected, nan_ok=True)

    @pytest.mark.parametrize(
        "lab_depth, expected",
        [
            (80.0e3, "80.0 km"),
            (np.nan, "below the base of the model (> 100.0 km)"),
        ],
    )
    def test_format_lab_depth(self, lab_depth, expected):
        assert format_lab_depth(lab_depth, 100.0e3) == expected

    @pytest.mark.parametrize(
        "kwargs, initial, final",
        [
            # Base at the adiabat (default): LAB at the base of the model
            ({}, "125.0 km", "125.0 km"),
            # Base colder than the adiabat: LAB below the base of the model
            (
                {"temp_base": 1200.0},
                "below the base of the model (> 125.0 km)",
                "below the base of the model (> 125.0 km)",
            ),
            # Mantle lithosphere removal at the start of the model
            (
                {"removal_fraction": 0.5, "removal_start_time": 0.0},
                "87.5 km",
                None,
            ),
        ],
    )
    @pytest.mark.filterwarnings("ignore:The basal temperature")
    def test_screen_output(self, monkeypatch, tmp_path, capsys, kwargs, initial, final):
        run_forward(
            monkeypatch,
            tmp_path,
            nx=51,
            dt=5000.0,
            calc_ages=False,
            verbose=1,
            **kwargs,
        )
        output = capsys.readouterr().out
        assert f"- Initial LAB depth: {initial}" in output
        if final is not None:
            assert f"- Final LAB depth: {final}" in output


class TestMantleRemoval:
    @pytest.mark.parametrize("removal_start_time", [0.0, 0.01])
    def test_removed_mantle_follows_adiabat(
        self, monkeypatch, tmp_path, removal_start_time
    ):
        """Removed mantle lithosphere should be replaced by mantle at the
        temperature of the mantle adiabat (temp_adiabat_ref), which can differ
        from the basal temperature."""
        # The different basal temperature is intended here
        with pytest.warns(UserWarning, match="below the reference mantle adiabat"):
            run_forward(
                monkeypatch,
                tmp_path,
                time=0.02,
                dt=5000.0,
                nx=51,
                ero_option1=0.0,
                temp_base=1200.0,
                temp_adiabat_ref=1300.0,
                mantle_adiabat=False,
                removal_fraction=0.5,
                removal_start_time=removal_start_time,
                calc_ages=False,
                write_temps=True,
            )
        temps = np.loadtxt(
            tmp_path / "csv" / "output_temps.csv", delimiter=",", skiprows=1
        )
        # The removed mantle (below 87.5 km) should be close to the adiabat away
        # from the base of the model, where the temperature is fixed at 1200 °C
        depth = temps[:, 0]
        removed = (depth > 95.0e3) & (depth < 115.0e3)
        assert temps[removed, 1] == pytest.approx(1300.0, abs=5.0)


class TestLabWarnings:
    """Warnings for basal temperatures that differ from the mantle adiabat."""

    @staticmethod
    def _warnings(monkeypatch, tmp_path, **kwargs):
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run_forward(
                monkeypatch,
                tmp_path,
                time=1.0,
                dt=5000.0,
                nx=51,
                ero_option1=0.5,
                calc_ages=False,
                **kwargs,
            )
        return [str(w.message) for w in caught]

    @pytest.mark.parametrize(
        "temp_base, bc_type, removal_fraction, expected, not_expected",
        [
            # Base at the adiabat: no warning
            (1300.0, 1, 0.0, [], []),
            # Cool base, for either boundary condition and with removal
            (1200.0, 1, 0.0, ["is below"], ["Removed mantle"]),
            (1200.0, 2, 0.0, ["is below"], ["Removed mantle"]),
            (1200.0, 1, 0.5, ["is below", "Removed mantle"], []),
            # Hot base, with advice for a fixed basal temperature (bc_type 1)
            (1400.0, 1, 0.0, ["exceeds", "Normally"], []),
            (1400.0, 2, 0.0, ["exceeds"], ["Normally"]),
        ],
    )
    def test_temp_base_and_adiabat(
        self,
        monkeypatch,
        tmp_path,
        temp_base,
        bc_type,
        removal_fraction,
        expected,
        not_expected,
    ):
        messages = self._warnings(
            monkeypatch,
            tmp_path,
            temp_base=temp_base,
            temp_adiabat_ref=1300.0,
            bc_type=bc_type,
            flux_base=40.0,
            removal_fraction=removal_fraction,
            removal_start_time=0.5,
        )
        lab_messages = [m for m in messages if "(temp_adiabat_ref)" in m]
        if expected:
            assert len(lab_messages) == 1
            for text in expected:
                assert text in lab_messages[0]
            for text in not_expected:
                assert text not in lab_messages[0]
        else:
            assert lab_messages == []

    @pytest.mark.parametrize(
        "flux_base, temp_base, init_moho_depth, warned",
        [
            # Low basal heat flux: the base cools well below the adiabat
            (5.0, 1300.0, 50.0, True),
            # High basal heat flux: the base stays near or above the adiabat
            (40.0, 1300.0, 50.0, False),
            # The base starts below the adiabat (warned about at the start)
            (5.0, 1200.0, 50.0, False),
            # Crust-only model
            (5.0, 1300.0, 125.0, False),
        ],
    )
    def test_base_below_adiabat_during_run(
        self, monkeypatch, tmp_path, flux_base, temp_base, init_moho_depth, warned
    ):
        messages = self._warnings(
            monkeypatch,
            tmp_path,
            bc_type=2,
            flux_base=flux_base,
            temp_base=temp_base,
            init_moho_depth=init_moho_depth,
        )
        found = any("fell up to" in m for m in messages)
        assert found is warned

    def test_no_warning_for_crust_only_models(self, monkeypatch, tmp_path):
        messages = self._warnings(
            monkeypatch,
            tmp_path,
            length=40.0,
            init_moho_depth=40.0,
            temp_base=600.0,
        )
        assert not any("(temp_adiabat_ref)" in m for m in messages)


class TestLinearInterpolator:
    x = np.linspace(0.0, 100.0e3, 21)
    y = 1300.0 * (x / x[-1]) ** 1.5

    def test_matches_scipy_interp1d(self):
        from scipy.interpolate import interp1d

        x_new = np.random.default_rng(0).uniform(self.x[0], self.x[-1], 200)
        expected = interp1d(self.x, self.y)(x_new)
        result = linear_interpolator(self.x, self.y)(x_new)
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

    def test_scalar_input_and_endpoints(self):
        interpolate = linear_interpolator(self.x, self.y)
        assert float(interpolate(self.x[0])) == pytest.approx(self.y[0])
        assert float(interpolate(self.x[-1])) == pytest.approx(self.y[-1])
        assert float(interpolate(2.5e3)) == pytest.approx(0.5 * (self.y[0] + self.y[1]))

    def test_below_range_raises(self):
        interpolate = linear_interpolator(self.x, self.y)
        with pytest.raises(ValueError, match="below the interpolation range"):
            interpolate(-1.0)
        with pytest.raises(ValueError, match="below the interpolation range"):
            interpolate(np.array([10.0e3, -5.0e3]))

    def test_above_range_raises(self):
        interpolate = linear_interpolator(self.x, self.y)
        with pytest.raises(ValueError, match="above the interpolation range"):
            interpolate(100.0e3 + 1.0)
        with pytest.raises(ValueError, match="above the interpolation range"):
            interpolate(np.array([10.0e3, 200.0e3]))

    def test_data_are_copied(self):
        y = self.y.copy()
        interpolate = linear_interpolator(self.x, y)
        y[:] = 0.0
        assert float(interpolate(self.x[-1])) == pytest.approx(self.y[-1])


class TestDefineBcRows:
    def test_constant_basal_temperature(self):
        surface_row, basal_row = define_bc_rows(1)
        np.testing.assert_array_equal(surface_row, [1.0, 0.0])
        np.testing.assert_array_equal(basal_row, [0.0, 0.0, 1.0])

    def test_constant_basal_heat_flux(self):
        surface_row, basal_row = define_bc_rows(2)
        np.testing.assert_array_equal(surface_row, [1.0, 0.0])
        np.testing.assert_array_equal(basal_row, [1.0, -4.0, 3.0])

    def test_bad_bc_type_raises(self):
        with pytest.raises(ValueError, match="Bad boundary condition type"):
            define_bc_rows(3)


class TestImplicitSolvers:
    """Checks the implicit solvers against analytical steady-state geotherms.

    With uniform conductivity and heat production and no advection, the
    steady-state geotherm is quadratic in depth, which the finite-difference
    scheme (including the one-sided basal heat flux condition) reproduces exactly.
    """

    nx = 51
    length = 100.0e3
    x = np.linspace(0.0, length, nx)
    dx = x[1] - x[0]
    temp_surf = 0.0
    temp_base = 1300.0
    flux_base = 0.02
    k_value = 2.5
    heat_prod_value = 1.0e-6
    rho = np.full(nx, 3000.0)
    cp = np.full(nx, 1000.0)
    k = np.full(nx - 1, k_value)
    heat_prod = np.full(nx, heat_prod_value)
    vx = np.zeros(nx)
    dt = yr2sec(1.0e5)

    def geotherm_fixed_base(self):
        h_k = self.heat_prod_value / self.k_value
        return (
            self.temp_surf
            + (self.temp_base - self.temp_surf) * self.x / self.length
            + 0.5 * h_k * self.x * (self.length - self.x)
        )

    def geotherm_flux_base(self):
        return (
            self.temp_surf
            + (self.flux_base + self.heat_prod_value * self.length)
            / self.k_value
            * self.x
            - 0.5 * self.heat_prod_value / self.k_value * self.x**2
        )

    def bc_setup(self, bc_type):
        surface_row, basal_row = define_bc_rows(bc_type)
        b_vector = np.zeros(self.nx)
        b_vector[0] = self.temp_surf
        if bc_type == 1:
            b_vector[-1] = self.temp_base
            expected = self.geotherm_fixed_base()
        else:
            b_vector[-1] = 2 * self.flux_base * self.dx / self.k[-1]
            expected = self.geotherm_flux_base()
        return surface_row, basal_row, b_vector, expected

    def test_steady_state(self):
        temp = temp_ss_implicit(
            self.nx,
            self.dx,
            np.zeros(self.nx),
            self.temp_surf,
            self.temp_base,
            self.vx,
            self.rho,
            self.cp,
            self.k,
            self.heat_prod,
        )
        np.testing.assert_allclose(temp, self.geotherm_fixed_base(), atol=1e-8)

    @pytest.mark.parametrize("bc_type", [1, 2])
    @pytest.mark.parametrize(
        "solver", [temp_transient_implicit, temp_transient_crank_nicolson]
    )
    def test_transient_steady_state_unchanged(self, solver, bc_type):
        surface_row, basal_row, b_vector, expected = self.bc_setup(bc_type)
        temp = solver(
            self.nx,
            self.dx,
            self.dt,
            surface_row,
            basal_row,
            b_vector,
            expected.copy(),
            self.vx,
            self.rho,
            self.cp,
            self.k,
            self.heat_prod,
        )
        np.testing.assert_allclose(temp, expected, atol=1e-8)

    @pytest.mark.parametrize("bc_type", [1, 2])
    @pytest.mark.parametrize(
        "solver", [temp_transient_implicit, temp_transient_crank_nicolson]
    )
    def test_transient_approaches_steady_state(self, solver, bc_type):
        surface_row, basal_row, b_vector, expected = self.bc_setup(bc_type)
        temp = np.full(self.nx, self.temp_surf)
        # Run for ~10 diffusion times (L**2 / kappa ~ 380 Myr)
        for _ in range(4000):
            temp = solver(
                self.nx,
                self.dx,
                yr2sec(1.0e6),
                surface_row,
                basal_row,
                b_vector,
                temp,
                self.vx,
                self.rho,
                self.cp,
                self.k,
                self.heat_prod,
            )
        np.testing.assert_allclose(temp, expected, atol=1e-3)


class TestGetFileSuffix:
    def test_single_particle_has_no_suffix(self):
        assert get_file_suffix(np.array([0.0]), 0) == ""

    def test_multiple_particles_use_surface_time(self):
        surface_times_ma = np.array([20.0, 10.0, 0.0])
        suffixes = [get_file_suffix(surface_times_ma, i) for i in range(3)]
        assert suffixes == ["_20.0Ma", "_10.0Ma", "_0.0Ma"]


class TestExplicitUpwinding:
    """Upwinding of the advection term in temp_transient_explicit.

    vx > 0 is upward motion (decreasing depth), so heat is advected from the
    node below; for vx < 0 it is advected from the node above.
    """

    nx = 8
    dx = 1000.0
    dt = yr2sec(1000.0)
    rho = np.full(nx, 3000.0)
    cp = np.full(nx, 1000.0)
    heat_prod = np.zeros(nx)

    def test_direction_per_node(self):
        # No conduction, curved profile so the differences above and below differ
        k = np.zeros(self.nx - 1)
        temp_prev = 10.0 * np.arange(self.nx) ** 2
        v = mmyr2ms(1.0)
        # Velocity changes sign with depth: upward above, downward below
        vx = np.array([v, v, v, v, -v, -v, -v, -v])
        temp_new = temp_transient_explicit(
            self.nx,
            self.dx,
            self.dt,
            temp_prev,
            np.zeros(self.nx),
            1,
            temp_prev[0],
            temp_prev[-1],
            0.0,
            vx,
            self.rho,
            self.cp,
            k,
            self.heat_prod,
        )
        expected = temp_prev.copy()
        for i in range(1, self.nx - 1):
            if vx[i] > 0:
                gradient = (temp_prev[i + 1] - temp_prev[i]) / self.dx
            else:
                gradient = (temp_prev[i] - temp_prev[i - 1]) / self.dx
            expected[i] = temp_prev[i] + vx[i] * gradient * self.dt
        np.testing.assert_allclose(temp_new, expected, rtol=1e-12)

    @pytest.mark.parametrize("v_mmyr", [10.0, -10.0], ids=["exhumation", "burial"])
    def test_pure_advection_is_stable(self, v_mmyr):
        # Advect a temperature step with negligible conduction (Courant number 0.5)
        nx = 201
        x = np.linspace(0.0, 100.0e3, nx)
        dx = x[1] - x[0]
        v = mmyr2ms(v_mmyr)
        dt = 0.5 * dx / abs(v)
        temp = np.where(x > 50.0e3, 1000.0, 0.0)
        nsteps = 100
        for _ in range(nsteps):
            temp = temp_transient_explicit(
                nx,
                dx,
                dt,
                temp,
                np.zeros(nx),
                1,
                0.0,
                1000.0,
                0.0,
                np.full(nx, v),
                np.full(nx, 3000.0),
                np.full(nx, 1000.0),
                np.full(nx - 1, 1.0e-6),
                np.zeros(nx),
            )
        assert temp.min() >= -1.0e-6
        assert temp.max() <= 1000.0 + 1.0e-6
        # The step moves up (exhumation) or down (burial) by v * dt * nsteps
        step_depth = x[np.argmax(temp > 500.0)]
        expected_depth = 50.0e3 - v * dt * nsteps
        assert step_depth == pytest.approx(expected_depth, abs=2.0 * dx)

    @pytest.mark.parametrize("v_mmyr", [1.0, -1.0], ids=["exhumation", "burial"])
    def test_basal_node_direction(self, v_mmyr):
        # Compare runs with and without advection to isolate the advection term
        k = np.full(self.nx - 1, 2.5)
        flux_base = 0.025
        temp_prev = 10.0 * np.arange(self.nx) ** 2
        v = mmyr2ms(v_mmyr)

        def basal_temp(vx_value):
            return temp_transient_explicit(
                self.nx,
                self.dx,
                self.dt,
                temp_prev,
                np.zeros(self.nx),
                2,
                temp_prev[0],
                0.0,
                flux_base,
                np.full(self.nx, vx_value),
                self.rho,
                self.cp,
                k,
                self.heat_prod,
            )[-1]

        advection_change = basal_temp(v) - basal_temp(0.0)
        temp_ghost = temp_prev[-2] + 2 * flux_base * self.dx / k[-1]
        if v > 0:
            gradient = (temp_ghost - temp_prev[-1]) / self.dx
        else:
            gradient = (temp_prev[-1] - temp_prev[-2]) / self.dx
        assert advection_change == pytest.approx(v * gradient * self.dt, rel=1e-9)


class TestCrustOnlyModels:
    """Models without mantle lithosphere (Moho at or below the model base)."""

    def test_no_asthenosphere_conductivity_in_crust(self):
        # Crust-only model (Moho at the base) with temperatures above the adiabat
        x = np.linspace(0.0, 40.0e3, 5)
        xstag = x[:-1] + 5.0e3
        temp_prev = np.linspace(0.0, 1400.0, 5)
        props = {
            "rho": np.zeros(len(x)),
            "cp": np.zeros(len(x)),
            "k": np.zeros(len(xstag)),
            "heat_prod": np.zeros(len(x)),
            "alphav": np.zeros(len(x)),
        }
        _, _, k, _, _, lab_depth = update_materials(
            x,
            xstag,
            40.0e3,
            2800.0,
            3300.0,
            props["rho"],
            800.0,
            1000.0,
            props["cp"],
            2.5,
            3.5,
            props["k"],
            1.0e-6,
            -1.0,
            0.0,
            props["heat_prod"],
            2.0e-5,
            4.0e-5,
            props["alphav"],
            np.full(len(xstag), 1000.0),
            np.full(len(x), 1000.0),
            temp_prev,
            20.0,
        )
        assert np.all(k == 2.5)
        assert np.isnan(lab_depth)

    def test_removal_requires_mantle_lithosphere(self, monkeypatch, tmp_path):
        with pytest.raises(ValueError, match="requires a model that includes mantle"):
            run_forward(
                monkeypatch,
                tmp_path,
                length=40.0,
                init_moho_depth=40.0,
                temp_base=600.0,
                removal_fraction=0.5,
                removal_start_time=0.5,
            )


class TestExplicitStability:
    """Stability conditions for the explicit solution.

    With kappa = 1e-6 m^2/s and dx = 1 km, the time step and velocity are chosen
    to give the conduction (cond_stab = kappa * dt / dx**2) and advection
    (adv_stab = vx * dt / dx) stability values.
    """

    kappa = 1.0e-6
    dx = 1000.0

    def _check(self, cond_stab, adv_stab):
        dt = cond_stab * self.dx**2 / self.kappa
        vx = adv_stab * self.dx / dt
        # k = 3 W/m/K, rho = 3000 kg/m^3, cp = 1000 J/kg/K give kappa = 1e-6 m^2/s
        return calculate_explicit_stability(
            vx, 3.0, 3000.0, 1000.0, 3.0, 3000.0, 1000.0, 3.0, dt, self.dx, 0.5, 0.5
        )

    def test_stable(self):
        cond_stab, adv_stab = self._check(0.3, 0.2)
        assert cond_stab == pytest.approx(0.3)
        assert adv_stab == pytest.approx(0.2)

    @pytest.mark.parametrize(
        "cond_stab, adv_stab, message",
        [
            (0.5, 0.0, "Heat conduction solution unstable"),
            (0.1, 0.5, "Heat advection solution unstable"),
            # Downward velocities (burial) are checked using their magnitude
            (0.1, -0.5, "Heat advection solution unstable"),
            # Each value is below its own limit, but 2 * 0.45 + 0.3 = 1.2 > 1
            (0.45, 0.3, "Combined heat conduction and advection"),
        ],
    )
    def test_unstable(self, cond_stab, adv_stab, message):
        with pytest.raises(UnstableSolutionError, match=message):
            self._check(cond_stab, adv_stab)

    @pytest.mark.parametrize(
        "cond_stab, adv_stab, stable",
        [(0.45, 0.09, True), (0.3, 0.39, True), (0.45, 0.3, False)],
    )
    def test_explicit_solution_bounded(self, cond_stab, adv_stab, stable):
        """Temperatures stay within their initial range only if the combined
        condition is met (here for an alternating, highly unstable profile)."""
        nx = 51
        dt = cond_stab * self.dx**2 / self.kappa
        vx = adv_stab * self.dx / dt
        temp = np.where(np.arange(nx) % 2 == 0, 1.0, 0.0)
        temp[0] = temp[-1] = 0.0
        for _ in range(200):
            temp = temp_transient_explicit(
                nx,
                self.dx,
                dt,
                temp,
                np.zeros(nx),
                1,
                0.0,
                0.0,
                0.0,
                np.full(nx, vx),
                np.full(nx, 3000.0),
                np.full(nx, 1000.0),
                np.full(nx - 1, 3.0),
                np.zeros(nx),
            )
        bounded = bool(temp.min() >= -1.0e-12 and temp.max() <= 1.0 + 1.0e-12)
        assert bounded is stable

    @pytest.mark.parametrize(
        "ero_type, ero_options",
        [
            (1, {"ero_option1": -2.0}),
            (3, {"ero_option1": -2.0, "ero_option2": 1.0}),
            (4, {"ero_option1": -1.0, "ero_option2": -1.0}),
            (5, {"ero_option2": -2.0}),
            (6, {"ero_option1": -0.5, "ero_option3": -2.0}),
        ],
    )
    def test_max_velocity_is_magnitude(self, ero_type, ero_options):
        """The maximum velocity used for the stability check is a magnitude, also
        for downward (negative) velocities."""
        params = init_params(ero_type=ero_type, **ero_options)
        x = np.linspace(0.0, 100.0e3, 11)
        _, _, vx_max, _ = calculate_erosion_rate(
            params,
            yr2sec(5000.0),
            myr2sec(10.0),
            0.0,
            x,
            np.zeros(len(x)),
            0.0,
            35.0e3,
            False,
            0.0,
        )
        assert vx_max > 0.0

    @pytest.mark.parametrize("rate2, stable", [(5.0, True), (20.0, False)])
    def test_velocity_increase_during_run(self, monkeypatch, tmp_path, rate2, stable):
        """The stability is checked again when the velocity increases during the
        run, here when a faster second erosion stage starts after 1 Myr.

        With nx = 21 and dt = 80 kyr, 2 * cond_stab is 0.80, and the advection
        term adds 0.06 at 5 mm/yr and 0.26 at 20 mm/yr.
        """
        stages = [
            {
                "type": "constant",
                "unit": "erosion_rate",
                "duration_myr": 1.0,
                "parameter1": 0.1,
            },
            {
                "type": "constant",
                "unit": "erosion_rate",
                "duration_myr": 1.0,
                "parameter1": rate2,
            },
        ]
        model = dict(
            time=2.0, dt=80000.0, ero_type=0, ero_stages=stages, solution_type=1
        )
        if stable:
            run_forward(monkeypatch, tmp_path, **model)
        else:
            with pytest.raises(
                UnstableSolutionError, match="Combined.*20.00 mm/yr at 1.04 Myr"
            ):
                run_forward(monkeypatch, tmp_path, **model)


class TestInversionLimits:
    """Limits on the total exhumation and burial in NA and MCMC inversions only
    apply to the step-function erosion model (ero_type 2), where ero_option1, 3,
    5, 7 and 9 are thicknesses. Models that exceed the limits are rejected."""

    @pytest.mark.parametrize(
        "values, fixed, exceeded",
        [
            # Total exhumation of 35 km (the limit)
            ({"ero_option1": 10.0, "ero_option3": 25.0}, {}, False),
            # Total exhumation over 35 km
            ({"ero_option1": 10.0, "ero_option3": 26.0}, {}, True),
            # Burial (10 km) offset by exhumation: 45 km of exhumation is allowed
            ({"ero_option1": -10.0, "ero_option3": 45.0}, {}, False),
            # Total burial over 15 km
            ({"ero_option1": 10.0, "ero_option3": -26.0}, {}, True),
            # Total exhumation over 35 km after the first interval, even though the
            # final total exhumation (30 km) is within the limit
            ({"ero_option1": 40.0, "ero_option3": -10.0}, {}, True),
            # Sample ends above the surface
            ({"ero_option1": -5.0, "ero_option3": 2.0}, {}, True),
            # Thicknesses that are not inverted are included in the totals
            ({"ero_option3": 20.0}, {"ero_option1": 10.0}, False),
            ({"ero_option3": 20.0}, {"ero_option1": 10.0, "ero_option7": 10.0}, True),
            # Parameters that are not thicknesses are not included
            ({"ero_option2": 50.0, "ero_option3": 20.0}, {}, False),
        ],
    )
    def test_exceeds_ero_type2_limits(self, values, fixed, exceeded):
        params = init_params(ero_type=2, **fixed)
        assert exceeds_ero_type2_limits(values, params, 35.0, 15.0) is exceeded

    @pytest.mark.parametrize(
        "ero_type, fixed, names, bounds, x, expected",
        [
            # Fault dip angle (ero_option3) for ero_type 7 is not limited
            (7, {"ero_option1": 5.0}, ["ero_option3"], [(30.0, 60.0)], [45.0], 0.0),
            # Negative rates for ero_type 6 are not rejected
            (
                6,
                {},
                ["ero_option1", "ero_option3"],
                [(-1.0, 1.0), (-3.0, 3.0)],
                [-0.5, -2.0],
                0.0,
            ),
            # ero_type 2: total exhumation within 35 km is accepted
            (2, {"ero_option1": 20.0}, ["ero_option3"], [(0.0, 30.0)], [10.0], 0.0),
            # ero_type 2: total exhumation over 35 km is rejected
            (
                2,
                {"ero_option1": 20.0},
                ["ero_option3"],
                [(0.0, 30.0)],
                [20.0],
                -np.inf,
            ),
            # ero_type 2: net burial (sample above the surface) is rejected
            (
                2,
                {},
                ["ero_option1", "ero_option3"],
                [(-10.0, 10.0), (-10.0, 10.0)],
                [-5.0, 2.0],
                -np.inf,
            ),
            # ero_type 2: total exhumation over 35 km after the first interval is
            # rejected
            (
                2,
                {},
                ["ero_option1", "ero_option3"],
                [(0.0, 50.0), (-20.0, 20.0)],
                [40.0, -10.0],
                -np.inf,
            ),
        ],
    )
    def test_mcmc_prior(self, monkeypatch, ero_type, fixed, names, bounds, x, expected):
        import tc1d.tc1d as tc1d_module

        monkeypatch.setattr(tc1d_module, "global_bounds", bounds)
        monkeypatch.setattr(tc1d_module, "global_param_names", names)
        monkeypatch.setattr(
            tc1d_module, "global_params", init_params(ero_type=ero_type, **fixed)
        )
        assert tc1d_module.log_prior(np.array(x)) == expected

    @staticmethod
    def _na_values(monkeypatch, tmp_path, erosion_model, samples, keys):
        """Runs an NA inversion with the given samples and returns the values of
        keys passed to the forward model for each sample."""
        import matplotlib
        import tc1d.tc1d as tc1d_module

        matplotlib.use("Agg")
        used = []

        def fake_run_model(params):
            used.append([params[key] for key in keys])
            return 1.0

        class FakeSearcher:
            def __init__(self, objective, ns, nr, ni, n, bounds):
                self.objective = objective
                self.ni = ni
                self.bounds = bounds

            def run(self):
                self.samples = np.array(samples)
                self.objectives = np.array([self.objective(x) for x in self.samples])

        class FakeAppraiser:
            def __init__(self, initial_ensemble, log_ppd, bounds, **kwargs):
                ndim = initial_ensemble.shape[1]
                self.samples = initial_ensemble
                self.mean = initial_ensemble.mean(axis=0)
                self.sample_mean_error = np.zeros(ndim)
                self.covariance = np.atleast_2d(np.cov(initial_ensemble.T))
                self.sample_covariance_error = np.zeros((ndim, ndim))

            def run(self):
                pass

        monkeypatch.setattr(tc1d_module, "run_model", fake_run_model)
        monkeypatch.setattr(tc1d_module, "NASearcher", FakeSearcher)
        monkeypatch.setattr(tc1d_module, "NAAppraiser", FakeAppraiser)
        config = cli_config(
            "na",
            erosion_model,
            general={"verbose": 0},
            plotting={"no_display_plots": True},
        )
        run_cli(monkeypatch, tmp_path, config, run_drivers=True)
        return used

    def test_na_ero_type7_not_limited(self, monkeypatch, tmp_path):
        """Fault dip angles (ero_option3) for ero_type 7 should be used as sampled."""
        erosion_model = {
            "ero_type": 7,
            "ero_option1": [1.0, 5.0],
            "ero_option2": 0.5,
            "ero_option3": [30.0, 60.0],
            "ero_option4": 30.0,
        }
        # Slip rate (ero_option1) and dip angle (ero_option3)
        samples = [[5.0, 30.0], [4.0, 45.0], [2.0, 60.0], [3.0, 35.0]]
        used = self._na_values(
            monkeypatch,
            tmp_path,
            erosion_model,
            samples,
            ["ero_option1", "ero_option3"],
        )
        np.testing.assert_allclose(used, samples)

    @pytest.mark.parametrize(
        "ero_option1, keys, samples, rejected",
        [
            # Thicknesses of the first (ero_option1) and second (ero_option3)
            # intervals are inverted
            (
                [10.0, 30.0],
                ["ero_option1", "ero_option3"],
                [[20.0, 10.0], [15.0, 25.0], [25.0, 5.0], [30.0, 10.0]],
                [False, True, False, True],
            ),
            # Thickness of the first interval (ero_option1) is fixed at 20 km
            (20.0, ["ero_option3"], [[10.0], [25.0], [5.0]], [False, True, False]),
        ],
        ids=["ero_option1 inverted", "ero_option1 fixed"],
    )
    def test_na_ero_type2_rejected(
        self, monkeypatch, tmp_path, ero_option1, keys, samples, rejected
    ):
        """Models for ero_type 2 with a total exhumation over 35 km should be
        rejected without running the forward model. The sampled values should not
        be changed, and rejected models should have a large misfit in the NA
        results."""
        erosion_model = {
            "ero_type": 2,
            "ero_option1": ero_option1,
            "ero_option2": 5.0,
            "ero_option3": [0.0, 30.0],
        }
        used = self._na_values(monkeypatch, tmp_path, erosion_model, samples, keys)
        # The forward model is only run for the models that are not rejected
        accepted = [s for s, r in zip(samples, rejected) if not r]
        np.testing.assert_allclose(used, accepted)
        results = np.loadtxt(
            tmp_path / "csv" / "na_searcher_results.csv", delimiter=",", skiprows=1
        )
        np.testing.assert_allclose(results[:, :-1], samples)
        np.testing.assert_allclose(
            results[:, -1], [1.0e10 if r else 1.0 for r in rejected]
        )


class TestSingleParameterInversion:
    @pytest.mark.parametrize(
        "run_type, plot_file",
        [("na", "na_histograms.png"), ("mcmc", "mcmc_corner.png")],
    )
    def test_inversion_with_one_parameter(
        self, monkeypatch, tmp_path, run_type, plot_file
    ):
        """NA and MCMC inversions should work (including their plots) when only
        one parameter is inverted."""
        import matplotlib

        matplotlib.use("Agg")
        config = cli_config(
            run_type,
            {"ero_type": 1, "ero_option1": [0.5, 2.0]},
            general={"verbose": 0},
            geometry_time={"time": 1.0, "dt": 20000.0, "nx": 21},
            observations={"obs_age_file": TestLogFile.OBS_AGE_FILE},
            plotting={"no_plot_results": True, "no_display_plots": True},
            output={"save_plots": True},
            inversion={
                "neighbourhood_algorithm": {
                    "na_ns": 2,
                    "na_nr": 1,
                    "na_ni": 2,
                    "na_n": 1,
                    "na_n_resample": 4,
                    "na_n_walkers": 1,
                },
                "mcmc": {
                    "mcmc_nwalkers": 4,
                    "mcmc_nsteps": 2,
                    "mcmc_discard": 0,
                    "mcmc_thin": 1,
                },
            },
        )
        run_cli(monkeypatch, tmp_path, config, run_drivers=True)
        assert (tmp_path / "png" / plot_file).exists()


class TestAgeDataFile:
    HEADER = (
        "Age type, Age (Ma), Standard deviation (Ma), eU concentration (ppm), "
        "Grain radius (um), Sample ID, Depositional age (Ma)\n"
    )

    def _write(self, tmp_path, rows):
        age_file = tmp_path / "ages.csv"
        age_file.write_text(self.HEADER + rows)
        return age_file

    def test_unsupported_age_type_raises(self, tmp_path):
        # Blank lines should not change the line number in the message
        age_file = self._write(
            tmp_path, "\nAHe, 9.0, 0.5, 40.0, 60.0, S1,\n\nUPb, 300.0, 5.0, , , S1,\n"
        )
        with pytest.raises(
            ValueError, match=r"Unsupported age type \(UPb\) on age data file line 5"
        ):
            read_age_data_file(age_file, init_params())

    def test_wrong_number_of_values_raises(self, tmp_path):
        age_file = self._write(
            tmp_path, "AHe, 9.0, 0.5, 40.0, 60.0, S1,\nZHe, 28.0, 1.5, 900.0, 60.0\n"
        )
        with pytest.raises(ValueError, match="file line 3 contains 5"):
            read_age_data_file(age_file, init_params())

    def test_missing_value_warning_line_number(self, tmp_path):
        age_file = self._write(tmp_path, "\n\nAHe, 9.0, 0.5, , 60.0, S1,\n")
        with pytest.warns(UserWarning, match="AHe age on data file line 4"):
            read_age_data_file(age_file, init_params(verbose=0))

    @pytest.mark.parametrize(
        "contents",
        ["", HEADER, HEADER + "\n  \n"],
        ids=["empty file", "header only", "header and blank lines"],
    )
    def test_no_ages_raises(self, tmp_path, contents):
        age_file = tmp_path / "ages.csv"
        age_file.write_text(contents)
        with pytest.raises(ValueError, match="No measured ages found"):
            read_age_data_file(age_file, init_params())

    def test_forward_model_fails_for_unsupported_age_type(self, monkeypatch, tmp_path):
        age_file = self._write(
            tmp_path, "AHe, 9.0, 0.5, 40.0, 60.0, S1,\nUPb, 300.0, 5.0, , , S1,\n"
        )
        with pytest.raises(ValueError, match="Unsupported age type"):
            run_forward(monkeypatch, tmp_path, obs_age_file=str(age_file))


class TestRemovedTemperatureOptions:
    """read_temps and compare_temps are no longer supported, but are accepted in
    YAML input files for backwards compatibility."""

    @pytest.mark.parametrize("option", ["--read-temps", "--compare-temps"])
    def test_cli_options_removed(self, monkeypatch, capsys, option):
        monkeypatch.setattr("sys.argv", ["tc1d-cli", option])
        with pytest.raises(SystemExit) as exit_info:
            tc1d_cli.main()
        assert exit_info.value.code == 2
        assert f"unrecognized arguments: {option}" in capsys.readouterr().err

    @pytest.mark.parametrize(
        "advanced, warned",
        [
            ({"read_temps": False, "compare_temps": False}, []),
            ({"read_temps": True, "compare_temps": False}, ["read_temps"]),
            (
                {"read_temps": True, "compare_temps": True},
                ["read_temps", "compare_temps"],
            ),
        ],
    )
    def test_yaml_options_ignored(
        self, monkeypatch, tmp_path, capsys, advanced, warned
    ):
        config = cli_config(
            "forward", {"ero_type": 1, "ero_option1": 1.0}, advanced=advanced
        )
        params = run_cli(monkeypatch, tmp_path, config)
        assert "read_temps" not in params
        assert "compare_temps" not in params
        err = capsys.readouterr().err
        for key in ["read_temps", "compare_temps"]:
            if key in warned:
                assert f"{key}=True in the YAML input file will be ignored" in err
            else:
                assert key not in err


class TestAgeSummary:
    def test_summary_for_measured_ages_from_parameters(self, monkeypatch, tmp_path):
        """The age summary for measured ages given as parameters (not in an age
        data file) should include the predicted age eU and grain radius for
        (U-Th)/He ages, and leave them empty for fission-track ages."""
        import csv

        params = run_forward(
            monkeypatch,
            tmp_path,
            obs_ahe=[1.0],
            obs_ahe_stdev=[0.1],
            obs_aft=[2.0],
            obs_aft_stdev=[0.2],
            obs_zhe=[3.0],
            obs_zhe_stdev=[0.3],
            obs_zft=[4.0],
            obs_zft_stdev=[0.4],
            write_age_output=True,
        )
        with open(tmp_path / "csv" / "age_summary.csv") as f:
            rows = {row["Age type"]: row for row in csv.DictReader(f)}
        assert list(rows) == ["AHe", "AFT", "ZHe", "ZFT"]
        expected = {
            "AHe": (
                calculate_eu(params["ap_uranium"], params["ap_thorium"]),
                params["ap_rad"],
            ),
            "ZHe": (
                calculate_eu(params["zr_uranium"], params["zr_thorium"]),
                params["zr_rad"],
            ),
        }
        for age_type, row in rows.items():
            eu = row["Predicted age eU (ppm)"]
            radius = row["Predicted age grain radius (um)"]
            if age_type in expected:
                assert float(eu) == pytest.approx(expected[age_type][0])
                assert float(radius) == pytest.approx(expected[age_type][1])
            else:
                assert eu == ""
                assert radius == ""


class TestStartingDepths:
    """Tracked samples must start within the model."""

    SURFACE_TIMES = np.array([5.0, 0.0])

    @pytest.mark.parametrize(
        "depths, fixed_moho",
        [
            ([2000.0, 5000.0], False),
            # Within 5 cm of the surface counts as being at the surface
            ([-0.04, 5000.0], False),
            # Below the base of the model in a fixed-Moho model
            ([2000.0, 130.0e3], True),
        ],
    )
    def test_valid_depths(self, depths, fixed_moho):
        check_starting_depths(
            np.array(depths), self.SURFACE_TIMES, 125.0e3, fixed_moho, 35.0e3
        )

    def test_above_surface(self):
        with pytest.raises(
            ValueError, match="at 5.0 Ma would start 2.50 km above the model surface"
        ):
            check_starting_depths(
                np.array([-2500.0, 5000.0]), self.SURFACE_TIMES, 125.0e3, False, 35.0e3
            )

    def test_below_base(self):
        with pytest.raises(
            ValueError,
            match="at 0.0 Ma would start 5.00 km below the base of the model",
        ):
            check_starting_depths(
                np.array([2000.0, 130.0e3]), self.SURFACE_TIMES, 125.0e3, False, 35.0e3
            )

    @pytest.mark.parametrize(
        "ero_option1, message",
        [
            # Burial instead of exhumation
            (-0.5, "would start 0.50 km above the model surface"),
            # More exhumation than the model thickness (125 km)
            (150.0, "would start 25.00 km below the base of the model"),
        ],
    )
    def test_forward_model(self, monkeypatch, tmp_path, ero_option1, message):
        with pytest.raises(ValueError, match=message):
            run_forward(monkeypatch, tmp_path, ero_option1=ero_option1)


class TestInputChecks:
    """Input combinations that previously crashed or gave misleading results."""

    @pytest.mark.parametrize("age_type", ["ahe", "aft", "zhe", "zft"])
    def test_measured_ages_without_stdev(self, age_type):
        params = init_params(
            **{f"obs_{age_type}": [5.0, 6.0], f"obs_{age_type}_stdev": [0.5]}
        )
        with pytest.raises(
            ValueError,
            match=rf"obs_{age_type} has 2 value\(s\) and obs_{age_type}_stdev has 1",
        ):
            check_measured_ages(params)

    @pytest.mark.parametrize("run_type", ["batch", "na"])
    def test_measured_ages_checked_before_models_run(
        self, monkeypatch, tmp_path, run_type
    ):
        # The models (and inversion drivers) are not run here
        config = cli_config(
            run_type,
            {"ero_type": 1, "ero_option1": [1.0, 5.0]},
            observations={"obs_ahe": [5.0, 6.0], "obs_ahe_stdev": [0.5]},
        )
        with pytest.raises(ValueError, match="obs_ahe has 2 value"):
            run_cli(monkeypatch, tmp_path, config)

    @pytest.mark.parametrize(
        "ero_type, start_option",
        [(3, "ero_option3"), (4, "ero_option4"), (5, "ero_option4")],
    )
    @pytest.mark.parametrize(
        "start_time, valid", [(0.5, True), (1.0, False), (2.0, False)]
    )
    def test_erosion_start_time(self, ero_type, start_option, start_time, valid):
        params = init_params(time=1.0, ero_type=ero_type, **{start_option: start_time})
        if valid:
            check_erosion_start_time(params)
        else:
            with pytest.raises(ValueError, match="must start before the end of the"):
                check_erosion_start_time(params)

    def test_batch_continues_after_late_erosion_start(
        self, monkeypatch, tmp_path, capsys
    ):
        # Erosion starts at the end of the model (1 Myr) in the second model only
        run_forward(
            monkeypatch,
            tmp_path,
            run_type="batch",
            ero_type=4,
            ero_option1=1.0,
            ero_option2=1.0,
            ero_option4=[0.5, 1.0],
            calc_ages=False,
            verbose=1,
        )
        output = capsys.readouterr().out
        assert "Model 2/2 (ero_option4=1.0): FAILED (Erosion for ero_type 4" in output
        assert "1 succeeded,    1 failed" in output

    @pytest.mark.parametrize("t_plots", [[5.0], [2.0, 3.0]])
    def test_plot_times_after_model_end(self, monkeypatch, tmp_path, t_plots):
        # No temperature profiles are plotted between the start and end of the model
        run_forward(
            monkeypatch,
            tmp_path,
            t_plots=t_plots,
            calc_ages=False,
            plot_results=True,
            save_plots=True,
            display_plots=False,
        )
        assert (tmp_path / "png" / "temperature_history.png").exists()

    def test_past_ages_without_ages(self, monkeypatch, tmp_path):
        with pytest.warns(RuntimeWarning, match="past ages file .* will not be"):
            run_forward(
                monkeypatch,
                tmp_path,
                calc_ages=False,
                past_age_increment=0.5,
                write_past_ages=True,
            )
        assert not (tmp_path / "csv" / "past_ages.csv").exists()


class TestPrepModel:
    """prep_model() runs the models using a copy of the parameters."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            # Single-value list and an AFT model setting changed by set_aft_model()
            {"ero_option1": [2.0], "madtrax_aft": True, "log_output": True},
            # Batch run, where the values for each model are set in turn
            {"run_type": "batch", "ero_option1": [1.0, 2.0]},
        ],
        ids=["forward", "batch"],
    )
    def test_params_not_changed(self, monkeypatch, tmp_path, kwargs):
        import copy

        monkeypatch.chdir(tmp_path)
        params = init_params(
            time=1.0, dt=20000.0, nx=21, plot_results=False, verbose=0, **kwargs
        )
        original = copy.deepcopy(params)
        prep_model(params)
        assert params == original

    def test_batch_run_twice(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        params = init_params(
            time=1.0,
            dt=20000.0,
            nx=21,
            plot_results=False,
            verbose=0,
            run_type="batch",
            ero_option1=[1.0, 2.0],
        )
        prep_model(params)
        prep_model(params)
        _, data = TestLogFile._read_log(tmp_path / "csv" / "tc1d_batch_log.csv")
        assert [row[0] for row in data] == ["M0001", "M0002", "M0003", "M0004"]


class TestInversionModelErrors:
    """Models that fail are rejected in inversions, but other errors (e.g.,
    problems in the code) stop the inversion."""

    @staticmethod
    def _log_likelihood(monkeypatch, error=None, names=None, x=None, **kwargs):
        """Returns the MCMC log likelihood for x, where the forward model raises
        error (if given) or returns a misfit of 2.0."""
        import tc1d.tc1d as tc1d_module

        def fake_run_model(params):
            if error is not None:
                raise error("test model failure")
            return 2.0

        monkeypatch.setattr(tc1d_module, "run_model", fake_run_model)
        monkeypatch.setattr(tc1d_module, "global_param_names", names or ["ero_option1"])
        params = init_params(verbose=0, **kwargs)
        params["ero_stages_template"] = kwargs.get("ero_stages")
        monkeypatch.setattr(tc1d_module, "global_params", params)
        return tc1d_module.log_likelihood(np.array(x or [1.0]))

    def test_mcmc_model(self, monkeypatch):
        assert self._log_likelihood(monkeypatch) == pytest.approx(-1.0)

    @pytest.mark.parametrize(
        "error", [ValueError, UnstableSolutionError, tcages.TcagesError]
    )
    def test_mcmc_failed_model_rejected(self, monkeypatch, error):
        assert self._log_likelihood(monkeypatch, error) == -np.inf

    @pytest.mark.parametrize("error", [RuntimeError, KeyError, TypeError])
    def test_mcmc_other_errors_not_caught(self, monkeypatch, error):
        with pytest.raises(error, match="test model failure"):
            self._log_likelihood(monkeypatch, error)

    # Linear erosion stage defined by thickness, where p2 must be within [-1, 1]
    STAGES = [
        {
            "type": "linear",
            "unit": "thickness",
            "duration_myr": 1.0,
            "p1": 2.0,
            "p2": [-3.0, 3.0],
        }
    ]

    @pytest.mark.parametrize("p2, rejected", [(0.5, False), (2.5, True)])
    def test_mcmc_invalid_erosion_stage(self, monkeypatch, p2, rejected):
        log_likelihood = self._log_likelihood(
            monkeypatch,
            names=["ero_stage01_p2"],
            x=[p2],
            time=1.0,
            ero_type=0,
            ero_stages=self.STAGES,
        )
        assert log_likelihood == (-np.inf if rejected else pytest.approx(-1.0))

    def test_na_invalid_erosion_stage(self, monkeypatch, tmp_path):
        """Samples with invalid erosion stage values are rejected without running
        the forward model, and the inversion continues."""
        samples = [[0.5], [2.5], [-0.5]]
        erosion_model = {"ero_type": 0, "ero_stages": self.STAGES}
        used = TestInversionLimits._na_values(
            monkeypatch, tmp_path, erosion_model, samples, ["ero_stage01_p2"]
        )
        np.testing.assert_allclose(used, [[0.5], [-0.5]])
        results = np.loadtxt(
            tmp_path / "csv" / "na_searcher_results.csv", delimiter=",", skiprows=1
        )
        np.testing.assert_allclose(results[:, -1], [1.0, 1.0e10, 1.0])


class TestElevationHistory:
    @staticmethod
    def _elevation_history(monkeypatch, tmp_path, **kwargs):
        """Runs a short forward model and returns the times and elevations in the
        elevation history plot."""
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")
        history = {}
        savefig = plt.savefig

        def capture_savefig(filename, *args, **kwargs):
            if "elev_hist" in str(filename):
                line = plt.gcf().axes[0].lines[0]
                history["times"] = line.get_xdata()
                history["elevations"] = line.get_ydata()
            savefig(filename, *args, **kwargs)

        monkeypatch.setattr(plt, "savefig", capture_savefig)
        run_forward(
            monkeypatch,
            tmp_path,
            calc_ages=False,
            plot_results=True,
            plot_elevation_history=True,
            save_plots=True,
            display_plots=False,
            **kwargs,
        )
        return history["times"], history["elevations"]

    @pytest.mark.parametrize(
        "plot_ma, expected",
        [(True, np.linspace(1.0, 0.0, 51)), (False, np.linspace(0.0, 1.0, 51))],
    )
    def test_times(self, monkeypatch, tmp_path, plot_ma, expected):
        """The elevation history should include the initial elevation and the
        elevation at the end of each time step (50 time steps of 20 kyr)."""
        times, _ = self._elevation_history(monkeypatch, tmp_path, plot_ma=plot_ma)
        np.testing.assert_allclose(times, expected, atol=1.0e-12)

    @pytest.mark.parametrize("removal_fraction", [0.0, 0.5])
    def test_initial_elevation(self, monkeypatch, tmp_path, removal_fraction):
        """The elevation at the start of the model (relative to the initial
        steady-state temperatures) is zero, unless mantle lithosphere is removed
        at the start of the model. The log file uses the same value."""
        _, elevations = self._elevation_history(
            monkeypatch,
            tmp_path,
            removal_fraction=removal_fraction,
            removal_start_time=0.0,
            log_output=True,
        )
        if removal_fraction > 0.0:
            # Uplift from replacing the removed mantle lithosphere with hotter
            # asthenosphere
            assert elevations[0] > 100.0
        else:
            assert elevations[0] == 0.0
        header, data = TestLogFile._read_log(tmp_path / "csv" / "tc1d_run_log.csv")
        initial = float(dict(zip(header, data[0]))["Initial surface elevation (km)"])
        assert initial == pytest.approx(elevations[0] / 1000.0, abs=1.0e-4)


class TestCalculateErosionRate:
    @pytest.mark.parametrize(
        "ero_type, ero_options",
        [(1, {"ero_option1": 2.0}), (6, {"ero_option1": 0.5, "ero_option3": 2.0})],
    )
    def test_ero_type_as_list(self, ero_type, ero_options):
        """ero_type can be given as a single-value list, as for ero_type 0."""
        x = np.linspace(0.0, 100.0e3, 11)
        rates = []
        for value in [ero_type, [ero_type]]:
            params = init_params(ero_type=value, **ero_options)
            vx_array, _, _, _ = calculate_erosion_rate(
                params,
                yr2sec(5000.0),
                myr2sec(10.0),
                myr2sec(5.0),
                x,
                np.zeros(len(x)),
                0.0,
                35.0e3,
                False,
                0.0,
            )
            rates.append(vx_array.copy())
        np.testing.assert_array_equal(rates[0], rates[1])
        assert rates[0][0] > 0.0
