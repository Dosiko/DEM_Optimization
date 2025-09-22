import csv
import json
from pathlib import Path
import numpy as np
import optuna
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(".log"),   # save logs to file
        logging.StreamHandler()        # print logs to console
    ]
)

BASE_DIR = Path(__file__).resolve().parent
GENERATED = BASE_DIR / "generated_data"
SIM_RESULTS_FILE = GENERATED / "simulation_results.json"

# Experimental data filename mapping
FILE_MAPPING = {
    5e5:    "7%_7-days_0.5Mpa_modded.csv",
    1e6:    "7%_7-days_1.0Mpa_modded.csv",
    1.5e6:  "7%_7-days_1.5Mpa_modded.csv"
}


def experimental(pressure: float) -> np.ndarray:
    if pressure not in FILE_MAPPING:
        raise ValueError(f"Invalid pressure value: {pressure}")
    
    file_name = BASE_DIR / FILE_MAPPING[pressure]

    # Read CSV and store as 2D array
    data = []
    with open(file_name, mode="r") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:     # skip empty rows
                continue
            data.append([float(x) for x in row])

    experimental_data = np.array(data, dtype=float)
    experimental_data[:, 1] /= 1000    # convert stress from kPa to MPa
    return experimental_data


def numerical(pressure: float) -> np.ndarray:
    """
    Retrieves numerical simulation data corresponding to a given pressure.

    Args:
        pressure (float): The desired pressure level (e.g., 5e5, 1e6, 1.5e6 Pa).

    Returns:
        np.ndarray: The numerical stress-strain data for the given pressure.

    Raises:
        optuna.exceptions.TrialPruned: If the simulation contains an error.
    """
    if not SIM_RESULTS_FILE.exists():
        raise optuna.exceptions.TrialPruned("simulation_results.json not present")
    
    try:
        data = json.loads(SIM_RESULTS_FILE.read_text())
    except Exception as e:
        raise optuna.exceptions.TrialPruned(f"Failed to read simulation results: {e}")
    
    if "error" in data:
        raise optuna.exceptions.TrialPruned(f"Simulation error: {data['error']}")
    
    key = f"{pressure/1e6:.1f}MPa"
    if key not in data:
        raise optuna.exceptions.TrialPruned(f"No numerical data for {key}")

    arr = np.array(data[key], dtype=float)
    return arr


def euclidean_distance(numerical_data, experimental_data):
    """
    Computes the normalized Euclidean distance between the peak stress points
    of numerical and experimental datasets.

    The function finds the maximum stress points in both datasets, normalizes
    them using the respective strain and stress ranges, and then calculates
    the Euclidean distance in the normalized space.

    Args:
        numerical_data (np.ndarray): A 2D NumPy array of shape (n, 2) where
                                     the first column represents strain and
                                     the second column represents stress.
        experimental_data (np.ndarray): A 2D NumPy array of shape (m, 2) where
                                        the first column represents strain and
                                        the second column represents stress.

    Returns:
        float: The Euclidean distance between the normalized peak stress points
               of numerical and experimental data.
    """
    idx_num = int(np.argmax(numerical_data[:, 1]))
    idx_exp = int(np.argmax(experimental_data[:, 1]))
    point_num = numerical_data[idx_num]
    point_exp = experimental_data[idx_exp]

    strain_range = max(numerical_data[:, 0].max(), experimental_data[:, 0].max()) - \
                   min(numerical_data[:, 0].min(), experimental_data[:, 0].min())

    stress_range = max(numerical_data[:, 1].max(), experimental_data[:, 1].max()) - \
                   min(numerical_data[:, 1].min(), experimental_data[:, 1].min())

    # Avoid division by zero
    strain_range = strain_range if strain_range != 0 else 1
    stress_range = stress_range if stress_range != 0 else 1

    # Normalize the coordinates
    sx_num = point_num[0] / strain_range
    sy_num = point_num[1] / stress_range
    sx_exp = point_exp[0] / strain_range
    sy_exp = point_exp[1] / stress_range

    return float(np.sqrt((sx_exp - sx_num) ** 2 + (sy_exp - sy_num) ** 2))


def format_param(param_name, value=None):
    """
    Formats a parameter name and value into LaTeX notation with units.

    Args:
        param_name (str): The parameter's key name.
        value (float or int, optional): The numerical value to format. Defaults to None.

    Returns:
        str: A LaTeX-formatted string.
    """
    # LaTeX expressions for parameter names
    latex_expressions = {
        "pb_ten": r"\overline{\sigma}_c",
        "pb_coh": r"\overline{c}",
        "pb_kn": r"\overline{k}_n",
        "pb_ks": r"\overline{k}_s",
        "pb_fa": r"\overline{\phi}",
        "pb_emod": r"\overline{E}",
        "fric": r"\mu",
        "damping": r"\zeta",
        "porosity": r"n",
        "bond_gap": r"R_{\text{bond}}",
        "pressure_build": r"N_{\text{pressure}}",
        "magnification": r"M_{\text{scale}}",
        "ln_kn": r"k_n",
        "ln_ks": r"k_s",
        "ln_emod": r"E",
    }

    latex_name = latex_expressions.get(param_name, param_name)

    if value is None:
        return f"${latex_name}$"

    units = {
        "pb_ten": "Pa",
        "pb_coh": "Pa",
        "pb_emod": "Pa",
        "ln_emod": "Pa",
        "pb_kn": "N/m",
        "pb_ks": "N/m",
        "ln_kn": "N/m",
        "ln_ks": "N/m",
        "pb_fa": "°",
    }

    if param_name == "pressure_build" or value == 0:
        formatted_value = f"{value:.0f}"
    elif param_name in {"pb_fa", "damping", "bond_gap", "magnification"}:
        formatted_value = f"{value:.1f}"
    elif param_name in {"porosity", "fric"}:
        formatted_value = f"{value:.2f}"
    else:
        formatted_value = f"{value:.3e}"

    unit = units.get(param_name, "")
    if unit:
        return f"${latex_name} = {formatted_value} \\text{{ {unit} }}$"
    else:
        return f"${latex_name} = {formatted_value}$"