import json
import time
from datetime import datetime
from pathlib import Path
import logging
import tempfile
import numpy as np
import matplotlib.pyplot as plt
import optuna

from my_functions import numerical, experimental, euclidean_distance, format_param

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(".log"),   # save logs to file
        logging.StreamHandler()        # print logs to console
    ]
)

# File paths
BASE_DIR = Path(__file__).resolve().parent
GENERATED = BASE_DIR / "generated_data"
PARAMS_FILE = GENERATED / "params.json"
SIM_RESULTS_FILE = GENERATED / "simulation_results.json"
PLOTS_DIR = BASE_DIR / "plots"

# Create required folders if missing
GENERATED.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)

PRESSURE_VALUES = [1.0e6]
POLL_INTERVAL = 10.0        # seconds between checks for simulation output
POLL_TIMEOUT = 3600.0      # seconds total to wait before giving up (1 hour)


def objective(trial: optuna.trial.Trial):
    """
    Optuna objective. Writes parameters to PARAMS_FILE and waits for simulation_result to be
    produced by the external simulation process. Returns a scalar deviation (lower is better).
    """
    # Suggest parameters by Optuna
    emod = trial.suggest_float("ln_emod", 1.0e7, 5.0e9, log=True)
    fric = trial.suggest_float("fric", 0.25, 1.0)
    porosity = trial.suggest_float("porosity", 0.3, 0.4)
    ln_kn = trial.suggest_float("ln_kn", 1.0e5, 5.0e6, log=True)
    ln_kratio = trial.suggest_float("ln_kratio", 0.1, 10.0, log=True)
    pb_ten = trial.suggest_float("pb_ten", 1.0e3, 1.0e8, log=True)
    pb_coh = trial.suggest_float("pb_coh", 1.0e4, 1.0e8, log=True)
    pb_kn = trial.suggest_float("pb_kn", 1.0e5, 1.0e8, log=True)
    pb_kratio = trial.suggest_float("pb_kratio", 0.1, 10.0, log=True)
    pb_fa = trial.suggest_float("pb_fa", 25.0, 45.0)

    params = {
        "ln_emod": emod,
        "fric": fric,
        "porosity": porosity,
        "ln_kn": ln_kn,
        "ln_ks": ln_kn / ln_kratio,
        "pb_ten": pb_ten,
        "pb_coh": pb_coh,
        "pb_kn": pb_kn,
        "pb_ks": pb_kn / pb_kratio,
        "pb_fa": pb_fa
    }

    # Write params atomically
    write_json_atomic(PARAMS_FILE, params)
    logging.info("Wrote params for trial %s", trial.number)

    # Wait for simulation to produce a fresh SIM_RESULTS_FILE
    try:
        wait_for_simulation(SIM_RESULTS_FILE, timeout=POLL_TIMEOUT, poll_interval=POLL_INTERVAL)
    except TimeoutError as e:
        logging.error("Timeout waiting for simulation output: %s", e)
        raise optuna.exceptions.TrialPruned("Simulation timeout or failure")

    # Read results and compute deviations (objective function)
    deviations = []
    for pressure in PRESSURE_VALUES:
        try:
            dev = deviation_calc(pressure)
            deviations.append(dev)
        except optuna.exceptions.TrialPruned:
            raise
        except Exception as e:
            logging.exception("Error while calculating deviation for pressure %s: %s", pressure, e)
            raise optuna.exceptions.TrialPruned(f"Error during deviation calculation: {e}")

    logging.info("Trial %s deviation: %s", trial.number, deviations)
    return deviations


def wait_for_simulation(result_path: Path, timeout: float = 3600.0, poll_interval: float = 10.0) -> None:
    """
    Poll for the result_path file to be updated after the call time.
    Raises TimeoutError if not found/updated within `timeout` seconds.
    """
    start = time.time()
    logging.info("Waiting for simulation results (poll every %ss, timeout %ss)...", poll_interval, timeout)

    while True:
        if time.time() - start > timeout:
            raise TimeoutError("Timed out waiting for simulation results")

        if result_path.exists():
            mod_time = result_path.stat().st_mtime
            if (mod_time - start) > -10:   # if the file was updated in the last 10 seconds
                time.sleep(min(poll_interval, 1.0))    # short sleep to check file stability
                if result_path.stat().st_mtime == mod_time:
                    logging.info("Found stable simulation results at %s", result_path)
                    return

        time.sleep(poll_interval)


def deviation_calc(pressure: float) -> float:
    """
    Compute deviation for one pressure level, plot results and return scalar deviation.
    """
    experimental_data = experimental(pressure)
    numerical_data = numerical(pressure)

    # Align numerical strain baseline
    numerical_data = numerical_data.copy()
    numerical_data[:, 0] = numerical_data[:, 0] - numerical_data[0, 0]

    # Interpolate experimental stresses onto numerical strain grid
    interpolated_stress = np.interp(
        numerical_data[:, 0],
        experimental_data[:, 0],
        experimental_data[:, 1]
    )
    experimental_data = np.column_stack((numerical_data[:, 0], interpolated_stress))

    # 2 error metrics
    error1 = euclidean_distance(numerical_data, experimental_data)
    error2 = float(np.sqrt(np.mean((numerical_data - experimental_data) ** 2)))

    # Weights
    weight1 = 300.0
    weight2 = 100.0
    deviation = weight1 * error1 + weight2 * error2

    plot_results(experimental_data, numerical_data, deviation, pressure)

    return float(deviation)


def plot_results(experimental_data: np.ndarray, numerical_data: np.ndarray, deviation: float, pressure: float) -> None:
    # Load last used params if available
    params = {}
    if PARAMS_FILE.exists():
        try:
            params = json.loads(PARAMS_FILE.read_text())
        except Exception:
            logging.exception("Failed to read params file for plotting")

    # Generate LaTeX-formatted parameter text for the side box
    formatted_params = {k: format_param(k, v) for k, v in params.items()}
    param_text = "\n".join(formatted_params.values())

    plt.figure(figsize=(8, 6))
    plt.subplots_adjust(right=0.75)
    plt.plot(experimental_data[:, 0], experimental_data[:, 1], label='Experimental')
    plt.plot(numerical_data[:, 0], numerical_data[:, 1], label='Numerical')
    plt.xlabel("Strain (%)")
    plt.ylabel("Stress (MPa)")
    plt.title(f"Deviation: {deviation:.3f} — Pressure: {pressure/1e6:.1f} MPa")
    plt.legend(loc="best")
    plt.gcf().text(0.77, 0.5, param_text, fontsize=10, verticalalignment="center", bbox=dict(facecolor="white"))

    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    filename = PLOTS_DIR / f"{timestamp}___pressure-{pressure/1e6:.1f}MPa.png"
    plt.savefig(filename)
    print("Plot saved")
    plt.close()
    logging.info("Saved plot: %s", filename)


def write_json_atomic(path: Path, data, indent: int = 4) -> None:
    """Write JSON to a temp file and atomically replace target to avoid partial reads by the simulation."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, indent=indent)
        temp_path = Path(tmp.name)
    temp_path.replace(path)


if __name__ == "__main__":
    # Optuna study
    storage = "sqlite:///optuna_results/optuna_progress.db"
    Path("optuna_results").mkdir(exist_ok=True)

    study = optuna.create_study(
        direction="minimize",
        study_name="DEM_characterization",
        storage=storage,
        load_if_exists=True
    )
    study.optimize(objective, n_trials=200)

    logging.info("Best parameters: %s", study.best_params)
    logging.info("Best value: %s", study.best_value)