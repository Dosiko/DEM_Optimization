import json
import os
import time
from pathlib import Path
import logging
from datetime import datetime
import tempfile
import numpy as np
import itasca as it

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
MODELS_DIR = BASE_DIR / "DEM_models"

# Create required folders if missing
GENERATED.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

POLL_INTERVAL = 3.0  # seconds
POLL_TIMEOUT = 600.0


def write_json_atomic(path: Path, data, indent: int = 4) -> None:
    """Write JSON to a temp file and atomically replace target to avoid partial reads by the simulation."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, indent=indent)
        temp_path = Path(tmp.name)
    temp_path.replace(path)


def get_numerical_data() -> np.ndarray:
    """Read the two history files produced by PFC3D and return Nx2 numpy array (strain, stress in MPa)."""
    stress_file = GENERATED / "stress_data.txt"
    strain_file = GENERATED / "strain_data.txt"

    # Skip 2 header lines
    with open(stress_file, "r") as f:
        stress_lines = f.readlines()[2:]
        stress = [float(line.split()[1]) / 1e6 for line in stress_lines]

    with open(strain_file, "r") as f:
        strain_lines = f.readlines()[2:]
        strain = [float(line.split()[1]) for line in strain_lines]

    return np.column_stack((strain, stress))


def wait_for_new_params(params_path: Path, timeout: float = 600.0, poll_interval: float = 3.0) -> None:
    """
    Poll for the parameters file to be updated after the call time.
    Raises TimeoutError if not found/updated within `timeout` seconds.
    """
    start = time.time()
    logging.info("Waiting for new parameters (poll every %ss)...", poll_interval)

    while True:
        if time.time() - start > timeout:
            raise TimeoutError("Timed out waiting for simulation results")
        
        if params_path.exists():
            mod_time = params_path.stat().st_mtime
            if (mod_time - start) > -10:   # if the file was updated in the last 10 seconds
                logging.info("Found new parameters")
                return

        time.sleep(poll_interval)


def main_loop():
    pressure_values = [0.1e6, 1.0e6, 5.0e6, 10.0e6]

    while True:
        try:
            wait_for_new_params(PARAMS_FILE, POLL_TIMEOUT, POLL_INTERVAL)
        except TimeoutError as e:
            logging.error("Timeout waiting for parameters: %s", e)
            break

        try:
            params = json.loads(PARAMS_FILE.read_text())
        except Exception as e:
            logging.exception("Failed to read params.json: %s", e)
            continue

        # extract parameters (with safe defaults if missing)
        emod = params.get("ln_emod")
        fric = params.get("fric", 0.3)
        porosity = params.get("porosity", 0.3)
        ln_kn = params.get("ln_kn")
        ln_ks = params.get("ln_ks")
        pb_ten = params.get("pb_ten")
        pb_coh = params.get("pb_coh")
        pb_kn = params.get("pb_kn")
        pb_ks = params.get("pb_ks")
        pb_fa = params.get("pb_fa")

        results = {}
        try:
            simulation_prep(
                emod, fric, porosity, ln_kn, ln_ks, pb_ten, pb_coh, pb_kn, pb_ks, pb_fa
            )

            for pressure in pressure_values:
                apply_pressure(pressure)
                simulation_start(pressure)

                numerical_data = get_numerical_data().tolist()
                results[f"{pressure/1e6:.1f}MPa"] = numerical_data

            write_json_atomic(SIM_RESULTS_FILE, results)
            logging.info("Wrote simulation results to %s", SIM_RESULTS_FILE)

        except Exception as e:
            logging.exception("Simulation error: %s", e)
            write_json_atomic(SIM_RESULTS_FILE, {"error": str(e)})



def simulation_prep(emod, fric, porosity, ln_kn, ln_ks, pb_ten, pb_coh, pb_kn, pb_ks, pb_fa):
    it.command("""
    model new
    model title 'Sleeved Triaxial Test of a Bonded Material'
    model random 42
    
    
    ;   -----   SEARCH PARAMETERS   -----   
    ; Parallel-Bond
    [_pb_ten = {pb_ten}]
    [_pb_coh = {pb_coh}]
    [_pb_kn = {pb_kn}]
    [_pb_ks = {pb_ks}]
    [_pb_fa = {pb_fa}]
    
    [_fric = {fric}]
    [_ln_kn = {ln_kn}]
    [_ln_ks = {ln_ks}]
    [_emod = {emod}]
    [_porosity = {porosity}]
    
    ;   -----   SPECIMEN DIMENSIONS   -----
    [diameter = 0.038]
    [rad = diameter/2.0]
    [height = 2.0*diameter]
    [rad2 = rad*1.3]
    
    ;   -----   ETC   -----   
    [magnification = 4.0]
    [damping = 0.7]
    [strain_rate = height*5.0e-6] ;   m/sec
    [bond_gap_ratio = 50]
    [dmin = 0.0005*magnification]
    [bond_gap = dmin/bond_gap_ratio]
    [kratio = 1.00]
    [density = 2600]
    [segments = 6]

    model domain extent [-rad2*1.1] [rad2*1.1] [-rad2*1.1] [rad2*1.1] [-height-0.1] [height+0.1] ...
                        condition destroy
    model largestrain on
    model mechanical timestep scale
    model gravity 9.81
    
    [halfLen = height/2.0]
    [freeRegion = height/2.0*0.8]
    [membrane_length = height+diameter]

    geometry edge create by-arc ...
        origin (0,0,[-membrane_length/2.0]) ...
        start ([rad*(-1)],0,[-membrane_length/2.0]) ...
        end (0,[rad*(-1)],[-membrane_length/2.0]) ...
        segments [segments]
    geometry edge create by-arc ...
        origin (0,0,[-membrane_length/2.0]) ...
        start (0,[rad*(-1)],[-membrane_length/2.0]) ...
        end ([rad],0,[-membrane_length/2.0]) ...
        segments [segments]
    geometry edge create by-arc ...
        origin (0,0,[-membrane_length/2.0]) ...
        start ([rad],0,[-membrane_length/2.0]) ...
        end (0,[rad],[-membrane_length/2.0]) ...
        segments [segments]
    geometry edge create by-arc ...
        origin (0,0,[-membrane_length/2.0]) ...
        start (0,[rad],[-membrane_length/2.0]) ...
        end ([rad*(-1)],0,[-membrane_length/2.0]) ...
        segments [segments]
    geometry generate from-edges extrude (0,0,[membrane_length]) segments [segments*2]

    structure shell import from-geometry 'Default' element-type dkt-cst
    structure node group 'middle' range position-z [-height/2.0] [height/2.0]
    structure node group 'top' range position-z [height/2.0] [membrane_length/2.0]
    structure node group 'bot' range position-z [-membrane_length/2.0] [-height/2.0]
    structure shell group 'middle' range position-z [-height/2.0] [height/2.0]
    structure shell property isotropic (1e8, 0.5) thick 1.0e-4 density 800

    model cycle 0

    fish define setLocalSystem
        loop foreach local s struct.node.list()
            local p = struct.node.pos(s)
            local nid = struct.node.id.component(s)
            local mvec = vector(0,0,comp.z(p))
            zdir = math.unit(p-mvec)
            ydir = vector(0,0,1)
            command
                structure node system-local z [zdir] y [ydir] ...
                    range component-id [nid]
            endcommand
        endloop
        command
            structure node fix system-local
        endcommand
    end
    @setLocalSystem
    structure damp local
    structure node fix velocity rotation

    [wall_thickness = diameter/2.0]
    wall-structure create
    wall generate  name 'platenTop' cylinder  ...
        axis 0 0 1                              ...
        base 0 0 [halfLen]                      ...
        height [wall_thickness]                 ...
        radius [rad]                            ...
        resolution 0.27                         ...
        one-wall

    wall generate name 'platenBottom' cylinder   ...
        axis 0 0 -1                              ...
        base 0 0 [-halfLen]                      ...
        height [wall_thickness]                  ...
        radius [rad]                             ...
        resolution 0.27                          ...
        one-wall
    
    wall resolution full
    wall attribute cutoff-angle 20

    fish define granulometry
        global exptab = table.create('experimental')
        table(exptab,0.00030*magnification) = 0.002
        table(exptab,0.00060*magnification) = 0.0182
        table(exptab,0.00118*magnification) = 0.9865
        table(exptab,0.00260*magnification) = 0.9998
        table(exptab,0.00475*magnification) = 1
    end
    @granulometry

    contact cmat default model linear property kn 1e10
    
    contact cmat default type ball-ball model linearpbond ...
                                        property kn 1e10

    ball distribute box [-rad] [rad] [-rad] [rad] [-halfLen] [halfLen] ...
        porosity [_porosity] ...
        number-bins 5                                                ... 
        bin 1                                                         ...
            radius [0.5*dmin] [0.5*table.x(exptab,1)]                 ...
            volume-fraction [table.y(exptab,1)]                       ...
        bin 2                                                         ...
            radius [0.5*table.x(exptab,1)] [0.5*table.x(exptab,2)]    ...
            volume-fraction [table.y(exptab,2)-table.y(exptab,1)]     ...
        bin 3                                                         ...
            radius [0.5*table.x(exptab,2)] [0.5*table.x(exptab,3)]    ...
            volume-fraction [table.y(exptab,3)-table.y(exptab,2)]     ...
        bin 4                                                         ...
            radius [0.5*table.x(exptab,3)] [0.5*table.x(exptab,4)]    ...
            volume-fraction [table.y(exptab,4)-table.y(exptab,3)]     ...
        bin 5                                                         ...
            radius [0.5*table.x(exptab,4)] [0.5*table.x(exptab,5)]    ...
            volume-fraction [table.y(exptab,5)-table.y(exptab,4)]     ...
        range cylinder end-1 (0,0,[-halfLen]) end-2 (0,0,[height]) ...
              radius [rad*0.95] 
    ball attribute density [density] damp [damping]
    
    measure create id 1 radius [rad2] ...
                        bins 100 [dmin/2.0] [table.x(exptab,5)]
    measure dump id 1 table 'numerical'

    contact cmat default ...
        model linearpbond ...
            method ...
                deformability emod [_emod] kratio [kratio]
    model cycle 1000 calm 10

    contact cmat default ...
        model linearpbond ...
            method ...
                deformability emod [_emod] kratio [kratio]
    contact property fric [_fric]
    model solve calm 1000 ratio-average 1e-7 clock 10

    contact method bond range contact type 'ball-ball'
    contact property ...
                lin_mode 1 ...
                lin_force 0 0 0 ...
                pb_ten [_pb_ten] ...
                pb_coh [_pb_coh] ...
                pb_kn [_pb_kn] ...
                pb_ks [_pb_ks] ...
                pb_fa [_pb_fa]
    
    fish define linear_parameters
        if _ln_kn > 1
            command
                contact property kn [_ln_kn]
            endcommand
        endif
        
        if _ln_ks > 1
            command
                contact property ks [_ln_ks]
            endcommand
        endif
    end
    @linear_parameters
    
    model calm
    ball fix velocity spin
    model cycle 2
    ball free velocity spin

    structure node free velocity rotation range group 'middle'
    structure node free velocity-z range group 'top'
    structure node free velocity-z range group 'bot'
    
    [platenTop = wall.find('platenTop')]
    [platenBottom = wall.find('platenBottom')]
    [failureStress = 0]
    [currentStress = 0]
    [failureStrain = 0]
    [area = math.pi()*rad^2.0]
    [platenTopLoc = comp.z(wall.pos(platenTop))]
    [platenBottomLoc = comp.z(wall.pos(platenBottom))]
    
    model save 'DEM_models/beforeApplication'
    """.format(
        emod=emod,
        fric=fric,
        porosity=porosity,
        ln_kn=ln_kn,
        ln_ks=ln_ks,
        pb_ten=pb_ten,
        pb_coh=pb_coh,
        pb_kn=pb_kn,
        pb_ks=pb_ks,
        pb_fa=pb_fa
    ))
    
    
def apply_pressure(pressure):
    model_name = MODELS_DIR / f'{int(pressure/1e3)}_kPa'
    it.command("""
    model restore 'DEM_models/beforeApplication'

    fish define apply_pressure(begin,ending,increment)
        pressure = -begin
        ending = -ending
        increment = -increment
        
        loop while (math.abs(pressure) < math.abs(ending))
            pressure = pressure + increment
            command
                ; Apply the confining stress
                structure shell apply [pressure] range group 'middle'
                ; Apply the same confining stress on the platens
                wall servo force (0,0,[pressure*area]) activate true ...
                     range name 'platenTop'
                wall servo force (0,0,[-pressure*area]) activate true ...
                     range name 'platenBottom'
                model cycle 200
                model calm
            endcommand
        endloop
        
        command
            model cycle 1000
            wall servo activate false
            wall attribute velocity (0,0,0) range name 'platenTop'
            wall attribute velocity (0,0,0) range name 'platenBottom'
        endcommand
    end
    
    @apply_pressure(0, {pressure}, [{pressure}/10])
    model save [string({model_name})]
    """.format(
        model_name=model_name,
        pressure=pressure
    ))


def simulation_start(pressure):
    # Clean results file
    for filename in [
        GENERATED / "stress_data.txt",
        GENERATED / "strain_data.txt"
    ]:
        with open(filename, 'w') as file:
            pass
    
    model_name = MODELS_DIR / f'{int(pressure/1e3)}_kPa'
    
    it.command("""
    model restore [string({})]
    """.format(model_name))
    
    it.command("""
    fish define halt
        halt = 0
        
        if strain > 20
            halt = 1
        endif
    end
       
    fish define stress
        local topForce = math.abs(comp.z(wall.force.contact(platenTop))) 
        local botForce = math.abs(comp.z(wall.force.contact(platenBottom)))
        
        currentStress = (topForce + botForce) ...
                        /(2.0 * area) - {pressure}
        stress = currentStress
        
        strain = (height - (comp.z(wall.pos(platenTop)) - ...
                comp.z(wall.pos(platenBottom)) - ...
                wall_thickness))/height * 100
        
        if failureStress <= currentStress
            failureStress = currentStress
            failureStrain = strain
        endif
    end

    wall attribute velocity-z [-strain_rate] range name 'platenTop'
    structure node initialize velocity-z [-strain_rate] range group 'top'
    wall attribute velocity-z [strain_rate] range name 'platenBottom'
    structure node initialize velocity-z [strain_rate] range group 'bot'
    
    ball attribute displacement (0,0,0)
    structure node initialize displacement (0,0,0)
    fish history @stress
    fish history @strain

    model solve fish-halt halt clock 20
    model save [string({model_name})]
    [io.out(string(failureStress) + 'Pa ')]
    [io.out('at' + string(failureStrain) + '% strain')]
    history export 1 file 'generated_data/stress_data.txt'
    history export 2 file 'generated_data/strain_data.txt'
    """.format(pressure=pressure, model_name=model_name))
    

if __name__ == "__main__":
    main_loop()