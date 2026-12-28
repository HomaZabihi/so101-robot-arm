# SO-101 robot arm: kinematics and simulation

MECH522 final project: It has the kinematic model of the SO-101 arm, the checks, and a MuJoCo simulation where the gripper follows a line and a circle.

![Simulation](figures/sim_B.png)

## How to run

Python 3.12 or newer is needed. On Windows, in the VS Code terminal:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python simulation.py
```

`python simulation.py` opens the live 3D viewer. Run it from the terminal, not from Jupyter. All scripts must be run from this folder.

| File | What it does | Command |
| --- | --- | --- |
| `so101.py` | Forward and inverse kinematics, Jacobian, paths | imported by the others |
| `simulation.py` | Live simulation of the line and the circle | `python simulation.py` |
| | Only prints the errors, no window | `python simulation.py --test` |
| | Same motion without gravity compensation | `python simulation.py --no-gravity-comp` |
| `check_model.py` | Compares the model with MuJoCo at 10,000 random poses | `python check_model.py` |
| `kinematics.ipynb` | Symbolic derivation with SymPy | open in VS Code or Jupyter |
| `survey/mcdm.py` | Decision matrix and weight tests | `python survey/mcdm.py` |
| `make_figures.py`, `make_diagrams.py` | Figures of the report | `python make_figures.py` |
| `record_video.py` | Records the video, needs ffmpeg | `python record_video.py` |

`check_model.py` also compares the D-H table with Robotics Toolbox. This part needs `pip install roboticstoolbox-python`.

## Results

| Check | Largest difference |
| --- | --- |
| Forward kinematics against MuJoCo, 10,000 poses | 9.0e-6 mm |
| Inverse kinematics put back into forward kinematics | 2.6e-13 mm |
| Line in simulation, with gravity compensation | 0.26 mm |
| Circle in simulation, with gravity compensation | 0.27 mm |

The simulated servos have no backlash. A real arm will have a larger error, about 3 to 5 mm.

## Sources

The folder `model/` is the official SO-101 model from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache 2.0, license in the folder).

