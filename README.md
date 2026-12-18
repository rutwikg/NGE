# Neural Graph Elements: review code

Source code accompanying the manuscript *Neural Graph Elements: fast, generalizable
learned elements for computational mechanics*, provided for peer review only.

**This code is proprietary. See [LICENSE](LICENSE): it may be viewed and run solely to
evaluate the manuscript during its peer review. Any other use, copying or
redistribution is not permitted.**

## Contents

| Path | Manuscript section |
|---|---|
| `nge_shell/elements/s4.py` | Classical four-node shell element: frame, interpolation, membrane, bending, transverse shear and drilling (3.1.1, 3.1.2) |
| `nge_shell/elements/s4_layered.py` | Section integration, incompatible modes, element force and tangent (3.1.3) |
| `nge_shell/materials/j2_plane_stress.py` | Plane-stress J2 plasticity with Johnson-Cook hardening and rate dependence, return map (3.1.4) |
| `nge_shell/core/inelastic.py` | Classical inelastic shell model, incremental potential and state recovery (3.1.5) |
| `nge_shell/core/corot.py`, `core/strain.py` | Corotational large-deformation formulation and Hencky strain (3.1.6) |
| `nge_shell/core/nonlinear.py`, `core/linear.py` | Global Newton solver with load stepping and cutbacks (3.1.8) |
| `nge_shell/nge/kinematics.py` | Generalized strains of the neural element (3.2.3) |
| `nge_shell/nge/model.py` | Neural graph element: element graph, encoder, element energy, infimal-convolution point energy (3.2.1 to 3.2.4) |
| `nge_shell/nge/model_large.py` | Large-deformation neural element (3.2.5) |
| `nge_shell/nge/hybrid.py`, `nge/hybrid_large.py` | The neural element inside the solver: load step, closed-form tangent, state recovery (3.2.8) |
| `nge_shell/nge/data.py` | Generation of the element-level training data (3.2.6) |
| `nge_shell/nge/train.py` | Loss and optimization (3.2.7) |
| `nge_shell/mesh_tools.py` | Meshes of the training plates |

## Requirements

Python 3.11 with NumPy, SciPy, PyTorch (tested with 2.10), pypardiso and gmsh.

## Data and trained models

The training data, the trained neural graph elements and the input files of the
analyses are not part of this repository. They are available from the
corresponding author on reasonable request.
