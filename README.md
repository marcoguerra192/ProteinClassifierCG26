# Replicability Repository

Code for the Graphics Replicability Stamp Initiative associated with the paper
'Topological descriptors for learning-based, rotation-invariant protein surface classification', 
Computers & Graphics, 2026.

## Contents

The `reproduce_table1.py` script regenerates Table 1 in the manuscript (descriptor ablation on SHREC25) as a CSV, and Figure 3 (training curves) as a png. <br>
The standard installation (run with no arguments) installs torch **without GPU** support, as per point 8 in the guidelines that suggest maintaining hardware independence. This can be overridden with an argument to the installation script (see below). <br>
The script automatically checks whether GPU-torch is available and uses it if possible, otherwise it defaults to the CPU. In the paper, each configuration is run over 10 seeds, and this is the default behaviour here; notice that if no GPU is available this can take time. You can reduce the number of seeds by an argument to the reproduction script (see below). 


## Requirements

- Linux (I tested this on Ubuntu 22.04 as an empty docker container)
- Python 3.10+
- At least 2 GB disk, no GPU required but can be used if a GPU-built torch is available

## Installation
There are two ways to set up the environment. Both produce the same result; the first needs only Python, the second needs [uv](https://docs.astral.sh/uv/).

#### Bash

CPU installation, hardware independent (slower):

    ./install.sh

GPU installation, CUDA 12.1 build (faster):
    
    ./install.sh --gpu

**In both cases** activate the virtual environment: 

    source venv/bin/activate

#### uv
`uv sync` reads `pyproject.toml` and the committed `uv.lock`:

    uv sync

This installs the CPU build of PyTorch.

## Reproducing the main result

    python reproduce_table1.py

Saves Table 1 as a csv and Fig. 3 as a png. It defaults to 10 seeds per configuration, as in the paper.

If you need to speed up computations, you can change the number of seeds. This will result in larger deviations. 

    python reproduce_table1.py --seeds 4

Anyways, you cannot use fewer than 3 seeds. 
Outputs are written to `results/`.

With uv you can skip activation and run directly:

    uv run python reproduce_table1.py

## Data

We include the preprocessed descriptor matrices used for training in `data/descriptors/`. The raw SHREC25 and SHREC21 datasets are public and are not included here; they can be downloaded at https://shrec2025.drugdesign.fr/ and https://github.com/rea1991/SHREC2021 .


## Trained models

We do not include any pre-trained model, as our results are means and standard deviations over several training runs, so no individual model is representative. 


## License

The software is licensed under GPL-3. That is because it relies on gudhi packages that rely on CGAL, which is licensed with this share-alike version. 

## Citation

10.1016/j.cag.2026.104688