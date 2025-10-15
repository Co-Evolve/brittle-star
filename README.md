# Decentralized neural dynamics and sensory constraints shape brittle star locomotion

<h1>
  <a href="#"><img alt="overview" src="https://github.com/Co-Evolve/brittle-star-dashboard-assets.github.io/blob/main/assets/overview.png?raw=true" width="100%"/></a>
</h1>

**Abstract:** Brittle stars move with remarkable whole-body coordination despite lacking a central brain. With five
identical arms radiating from a central disk, they predominantly adopt a bilaterally symmetrical _rowing_ gait: oe
arm leads, two neighboring arms row in synchrony, and the remaining arms trail. This raises a puzzle: how does a
brainless nervous system generate coherent whole-body gaits, and why does it favor rowing? To address this, this work
introduces an _in silico_ framework combining (1) a 3D model of brittle star morphology in a physics simulator, (2) an
artificial neural network architecture that mirrors the decentralized arm-level ganglia which interconnect through
the nerve ring, and (3) reinforcement learning to optimize controllers for locomotion. Analysis of optimized controllers
shows that ganglia behave as distributed oscillators whose coupling through the nerve ring yields synchronization,
analogous to central pattern generators. Gait analysis reveals that rowing emerges as the strategy most compatible with
the arms’ dual role as effectors and sensors. Taken together, these results provide a mechanistic view on how
decentralized neural dynamics and sensory constraints shape brittle star locomotion. The presented framework offers an
open-ended testbed for hypotheses inaccessible _in vivo_, and more broadly, for exploring decentralized control
in embodied agents.

Project web page and interactive results dashboard: https://airo.ugent.be/projects/brittle-star

Researchers who want to use the brittle star environment for their own experiments, are encouraged to use the
implementation
available under the [Bio-inspired Robotics Testbed](https://github.com/Co-Evolve/brt).

## Repository structure

* `brittle_star/reinforcement_learning`: contains the recurrent implementation of PPO, and the implementation of the
  bio-inspired decentralized neural network controller.
* `brittle_star/environment`: contains the implementation of the brittle star simulation environment in MuJoCo-XLA (
  MJX).
* `brittle_star/configs`: contains the two configuration files used for running optimizations under the two distinct
  environmental conditions.
* `brittle_star/analysis`: contains the code used for analysing the neural dynamics and gait kinematics.

## Installation

Create the [anaconda](https://www.anaconda.com/) environment using:

`conda env create -f environment.yml`

## Reproducing the experiments

The optimisations can be reproduced using the following command:

```bash
# navigate to the project root
conda activate brittle-star
python -m brittle_star.main_rl --config-path {config path}
```

Replace `{config path}` with one of the configuration files present in `brittle_star/configs`.

## Citation

TBA