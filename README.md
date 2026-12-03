# Machine Learning-Enhanced Qubit State Discrimination for Superconducting Quantum Processors

[![Institution](https://img.shields.io/badge/TUM-Master's%20Thesis-0065BD)](https://www.tum.de/)
[![Domain](https://img.shields.io/badge/Domain-Quantum%20Computing%20%26%20ML-blueviolet)](#overview)
[![Framework](https://img.shields.io/badge/Physics-QuTiP%20%26%20cQED-teal)](#core-pillars)

Code, notebooks, and thesis documentation for **Machine Learning-Enhanced Qubit State Discrimination for Superconducting Quantum Processors**, submitted at the **Technical University of Munich (TUM)**, School of Natural Sciences (Physics), on **15.09.2026**.

**Research Impact:** The research conducted as part of this Master's thesis contributed to **three scientific publications**: one paper presented at an at an A* conference and two additional preprints, both of which have also been submitted to top-tier research venues.

1. **MCMit: Mid-Circuit Measurement Error Mitigation**  
   Emmanouil Giortamis, Felix Gust, Aleksandra Świerkowska, **Sandra Stankovic**, Innocenzo Fulginiti, Yanbin Chen, Xiaorang Guo, Benjamin Lienhard, Martin Schulz, Pramod Bhatotia. Presented at the *59th IEEE/ACM International Symposium on Microarchitecture (MICRO 2026)*.  
   [arXiv:2604.25863](https://arxiv.org/abs/2604.25863)

2. **Oraqle: An Empirical Analysis of Qubit Readout and Discriminators in Quantum Error Correction**  
   Emmanouil Giortamis, Aleksandra Świerkowska, **Sandra Stankovic**, Felix Gust, Benjamin Lienhard, Pramod Bhatotia. *arXiv preprint*, 2026. 
   [arXiv:2608.01939](https://arxiv.org/abs/2608.01939)

3. **Scalable Parameter Estimation of Open Quantum Systems Using Encoder-Decoder Architectures**  
   **Sandra Stankovic**, Shahram Dehdashti, Alonso Viladomat, Janis Nötzel, Jeanette Lorenz, Pramod Bhatotia. *arXiv preprint*, 2026.
   [arXiv:2612.03352](https://arxiv.org/abs/2612.03352)

---

## Overview

Scaling superconducting quantum processors from NISQ devices to fault-tolerant architectures requires readout and control systems that achieve high fidelity under strict real-time latency, memory, and power constraints.

This repository explores a **physics-informed and hardware-aware machine learning framework** that uses time-domain measurement trajectories as a common information source across three interconnected tasks.

1. **Physics-Informed System Characterization (Simulated Data):** Inferring coherent interaction and open-system decoherence/noise parameters from simulated partial time-domain dynamical trajectories using a physics-constrained sequence encoder-decoder and latent-space neighborhood refinement.
2. **Multiplexed Qubit Readout Discrimination (Experimental Data):** Combining deterministic digital signal processing (calibration-driven frequency extraction, digital downconversion, sparse linear-phase FIR filtering, and decimation) with compact 1D convolutional networks on experimental 5-qubit frequency-multiplexed heterodyne readout traces from [Phys. Rev. Applied 17, 014024 (2022)](https://journals.aps.org/prapplied/abstract/10.1103/PhysRevApplied.17.014024).
3. **Soft Information for Quantum Error Correction (Simulated Data):** Extracting probabilistic soft information / log-likelihood ratios (LLRs) from simulated measurement records via CNN–RNN front-ends to dynamically weight graph-based decoding (MWPM) in surface codes.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `Sandra Stankovic - Master Thesis.pdf` | Full Master's thesis manuscript (TUM, Sept 2026) |
| `qutip_pinn.ipynb` | Open-quantum-system simulation (Lindblad dynamics / QuTiP) and physics-informed parameter estimation experiments (Part 1) |
| `extract_data.py` | Data extraction, preprocessing, and formatting utilities for measurement trajectories |
| `cnn_model.py` | Convolutional neural network architectures for time-series / readout discrimination (Part 2) |
| `alternative_model.py` | Alternative model architectures and comparative baselines (Part 2) |
| `quantize_model.py` | Model quantization / hardware-efficiency utilities for resource-constrained inference (Part 2) |
| `qec_decoding.py` | Quantum error correction (QEC) decoding experiments and soft-information integration (Part 3) |
| `README.md` | Project overview and documentation[cite: 3, 4, 62, 73, 106, 109, 119, 121, 128, 136] |
