# SKYBRIDGE: Cross-Platform UAV and Aircraft Simulation-to-Reality Verification Environment

[![CI](https://github.com/Sm-bello/SKYBRIDGE/actions/workflows/ci.yml/badge.svg)](https://github.com/Sm-bello/SKYBRIDGE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Architecture informed by ASTM F3269-21](https://img.shields.io/badge/Safety-Architecture%20Informed-lightgray.svg)](https://www.astm.org/)
[![Provenance: W3C PROV--O](https://img.shields.io/badge/Provenance-W3C%20PROV--O-orange.svg)](https://www.w3.org/TR/prov-o/)

**Author:** Mohammed Bello Sani — Founder & CEO, PHI Lab, Nigeria — https://smbello.vercel.app

**SKYBRIDGE** is a verification testbed that unifies heterogeneous simulation assets—ranging from general aviation fixed-wing aircraft to multirotor UAVs and component-level hydromechanical assemblies—under a single, time-synchronized experimental harness.

---

## ✈️ Supported Fleet & Simulation Assets

| Simulation Asset | Vehicle Category | Aerodynamic & Mechanical Characteristics | Research Target |
| :--- | :--- | :--- | :--- |
| **Cessna 172P Skyhawk** | General Aviation (High-Wing) | High dihedral stability, elevated CG relative to center of lift | Baseline fixed-wing dynamics, digital twin training |
| **Piper PA-28-161 Warrior** | General Aviation (Low-Wing) | All-moving stabilator, distinct roll-yaw coupling ($C_{l\beta}$), ground effect | Cross-aircraft model generalization, zero-shot transfer |
| **Cessna 180 Skywagon** | General Aviation (Taildragger) | Conventional gear, aft ground CG, high gyroscopic P-factor on takeoff roll | Directional ground instability, cross-platform landing PHM |
| **Civilian Multirotor UAV** | Electric Multirotor (Quad-X) | 6-DoF rotor aerodynamics, differential thrust attitude control | Electric propulsion health, battery-motor thermal degradation |
| **Fixed-Wing UAV (Aerosonde)** | Tactical Small UAV | Low Reynolds number regime ($Re \sim 10^5$), high aspect ratio | Airframe structural monitoring, in-flight icing detection |
| **Oleo-Pneumatic Landing Gear** | Subsystem Component Model | Polytropic gas spring, turbulent orifice damping, dynamic seal friction | Component-level PHM, gas leakage detection, impact physics |

---

## 🔬 Core Capabilities

### 1. Physics-Constrained Domain-Shift Evaluation Engine
Evaluates machine learning flight controllers and predictive digital twins across disparate airframes **without quietly retraining on test data**.
- **1-Wasserstein Trajectory Distance ($\mathcal{W}_1$)** & **Maximum Mean Discrepancy (MMD)** over dynamic state manifolds.
- **Generalization Transfer Gap** ($\Delta_{\text{transfer}}$) and normalized **Transferability Score**.
- **Aerodynamic discrepancy breakdown**: Compares stability derivative values between source and target aircraft configurations (table lookup; not causal attribution).

### 2. Multi-Physics Prognostics & Health Management (PHM)
- **Electric Powertrain Aging**: 2nd-order Thévenin Battery Equivalent Circuit Model (ECM) coupled with Arrhenius aging ($R_{\text{int}}$ rise, $SoC$ drift) and BLDC motor winding degradation ($\Delta R_w$, thermal demagnetization).
- **Aerodynamic Surface Degradation**: In-flight ice accretion dynamically altering $C_{L,\text{max}}$ and drag rise $\Delta C_{D0}$.
- **Hydromechanical Landing Gear**: Oleo-pneumatic shock strut nitrogen gas leakage and hydraulic orifice seal erosion.

### 3. Aerospace Safety & Runtime Assurance (RTA)
- **Simplex runtime-assurance arbiter**: Continuously evaluates experimental learning-enabled components (LEC). If flight envelope boundaries are approached, control is transferred to a baseline fallback controller.
- **Control Barrier Function (CBF)**: Closed-form barrier projection for angle-of-attack limits (not a QP solver; not yet wired into the campaign loop).
- **Flight Envelope Protection**: Stall margin ($\alpha \le \alpha_{\text{stall}} - 2^\circ$), structural load factors ($-1.52g \le n_z \le +3.8g$), and $V_{\text{NE}}$ airspeed limits.

### 4. Cryptographic Data Provenance & Reproducibility
- **W3C PROV-O** JSON-LD provenance graphs.
- **SHA-256 State Hashing**: SHA-256 hash of selected telemetry fields per simulation frame (timestamp, altitude, TAS, roll, pitch).

### 5. High-Throughput Standardized Telemetry Bus
- Zero-copy streaming and storage in **Apache Parquet** columnar format.
- In-memory ring buffer with pub/sub callback distribution.

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/Sm-bello/SKYBRIDGE.git
cd SKYBRIDGE

# Install using uv (recommended)
uv venv .venv
uv pip install -e ".[dev]"

# Or using pip
pip install -e ".[dev]"
```

### Running the Cross-Platform Verification Benchmark

```bash
python examples/cross_platform_benchmark.py
```

### Running the Test Suite

```bash
pytest -v
```

---

## 📊 Benchmark Output Example

```text
================================================================================
 SKYBRIDGE: Cross-Platform UAV & Aircraft Verification Environment
================================================================================

[1/3] Executing Cross-Platform Evaluation (C172P vs PA-28)...

--- Domain-Shift Evaluation Results ---
 Source Asset:                  c172p
 Target Asset (Zero-Shot):      pa28
 1-Wasserstein Trajectory Dist: 0.0943
 Maximum Mean Discrepancy (MMD):0.1135
 Source Tracking RMSE:          0.1310
 Target Tracking RMSE:          0.1312
 Generalization Gap:            +0.0002
 Transferability Score:         0.9998 / 1.0000

 Aerodynamic Discrepancy Breakdown:
   - CL_alpha    : 4.8% discrepancy
   - Cm_alpha    : 18.0% discrepancy
   - Cm_de       : 13.3% discrepancy
   - Cl_beta     : 27.0% discrepancy
   - Cl_p        : 4.3% discrepancy
   - Cl_da       : 4.8% discrepancy
   - Cn_beta     : 10.8% discrepancy
   - Cn_dr       : 10.8% discrepancy
 Primary Failure Drivers:       Cl_beta, Cm_alpha, Cm_de

[2/3] Simulating Multirotor Battery ECM Aging & Motor Fault...
 Final Battery SoC:            99.33%
 Final Battery Voltage:        15.72 V
 Final Battery Temperature:    25.0 °C
 Final Motor 1 Health:         0.65

[3/3] Simulating Oleo-Pneumatic Strut Touchdown PHM (Gas Leak)...
 Strut Gas Health Index:       0.60
 Peak Touchdown Load Factor:   3.09 g
 Max Shock Strut Compression:  25.0 cm (Limit: 25.0 cm)

--- Cryptographic Provenance Export (W3C PROV-O) ---
 C172 Flight Hash (SHA-256):    758150fe5c50bd8845889fb0e1967dfc00aca3e7e655bfb82352760fc8fd0d39
 PA28 Flight Hash (SHA-256):    22eda97040f3f62bea01c14b662b6ea7fc879d326b9ba97b855cd5ecd2b6bb20
 W3C PROV-O JSON-LD saved to:   data/experiments_output/provenance_c172.jsonld
 Parquet telemetry saved to:    data/experiments_output
```

---

## 🛠️ Repository Architecture

```text
SKYBRIDGE/
├── src/skybridge/
│   ├── core/                  # Immutable telemetry schema, Parquet bus, mathematical types
│   ├── simulators/            # Fixed-wing (C172, PA28, C180), Multirotor UAV, Oleo Strut
│   ├── environment/           # ISA non-standard atmosphere, Dryden turbulence, 1-cosine gusts
│   ├── sensors/               # Sensor uncertainty engine (noise, bias drift, latency, dropout)
│   ├── faults/                # Controlled degradation and scheduled fault injector
│   ├── safety/                # Simplex Runtime Assurance Arbiter, Envelope Monitor, Barrier Functions
│   ├── evaluation/            # Domain-shift engine (Wasserstein, MMD), PHM benchmarking
│   ├── provenance/            # W3C PROV-O JSON-LD exporter, SHA-256 cryptographic ledger
│   └── experiments/           # Automated campaign runner, Parquet blackbox replay engine
├── tests/                     # Comprehensive test suites
├── examples/                  # End-to-end cross-platform benchmark demonstration
└── pyproject.toml             # Modern package configuration
```

---

## 📜 Citation & Research Attribution

If you use SKYBRIDGE in your research on aerospace digital twins, domain adaptation, or PHM, please cite:

```bibtex
@software{skybridge2026,
  author = {Mohammed Bello Sani},
  title = {SKYBRIDGE: Cross-Platform UAV and Aircraft Simulation-to-Reality Verification Environment},
  year = {2026},
  url = {https://github.com/Sm-bello/SKYBRIDGE}
}
```
