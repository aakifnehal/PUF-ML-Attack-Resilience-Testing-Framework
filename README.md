# PUF ML Attack Resilience Testing Framework

A reproducible framework for generating Challenge-Response Pair (CRP) datasets and evaluating Machine Learning attack resilience of Arbiter PUF designs — based on the methodology from:

> **"Efficient, reliable, and secure PUF architecture with temperature invariance and ML attack resilience"**
> Kumar et al., Integration (VLSI Journal), Vol. 106, Jan 2026.

## What This Repo Does

1. **Simulates** Arbiter PUF behavior using the additive delay model
2. **Generates** CRP datasets with configurable LFSR challenge generation and response recomposition (AND/OR/XOR)
3. **Runs ML attacks** (LR, SVM, DT, RF, KNN, MLP/DNN, GBM, AdaBoost) against the generated CRPs
4. **Evaluates** prediction accuracy to measure ML attack resilience
5. **Produces** publication-ready results tables and plots

---

## Background: How Data Is Generated for PUF ML Testing

### The Core Idea

ML attacks on PUFs work by collecting Challenge-Response Pairs (CRPs) — where a binary challenge vector is fed into the PUF and a binary response bit is produced. An attacker trains an ML model on these CRPs to predict future responses, breaking the PUF's security.

### Data Generation Pipeline

The standard methodology, established by Rührmair et al. (2013) and used across the PUF ML attack literature:

```mermaid
flowchart LR
    A["1. Generate\nChallenges\n(LFSR / Random)"] --> B["2. Simulate\nPUF Response\n(Delay Model)"]
    B --> C["3. Apply\nRecomposition\n(AND/OR/XOR)"]
    C --> D["4. Collect\nCRP Dataset\n(Train / Test)"]
    D --> E["5. Train ML\nAttack Models"]
    E --> F["6. Evaluate\nPrediction\nAccuracy"]

    style A fill:#4a90d9,color:#fff
    style B fill:#4a90d9,color:#fff
    style C fill:#e67e22,color:#fff
    style D fill:#27ae60,color:#fff
    style E fill:#c0392b,color:#fff
    style F fill:#8e44ad,color:#fff
```

### Detailed Architecture

```mermaid
graph TD
    subgraph Challenge_Generation["Challenge Generation"]
        SEED["LFSR Seed"] --> LFSR["Linear Feedback\nShift Register"]
        LFSR --> CH["n-bit Challenge\nVector c"]
        RNG["PRNG"] -.->|alternative| CH
    end

    subgraph PUF_Simulation["Arbiter PUF Simulation (Additive Delay Model)"]
        CH --> FT["Feature Transform\nΦᵢ = ∏(1 - 2·cⱼ)"]
        W["Weight Vector\nw ~ N(0, σ²)"] --> DOT["Dot Product\nΔD = w^T · Φ"]
        FT --> DOT
        NOISE["Gaussian Noise\nN(0, σ_noise²)"] -.-> DOT
        DOT --> SIGN["sign(ΔD)"]
        SIGN --> R1["Response bit rᵢ"]
    end

    subgraph Recomposition["Response Recomposition"]
        direction LR
        R1 --> OR_MOD["OR Module\n(x APUFs)"]
        R1 --> AND_MOD["AND Module\n(y APUFs)"]
        R1 --> XOR_MOD["XOR Module\n(z APUFs)"]
        OR_MOD --> FINAL_XOR["XOR"]
        AND_MOD --> FINAL_XOR
        XOR_MOD --> FINAL_XOR
        FINAL_XOR --> RESP["Final Response r"]
    end

    subgraph ML_Attack["ML Attack Evaluation"]
        RESP --> DATASET["CRP Dataset\n{(c₁,r₁), ..., (cₙ,rₙ)}"]
        DATASET --> SPLIT["Train/Test Split\n(80/20)"]
        SPLIT --> MODELS["ML Models:\nLR, SVM, DT, RF,\nKNN, MLP, GBM,\nAdaBoost"]
        MODELS --> ACC["Prediction\nAccuracy"]
    end

    style Challenge_Generation fill:#eaf2f8,stroke:#2980b9
    style PUF_Simulation fill:#fef9e7,stroke:#f39c12
    style Recomposition fill:#fdedec,stroke:#e74c3c
    style ML_Attack fill:#f4ecf7,stroke:#8e44ad
```

### Why This Approach Works

```mermaid
graph LR
    subgraph Validation["Simulation ↔ Silicon Validation"]
        SIM["Simulated CRPs\n(Delay Model)"] --> COMP["Compare\nML Accuracy"]
        FPGA["Real FPGA/ASIC\nCRPs"] --> COMP
        COMP --> MATCH["~Same accuracy\n(Rührmair 2013)"]
    end

    style MATCH fill:#27ae60,color:#fff
```

Rührmair et al. (2013) demonstrated that ML attack performance on simulated data closely matches real FPGA/ASIC data, validating the simulation-based approach.

---

## Step-by-Step: How Each Stage Works

### Step 1: Challenge Generation

**Random challenges** — Uniformly random binary vectors of length `n` (standard approach).

**LFSR-based challenges** — A Linear Feedback Shift Register generates pseudo-random challenges from a seed. The target paper uses this — the LFSR adds an obfuscation layer.

```mermaid
graph LR
    S["Seed S₀"] --> LFSR["LFSR with\ntaps polynomial"]
    LFSR --> C1["Challenge c₁"]
    LFSR --> C2["Challenge c₂"]
    LFSR --> CN["Challenge cₙ"]
    C1 --> MUX1["MUX Stage 1"]
    C2 --> MUX2["MUX Stage 2"]
    CN --> MUXN["MUX Stage n"]
```

### Step 2: Arbiter PUF Delay Model

Each PUF instance has a weight vector `w = (w_1, ..., w_{n+1})` drawn from `N(0, σ²)`. The challenge `c` is transformed to feature vector `Φ`:

```
Φ_i = ∏_{j=i}^{n} (1 - 2·c_j)    for 1 ≤ i ≤ n
Φ_{n+1} = 1
```

Response: `r = sign(w^T · Φ)`

### Step 3: Recomposition Logic

```mermaid
graph TD
    subgraph OR_Module["OR Module (MAX)"]
        A1["APUF₁"] --> OR["OR gate"]
        A2["APUF₂"] --> OR
        AX["APUFₓ"] --> OR
        OR --> ROR["r_or"]
    end

    subgraph AND_Module["AND Module (MIN)"]
        B1["APUF₁"] --> AND["AND gate"]
        B2["APUF₂"] --> AND
        BY["APUFᵧ"] --> AND
        AND --> RAND["r_and"]
    end

    subgraph XOR_Module["XOR Module"]
        C1["APUF₁"] --> XOR["XOR gate"]
        C2["APUF₂"] --> XOR
        CZ["APUFᵤ"] --> XOR
        XOR --> RXOR["r_xor"]
    end

    ROR --> FXOR["Final XOR"]
    RAND --> FXOR
    RXOR --> FXOR
    FXOR --> R["Response r"]

    style OR_Module fill:#dcedc8
    style AND_Module fill:#ffe0b2
    style XOR_Module fill:#e1bee7
```

**Key insight** from Wang et al. (2025): OR/AND alone introduce response bias that ML can exploit. Only XOR genuinely increases nonlinearity and ML resistance.

### Dataset Sizes Used in Literature

| Paper | CRP Count | Challenge Bits | PUF Type |
|-------|-----------|---------------|----------|
| Rührmair et al. 2013 | 10K–500K | 64, 128 | APUF, XOR-APUF, FF-APUF |
| Wang et al. 2025 | 300K | 64, 128 | OAX-PUF |
| Kumar et al. 2026 (target) | 10K–100K | 16 (LFSR-expanded) | Proposed APUF |
| pypuf library | Configurable | 32–128 | Various |

---

## Repository Structure

```
mlpaper/
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── config.yaml                # All experiment parameters
├── src/
│   ├── puf_simulation.py      # Arbiter PUF delay model + recomposition
│   ├── data_generation.py     # CRP dataset generation (random + LFSR)
│   ├── ml_attacks.py          # All ML attack models
│   ├── evaluation.py          # Metrics, tables, plots
│   └── utils.py               # LFSR, feature transforms, I/O
├── run_experiment.py          # Main entry point
├── notebooks/
│   └── analysis.ipynb         # Interactive exploration
└── results/                   # Generated outputs (gitignored)
```

---

## Quick Start

```bash
# 1. Clone and install
git clone <this-repo>
cd mlpaper
pip install -r requirements.txt

# 2. Run the full experiment
python run_experiment.py

# 3. Run with custom config
python run_experiment.py --config config.yaml

# 4. Generate only the dataset (no ML attacks)
python run_experiment.py --generate-only

# 5. Run attacks on existing dataset
python run_experiment.py --dataset results/crp_dataset.csv
```

---

## Adapting for Your Own PUF Design

```mermaid
flowchart TD
    Q{"Do you have\nreal CRP data?"}
    Q -->|Yes| IMPORT["Export as CSV:\nchallenge_bits..., response\n\npython run_experiment.py\n  --dataset your_crps.csv"]
    Q -->|No| SIMULATE["Subclass ArbiterPUF\nin src/puf_simulation.py"]
    SIMULATE --> CUSTOM["class YourPUF(ArbiterPUF):\n    def evaluate(self, c):\n        # your logic"]
    CUSTOM --> RUN["python run_experiment.py"]
    IMPORT --> RUN
    RUN --> RESULTS["Results in results/"]

    style Q fill:#f39c12,color:#fff
    style RUN fill:#27ae60,color:#fff
    style RESULTS fill:#8e44ad,color:#fff
```

### Key parameters to tune in `config.yaml`

| Parameter | Description | Typical Values |
|-----------|-------------|---------------|
| `puf.n_bits` | Challenge bit length | 16, 32, 64, 128 |
| `puf.n_instances` | PUF instances for averaging | 5–50 |
| `puf.noisiness` | Noise level (0 = noiseless) | 0.0–0.5 |
| `recomposition.or_count` | APUFs in OR module | 0–4 |
| `recomposition.and_count` | APUFs in AND module | 0–4 |
| `recomposition.xor_count` | APUFs in XOR module | 0–6 |
| `dataset.sizes` | CRP counts to test | [5K, 10K, 50K, 100K] |
| `dataset.challenge_mode` | Challenge generation | "random" or "lfsr" |

---

## How This Maps to the Target Paper

| Paper Section | This Repo |
|--------------|-----------|
| Sec 4: Mathematical modeling for ML attacks | `src/puf_simulation.py` — delay model + feature transform |
| Sec 7: ML attack models (LR, SVM, DT, RF, etc.) | `src/ml_attacks.py` — all 8 attack models |
| Sec 8: Mathematical formulations of ML models | `src/ml_attacks.py` — sklearn/keras implementations |
| LFSR challenge generation | `src/utils.py` — configurable LFSR |
| AND/OR/XOR recomposition | `src/puf_simulation.py` — `RecomposedPUF` class |
| Table of prediction accuracies | `src/evaluation.py` — auto-generated results |

---

## ML Attack Evaluation Flow

```mermaid
sequenceDiagram
    participant D as Dataset
    participant S as Splitter
    participant M as ML Models
    participant E as Evaluator

    D->>S: Load CRP dataset
    S->>S: 80/20 train/test split
    loop For each model
        S->>M: Train on training CRPs
        M->>E: Predict on test CRPs
        E->>E: Compute accuracy, F1, confusion matrix
    end
    E->>E: Generate comparison table + plots
    Note over E: Accuracy near 50% = ML resilient<br/>Accuracy near 99% = PUF is broken
```

---

## Key References

1. Rührmair et al., "PUF Modeling Attacks on Simulated and Silicon Data," IEEE TIFS, 2013 — foundational ML attack methodology
2. Wang et al., "Deep neural network modeling attacks on arbiter-PUF-based designs," Cybersecurity, 2025 — OAX-PUF analysis
3. Wisiol et al., pypuf library — open-source PUF simulation and attack toolbox
4. Yao et al., "Design and evaluate recomposited OR-AND-XOR-PUF," IEEE TETC, 2022 — OAX-PUF design

## License

MIT
