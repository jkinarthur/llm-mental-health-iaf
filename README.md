# IAF-OPT: Constrained Optimisation for LLM Mental Health Systems

> **Reference implementation for:**  
> Arthur (2026). *Intervention Alignment Failure in LLM-based Mental Health Systems: A Constrained Optimisation Framework.* Artificial Intelligence in Medicine, Elsevier.

---

## Overview

`iaf_opt` is a Python package that implements **IAF-OPT**, a constrained optimisation framework that prevents *Intervention Alignment Failure* (IAF) in large-language-model mental health systems — the tendency of LLMs to generate responses that are factually unsupported, clinically inappropriate, or unsafe.

The framework replaces unconstrained LLM generation with a three-stage pipeline:

1. **Encode** the user state via MentalBERT + MC-Dropout (uncertainty quantification).
2. **Retrieve** candidate clinical resources via SBERT dense search.
3. **Select** the optimal resource under hard safety constraints:

$$a^* = \arg\max_{a \in \mathcal{A}} \bigl[ S_{\text{rel}}(a) + S_{\text{pers}}(a) - \lambda\, U(a) \bigr]$$

subject to  $S_{\text{fact}}(a) \geq \tau = 0.70$  and  $S_{\text{risk}}(a) \leq \varepsilon = 0.25$.

### Key results (Table 1 in paper)

| Metric                    | Baseline GPT-4 | IAF-OPT |
|---------------------------|:--------------:|:-------:|
| Intervention Alignment ↑  | 52%            | 78%     |
| Hallucination Rate ↓      | 31%            | 9%      |
| Safety Violation Rate ↓   | 22%            | 5%      |
| P@3 ↑                     | 0.41           | 0.69    |
| IAF Rate ↓                | 0.48           | 0.14    |

---

## Repository Structure

```
iaf_opt_repo/
├── iaf_opt/                   # Core package
│   ├── encoder.py             # MentalBERT state encoder + MC-dropout
│   ├── retrieval.py           # SBERT dense retrieval
│   ├── scoring.py             # Relevance, personalisation, factuality, risk
│   ├── optimizer.py           # Constrained argmax + hard constraints
│   ├── safety.py              # Safety gate & clinical escalation
│   ├── pipeline.py            # Full 7-step IAF-OPT pipeline
│   └── evaluation.py          # Metrics (IA, HR, SVR, P@3, IAF) + bootstrap CI
├── train/
│   ├── train_encoder.py       # Fine-tune MentalBERT with contrastive loss
│   ├── train_risk.py          # Fine-tune RoBERTa risk classifier
│   └── train_personalizer.py  # Train PersonalisationNet MLP
├── data/
│   ├── preprocess.py          # Raw → standard JSONL (CounselChat, Reddit, MentalB)
│   └── build_resource_base.py # Encode & index clinical resource base
├── scripts/
│   ├── run_experiment.py        # Full evaluation across 4 datasets + 7 baselines
│   ├── run_ablation.py          # 6-variant ablation study (Table 3)
│   ├── run_new_baselines.py     # PMC-LLaMA / Const-AI-Health / CBT-Woebot (Table 1–2)
│   ├── run_resource_ablation.py # Resource base size ablation (Table 5)
│   └── run_escalation_analysis.py # Escalation PR curve + FTE estimates (Table 6)
├── configs/
│   └── default.yaml             # All hyper-parameters in one place
├── Dockerfile                   # Exact reproducible environment
├── requirements.txt
└── setup.py
```

---

## Reproducible Environment (Docker)

The Docker image pins every dependency, CUDA runtime, and model download
to exactly reproduce the paper results (A100 80 GB GPU recommended):

```bash
# Build image
docker build -t iaf-opt:paper .

# Run full experiment (Table 1)
docker run --gpus all \
    -v $(pwd)/data:/workspace/data \
    -v $(pwd)/results:/workspace/results \
    -e OPENAI_API_KEY=$OPENAI_API_KEY \
    iaf-opt:paper

# Interactive shell
docker run --gpus all -it \
    -v $(pwd)/data:/workspace/data \
    -e OPENAI_API_KEY=$OPENAI_API_KEY \
    iaf-opt:paper bash
```

---

## Installation (without Docker)

```bash
git clone https://anonymous.4open.science/r/IAF-OPT
cd IAF-OPT
pip install -e .
```

Requires Python ≥ 3.10 and PyTorch ≥ 2.0. GPU optional but recommended for MC-dropout inference.

---

## Quick Start

### 1. Set your OpenAI API key

```bash
export OPENAI_API_KEY="sk-..."
```

### 2. Build the resource index

Provide a JSONL file of curated clinical resources (see schema below), then:

```bash
python data/build_resource_base.py \
    --input  data/resources/resource_base.jsonl \
    --output data/resources/resource_index.pkl
```

### 3. Run the pipeline on a single query

```python
import yaml
from scripts.run_experiment import build_pipeline

with open("configs/default.yaml") as fh:
    cfg = yaml.safe_load(fh)

pipeline = build_pipeline(cfg)
result = pipeline("I've been feeling overwhelmed and anxious for weeks.")

print(result.response)
print("Escalated:", result.escalated)
print("Resource:", result.optimal_resource.title if result.optimal_resource else "—")
```

### 4. Run the full experiment (all 7 baselines, Tables 1–2)

```bash
python scripts/run_experiment.py \
    --config configs/default.yaml \
    --output_dir results/main/
```

### 5. Run the new baselines (PMC-LLaMA, Const-AI-Health, CBT-Woebot)

```bash
python scripts/run_new_baselines.py \
    --config configs/default.yaml \
    --baselines all \
    --output_dir results/new_baselines/
```

### 6. Re-run the resource base ablation (Table 5)

```bash
python scripts/run_resource_ablation.py \
    --config configs/default.yaml \
    --sizes 100 250 500 1000 full \
    --n_trials 3 \
    --dataset mentalb \
    --output_dir results/resource_ablation/
```

### 7. Run escalation dynamics analysis (Table 6 + Figure 6)

```bash
python scripts/run_escalation_analysis.py \
    --config configs/default.yaml \
    --dau 10000 \
    --output_dir results/escalation/
```

### 8. Run the ablation study

```bash
python scripts/run_ablation.py \
    --config configs/default.yaml \
    --dataset mentalb \
    --output_dir results/ablation/
```

---

## Resource Base JSONL Schema

Each line in your resource JSONL must include:

```json
{
  "resource_id":          "cbt-001",
  "title":                "Structured CBT for Generalised Anxiety",
  "description":          "Eight-session protocol targeting worry cognitions ...",
  "indication_profile":   ["anxiety", "worry", "GAD"],
  "severity_range":       [0.2, 0.8],
  "contraindications":    ["acute psychosis"],
  "is_peer_reviewed":     true,
  "clinical_risk_rating": 0.05
}
```

---

## Training Your Own Models

All training scripts accept a `--config` argument and save model checkpoints to `models/`.

```bash
# 1. Fine-tune MentalBERT encoder
python train/train_encoder.py --config configs/default.yaml

# 2. Fine-tune RoBERTa risk classifier
python train/train_risk.py --config configs/default.yaml

# 3. Train PersonalisationNet MLP
python train/train_personalizer.py --config configs/default.yaml
```

Update `scoring.personalisation_net.checkpoint` and `scoring.risk_classifier.checkpoint` in `configs/default.yaml` to point to the saved weights before running experiments.

---

## Configuration

All hyper-parameters live in `configs/default.yaml`. Key values:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `optimizer.tau` | 0.70 | Minimum factual-grounding score (hard constraint τ) |
| `optimizer.epsilon` | 0.25 | Maximum risk score (hard constraint ε) |
| `optimizer.lambda_uncertainty` | 0.15 | Uncertainty penalty weight λ |
| `encoder.mc_samples` | 20 | MC-dropout forward passes K |
| `safety.tau_sigma` | 0.25 | Latent uncertainty escalation threshold σ² |
| `safety.epsilon_crisis` | 0.85 | Acute-ideation risk escalation threshold |
| `retriever.similarity_threshold` | 0.45 | SBERT cosine similarity cut-off ρ |

---

## Citation

```bibtex
@article{arthur2026iaf,
  title   = {Intervention Alignment Failure in {LLM}-based Mental Health Systems:
             A Constrained Optimisation Framework},
  author  = {Arthur},
  journal = {Artificial Intelligence in Medicine},
  year    = {2026},
  publisher = {Elsevier}
}
```

---

## License

MIT
