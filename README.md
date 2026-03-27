# Agentic Enzyme Engineering Planner

A multi-agent Flask web app for AI-driven enzyme engineering. Paste a protein sequence and an engineering goal — the system runs a pipeline of specialist LLM agents to propose mutations, predict structure, and generate a full engineering report.

## Architecture

```
Planner Agent
    ↓
Specialist Agents (run in parallel / sequence)
  ├── Mutation Designer   — proposes point mutations with rationale & scores
  ├── Structure Predictor — folds the sequence via ESMFold API
  ├── Stability Analyser  — estimates ΔΔG / thermostability impact
  └── Solubility Analyser — flags aggregation-prone regions
    ↓
Critic Agent            — reviews and challenges proposals
    ↓
Loop (up to N iterations)
    ↓
Report Generator        — final markdown report streamed to browser
```

## Features

- **Interactive 3-D structure viewer** (3Dmol.js) with clickable mutation hotspots
- **Real-time streaming** of agent reasoning via SSE
- **Model-agnostic** — swap any OpenRouter model via `.env`
- Dark, responsive UI

## Quick Start

### 1. Clone

```bash
git clone https://github.com/sriyanednur/agentic_enzyme_engineering.git
cd agentic_enzyme_engineering
```

### 2. Set up environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure secrets

```bash
cp .env.example .env
# Edit .env and add your OpenRouter API key
```

```env
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_MODEL=deepseek/deepseek-chat   # or any OpenRouter model
```

Get a free key at [openrouter.ai](https://openrouter.ai).

### 4. Run

```bash
python flask_enzyme_engineering.py
```

Open [http://localhost:5000](http://localhost:5000).

## Usage

1. Paste a protein amino-acid sequence (single-letter codes)
2. Describe your engineering goal (e.g. *"increase thermostability above 70 °C"*)
3. Hit **Analyse** and watch the agents work in real time
4. Explore the results page — rotate the 3-D structure, click red hotspot spheres to inspect each mutation

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python · Flask |
| LLM routing | [OpenRouter](https://openrouter.ai) |
| Structure prediction | [ESMFold](https://esmatlas.com/resources?action=fold) |
| 3-D viewer | [3Dmol.js](https://3dmol.org) |
| Frontend | Bootstrap 5 · Vanilla JS |

## Project Structure

```
.
├── flask_enzyme_engineering.py   # Main app + all agents
├── templates/
│   ├── index.html                # Input form
│   └── results.html              # Results + 3-D viewer
├── static/                       # Served static files (PDB outputs land here)
├── requirements.txt
├── .env.example
└── .gitignore
```

## License

MIT
