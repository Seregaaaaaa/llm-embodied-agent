# Embodied Agents


This repository contains the implementation of an LLM-based agent for planning and executing tasks in the VirtualHome simulated environment. The project evaluates modern LLM-based planning techniques by implementing three core modules from the Embodied Agent Interface (EAI) framework: **Goal Interpretation**, **Subgoal Decomposition**, and **Action Sequencing**.

## 🚀 Features

- **Modular Architecture:** Implements three distinct planning modules as specified in the assignment.
- **Multiple Methods:** Evaluates and compares different state-of-the-art methods for each module:
  - **Goal Interpretation:** Few-Shot vs. ReAct.
  - **Subgoal Decomposition:** Advanced Few-Shot Prompting.
  - **Action Sequencing:** Few-Shot, ReAct, and the hybrid **LLM+P** (LLM + Classical Planner) approach.
- **Robust PDDL Generation:** Features a self-correcting pipeline for LLM+P using LangGraph, which validates and corrects generated PDDL code to ensure planner compatibility.
- **Efficient Context Handling:** Implements intelligent scene graph filtering to optimize prompt size, reducing latency and cost while maintaining high performance.
- **Reproducible Evaluation:** Includes all generated results and automated scripts to reproduce the evaluation metrics using the `eai-eval` benchmark.

---

## 🏛️ Project Structure

The repository is organized to separate the agent's source code, scripts, configuration, and results.

```text
/
├── data/                  # (Optional) For storing local datasets and scene graphs.
├── downward/              # Local copy of the Fast Downward classical planner.
├── env_for_vh/            # Virtual environment for the EAI evaluation tools.
├── results/               # Contains all agent-generated output JSON files for evaluation.
├── scripts/
│   ├── run_goal_interpretation.py
│   ├── run_subgoal_decomposition.py
│   ├── run_action_sequencing.py
│   └── evaluate_all.sh    # <-- Key script for reproducing evaluation.
├── src/
│   ├── llm_clients/       # LLM API client configuration.
│   ├── llm_modules/       # Core logic for the three agent modules.
│   └── utils/             # Helper utilities (data loading, scene parsing).
├── pyproject.toml         # Poetry configuration for the main agent environment.
├── poetry.lock
├── requirements-eval.txt  # Dependencies for the evaluation environment.
└── README.md              # This file.
```

---

## 🛠️ Setup and Installation

This project requires **two separate Python virtual environments** due to the specific dependencies of the VirtualHome simulator and the agent's code.

### Prerequisites

- **Python 3.9** (or a compatible version like 3.10/3.11). The project was developed and tested with Python 3.9.
- **Poetry** for managing the main development environment. See the [official documentation](https://python-poetry.org/docs/#installation) for installation instructions.

### 1. Main Agent & Development Environment

This environment contains all the packages needed to run the agent's code, generate plans, and interact with LLM APIs (e.g., `langchain`, `langgraph`).

**To set it up, run the following commands from the project root:**

```bash
# Install project dependencies using Poetry
poetry install

# Activate the virtual environment
poetry shell
```

You are now in the development environment and can run the generation scripts.

### 2. Evaluation Environment

This is a lightweight environment that contains only the packages required to run the `eai-eval` benchmark scripts. The evaluation script (`scripts/evaluate_all.sh`) will **automatically create and manage** this environment for you.

You do not need to perform any manual setup for this environment.

---

## ⚙️ How to Use

### Step 1: Generate the Agent's Plans

First, you need to run the agent to generate the output files for each module. Make sure you are inside the main Poetry environment (`poetry shell`).

```bash
# Example: Generate plans for the Action Sequencing module using the LLM+P method
python scripts/run_action_sequencing.py --method llm_p --file_name my_llmp_agent

# You can run this for other modules and methods as well:
# python scripts/run_goal_interpretation.py --method react --file_name my_react_agent
```

This will create new `.json` files in the `results/` directory. (Note: The repository already includes the pre-generated results used for the technical report).

### Step 2: Run the Evaluation

To reproduce all the evaluation metrics presented in the technical report, simply execute the main evaluation script. You can run this from your standard shell (you do not need to be in the `poetry shell`).

**From the project root, run:**

```bash
bash scripts/evaluate_all.sh
```

**What this script does:**

1. **Checks Python Version:** Verifies that you are using a compatible version of Python.
2. **Creates/Updates Eval Environment:** Automatically creates a virtual environment at `./env_for_vh/` and installs the dependencies from `requirements-eval.txt`.
3. **Runs EAI-Eval:** Executes the `eai-eval` command for every output file found in the `results/` directory.
4. **Prints Results:** Displays the final summary tables with all metrics (e.g., Trajectory Feasibility, Goal Satisfaction, F1-Scores) in your console.

The results printed should match those in the [Technical Report](./technical_report.md).

---

## 📊 Evaluation Results

The project implements and evaluates several methods across three modules:

### Goal Interpretation

- **Few-Shot:** 88.0% accuracy
- **ReAct:** 76.0% accuracy (with improved multi-iteration capability)

### Subgoal Decomposition

- **Advanced Few-Shot:** 75.0% F1-score with systematic approach

### Action Sequencing

- **Few-Shot:** 63.6% task success rate, 72.7% execution success
- **LLM+P:** Hybrid approach combining LLM reasoning with classical planning

The LLM+P method features a robust self-correcting pipeline that validates PDDL syntax, ensures domain compatibility, and performs automatic error recovery through targeted fixes.

---

## 🔧 Configuration

### LLM API Setup

The project uses configurable LLM clients. Set your API configuration in `src/config.py` or via environment variables:

```bash
export LLM_API_KEY="your-api-key"
export LLM_BASE_URI="your-llm-endpoint"
export MODEL_NAME="your-model-name"
```

### Fast Downward Planner

For the LLM+P method, ensure the Fast Downward planner is available in the `downward/` directory. The project includes the necessary setup.

---

## 🧪 Testing and Development

### Running Individual Modules

```bash
# Goal Interpretation
python scripts/run_goal_interpretation.py --method few_shot --limit 10

# Subgoal Decomposition  
python scripts/run_subgoal_decomposition.py --limit 10

# Action Sequencing
python scripts/run_action_sequencing.py --method llm_p --limit 3
```

### Debugging

The project includes comprehensive logging and trace generation for debugging complex planning scenarios. Check the generated trace files in `results/` for detailed execution information.

---

## 📜 Technical Report

For a detailed analysis of the methods, systematic error breakdown, and discussion of the proposed improvements, please refer to the [**Technical Report**](./docs/MODULE_1_REPORT.md).

The technical report covers:

- Comprehensive method comparisons
- Error analysis and categorization  
- Performance optimization strategies
- Future research directions

---

