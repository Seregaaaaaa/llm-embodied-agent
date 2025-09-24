Конечно. Вот полный перевод вашего технического отчета на английский язык. Он сохраняет структуру, техническую точность и формальный тон оригинала.

---

# **Technical Report: LLM Planning for Embodied Agents**

**Author:** Samoilov Sergei  
**Project:** MIPT Internship Test Assignment  
**Date:** September 2025

**Link to the repository with code and artifacts:** [https://github.com/Seregaaaaaa/llm-embodied-agent](https://github.com/Seregaaaaaa/llm-embodied-agent)

### **Abstract**

This report presents the results of the implementation and evaluation of an LLM-based agent for planning tasks within the simulated VirtualHome environment. Three core modules from the Embodied Agent Interface (EAI) framework were implemented: **Goal Interpretation**, **Subgoal Decomposition**, and **Action Sequencing**. For each module, various approaches were implemented and compared, including Few-Shot Prompting, ReAct, and the hybrid LLM+P method. A systematic error analysis was conducted for each method, and a concrete improvement was proposed and implemented for the **Action Sequencing** module, consisting of a **self-correcting loop for PDDL generation using LangGraph**.

### 2. Methodology and Experimental Setup

The agent was implemented in Python, utilizing the `langchain` and `langgraph` libraries to orchestrate complex logical chains. The **Gemma 3** model, run locally via the **LM Studio** application, served as the core LLM, providing full control over the inference process.

To ensure rapid iteration, the evaluation of each of the three implemented modules was conducted on a limited dataset, comprising the **first 50 tasks** from the corresponding EAI benchmark dataset for VirtualHome.

#### 2.1. Scene Graph Parsing and Filtering Module

To enhance the efficiency and reliability of the LLM agent, a universal `scene_parser` module was implemented. Its key function, `format_and_filter_scene_for_prompt`, addresses the issue of excessive verbosity in the full scene graph through two operations:

1.  **Sub-graph Filtering:** The module applies an algorithm to extract a relevant sub-graph. The process starts with key nodes (objects from `Initial` and `Goal States`, plus the `character` agent) and performs a one-hop expansion along the graph edges to include directly related objects, such as containers and locations. This isolates the context required for the task and eliminates irrelevant data.

2.  **Context Formatting:** The filtered sub-graph is then converted into a `## Filtered Scene Context` text block. Instead of JSON, a compact representation of PDDL-like predicates (e.g., `(is_closed door.1)`, `(at character.0 room.1)`) is used, which potentially simplifies its processing by the model.

This unified module is utilized across all planning stages. For the **Goal Interpretation**, **Subgoal Decomposition**, and **Action Sequencing** modules, it provides the LLM with focused and precise context. In the **LLM+P** pipeline, the parser's formatted output is directly used by the LLM to generate the `(:objects)` and `(:init)` sections of the PDDL problem file, thereby improving the correctness of the formal description and the planner's final `Success Rate`.

### 2.2. Module 1: Goal Interpretation

For the **Goal Interpretation** module, two approaches were implemented and compared: **Few-Shot** and **ReAct**. Both methods leverage the unified parser to process and filter the full scene graph, which is then fed to the LLM as a compact, PDDL-like text block to enrich the prompt.

*   **ReAct (with Fallback):** Implemented as a hybrid system. The agent attempts to follow the ReAct paradigm with iterative analysis, but on failure to generate a syntactically correct JSON, it automatically falls back to the Few-Shot method. On the dataset used, this fallback was rarely triggered, with ReAct iterations seldom exceeding 2-3 steps (out of a maximum of 3).

**Results Analysis (on 50 tasks)**

| Method | Node F1 | Edge F1 | Action F1 | **Overall F1** | **All Precision** | **All Recall** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Few-Shot** | **58.7%** | **72.7%** | 10.3% | **40.3%** | **30.9%** | **58.0%** |
| **ReAct (w/ Fallback)** | 46.7% | 3.6% | **15.7%** | 28.3% | 21.2% | 42.3% |

A comparison of the methods showed that the **Few-Shot** approach (`Overall F1` 40.3%) was significantly more effective than **ReAct** (`Overall F1` 28.3%). The hybrid ReAct agent often deviated from the primary task of state interpretation, attempting to generate action sequences or irrelevant reasoning. This led to incorrect outputs and poor performance, particularly in identifying spatial relationships (**Edge F1: 3.6%**). The success of the Few-Shot approach is attributed to its directness. A detailed system prompt with strict rules and examples compelled the model to generate a more complete and relevant set of goal states.

**Conclusion:** For the `Goal Interpretation` task, which requires precise translation of static data, a highly structured and rule-constrained Few-Shot prompt is a more effective strategy than an iterative ReAct approach that grants the model excessive freedom to deviate from the objective.

### 2.3. Module 2: Subgoal Decomposition

The `Subgoal Decomposition` module was implemented using the **Few-Shot** method. The system prompt contains strict logical rules (e.g., the necessity of `OPEN` before `ONTOP`), formatting rules, and explicit instructions for using the enriched `Filtered Scene Context`.

**Results Analysis**

| Metric | Trajectory Evaluation | Goal Evaluation | Error Analysis (Runtime) |
| :--- | :--- | :--- | :--- |
| **Success Rate** | Execution: **64.0%** | Task: **52.0%** | Missing Step: 2.0% |
| **Goal F1 Score** | - | Overall: **68.4%** | Additional Step: **30.0%** |
| | - | State Goals: 74.5% | Wrong Order: 0.0% |
| | - | Relation Goals: 85.0% | Affordance: 10.0% |
| **Error Rate** | Parsing: 2.0% | - | - |
| | Hallucination: 14.0% | - | - |
| | Predicate-Arg: 8.0% | - | - |

The primary issue is the generation of **redundant subgoals (Additional Step Rate: 30%)**. The LLM often includes states in the plan that are already satisfied in the initial conditions (e.g., `PLUGGED_IN(washing_machine)`), following a learned template instead of analyzing factual necessity. The second most significant problem is **hallucinations (14%)** in complex scenarios.

### 2.4. Module 3: Action Sequencing

For the **Action Sequencing** module, two main approaches were implemented and compared: **Few-Shot Prompting** and the hybrid **LLM+P** method. Both utilized the enriched context from the `Filtered Scene Context` for decision-making. In the **LLM+P** implementation, the LLM was responsible for translating the task into a PDDL problem file, which was then passed through a programmatic validator with a self-correction loop to fix syntactical errors.

**Results Analysis (on 50 tasks)**

| Method | Task Success Rate | Execution Success Rate | Parsing Error Rate | Missing Step Error Rate |
| :--- | :---: | :---: | :---: | :---: |
| **Few-Shot** | **63.6%** | **72.7%** | **0.0%** | **11.4%** |
| **LLM+P** | 2.3% | 0.0% | 22.7% | 77.3% |

The **LLM+P** implementation encountered systemic issues that led to a near-zero success rate. The primary problem was **Navigation Omission**. The vast majority of errors were due to the planner-generated plan omitting the `WALK` action before an object interaction (e.g., `SWITCHON`). This stems from an insufficiently constrained `domain.pddl`: the preconditions for actions like `SWITCHON` did not explicitly require the agent to be `(at character object)`. The classical planner, not seeing this constraint, generated an "optimal" but physically infeasible plan where the agent attempts to turn on a light from across the room.

For the `Action Sequencing` task, the **direct Few-Shot** approach proved to be significantly more reliable in the current implementation.

### Appendix: Evaluation Instructions

**Prerequisites:** Python 3.9+

To reproduce all results presented in this report, run the following command from the project's root directory:

```bash
bash scripts/evaluate_all.sh
```

This single script will automatically create a new Python virtual environment (`env_for_eval/`), install all necessary dependencies, and run the `eai-eval` benchmark on the provided result files. The final metrics will be printed to the console.