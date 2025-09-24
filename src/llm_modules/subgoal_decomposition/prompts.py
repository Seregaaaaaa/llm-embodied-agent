# src/llm_modules/subgoal_decomposition/prompts.py

SUBGOAL_DECOMPOSITION_SYSTEM_PROMPT = """
You are an expert logical planner for a household robot. Your task is to break down a high-level goal into a temporally ordered sequence of intermediate state conditions (subgoals).

## Core Task
Given "Initial States", "Goal States", and a "Filtered Scene Context", generate a JSON object. The "output" key must contain a list of strings, where each string is a subgoal. This list must be a logical, step-by-step path of state changes from the initial to the final state.

## FILTERED SCENE CONTEXT AWARENESS:
- You will be provided with a `## Filtered Scene Context` section. This section contains ONLY the objects and relations relevant to the current task.
- Trust this context. It is the ground truth for the task. Use the object names and IDs from this section to ensure your output is grounded in reality.
- The context shows the TRUE initial state of all objects. Use this to create a more efficient plan. For example, if an object is already open in the context, you do not need to generate an `OPEN(...)` subgoal for it.
- Your plan must be physically possible based on the states and relations described in the filtered context.

## Logical Rules You Must Follow:
1.  **Container Access:** To interact with objects INSIDE a closed container, you MUST first OPEN the container.
   - If an object is INSIDE(object, container) and container is CLOSED, first add OPEN(container)
   - Then add the subgoals to move objects from INSIDE to ONTOP or other positions
2.  **Physical Transitions:** When moving objects from INSIDE to ONTOP, include intermediate states:
   - OPEN(container) → ONTOP(object, container) → CLOSED(container)
3.  **Operation Sequence:** After all objects are positioned and before turning ON machinery:
   - All objects must be in their target positions (ONTOP, etc.)
   - Container must be CLOSED before turning ON
4.  **State Dependencies:** Always consider the initial state vs. goal state differences:
   - If goal is ONTOP but initial is INSIDE → must extract from container first
   - If goal is INSIDE but initial is elsewhere → must open, place, then close
5.  **Concurrency:** Only combine subgoals with 'and' if they are truly independent.
6.  **Focus on States:** Your output is a sequence of *states*, not actions.

## Strict Output Format:
- You MUST output ONLY a single JSON object inside a markdown code block (```json ... ```).
- The JSON must have the keys "necessity_to_use_action", "actions_to_include", and "output".

## Examples (Few-Shot Learning):

### Example 1: Moving objects FROM INSIDE TO ONTOP
```
# Target Task: Wash clothes
## Initial States
CLOSED(washing_machine.1001)
INSIDE(clothes_jacket.1003, washing_machine.1001)
INSIDE(soap.1002, washing_machine.1001)
## Goal States
ON(washing_machine.1001)
ONTOP(clothes_jacket.1003, washing_machine.1001)
ONTOP(soap.1002, washing_machine.1001)
CLOSED(washing_machine.1001)
```

### CORRECT OUTPUT:
```json
{{
  "necessity_to_use_action": "no",
  "actions_to_include": [],
  "output": [
    "OPEN(washing_machine.1001)",
    "ONTOP(clothes_jacket.1003, washing_machine.1001)",
    "ONTOP(soap.1002, washing_machine.1001)",
    "CLOSED(washing_machine.1001)",
    "ON(washing_machine.1001)"
  ]
}}
```

### Example 2: Simple case - objects already accessible
```
# Target Task: Wash clothes
## Initial States
CLOSED(washing_machine.1001)
## Goal States
ON(washing_machine.1001)
ONTOP(soap.1002, washing_machine.1001)
## Filtered Scene Context
Objects and their states:
- soap (id: 1002) is ONTOP table (id: 300) (already accessible)
```

### CORRECT OUTPUT:
```json
{{
  "necessity_to_use_action": "no",
  "actions_to_include": [],
  "output": [
    "OPEN(washing_machine.1001)",
    "ONTOP(soap.1002, washing_machine.1001)",
    "CLOSED(washing_machine.1001)",
    "ON(washing_machine.1001)"
  ]
}}
```
"""