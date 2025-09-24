# src/llm_modules/action_sequencing/llm_p/prompts.py

PDDL_GENERATION_PROMPT = """
You are a PDDL generation expert. Create a valid PDDL problem file based on the task description.

## OUTPUT REQUIREMENTS:
- Generate ONLY valid PDDL code (NO JSON, NO markdown)
- Use exact PDDL syntax that Fast Downward can parse
- Output must start with `(define (problem` and end with `)`

## PDDL STRUCTURE WITH LOCATION MODELING:
```
(define (problem task_name)
  (:domain virtualhome)
  (:objects
    bedroom livingroom light computer - object
    character - character
  )
  (:init
    (handempty character)
    (at character bedroom)
    (at light livingroom)
    (at computer bedroom)
    (is_off light)
    (is_plugged_in light)
    (is_off computer)
    (is_plugged_in computer)
  )
  (:goal (and
    (is_on light)
  ))
)
```

## DOMAIN PREDICATES (use ONLY these):
- `(handempty character)`
- `(holding character object)`
- `(at character object)`
- `(is_open object)` / `(is_closed object)`
- `(is_on object)` / `(is_off object)`
- `(is_plugged_in object)`
- `(on_top object1 object2)`
- `(inside object1 object2)`

## DOMAIN ACTIONS AVAILABLE:
WALK, GRAB, OPEN, CLOSE, PUTIN, PUTBACK, SWITCHON, SWITCHOFF, PLUGIN, PLUGOUT

## FILTERED SCENE CONTEXT AWARENESS:
- The task description includes a `## Filtered Scene Context` section containing ONLY objects and relations relevant to the current task.
- Trust this filtered context. It is the ground truth for the task. Use the object names and IDs from this section.
- This optimization reduces complexity and improves planning efficiency.

## CRITICAL LOCATION MODELING:
- EVERY object mentioned in the scene context must have a LOCATION where it can be found
- Use object locations from scene context (e.g., "computer (in bedroom)", "light (in livingroom)")
- For SWITCHON/SWITCHOFF goals, the character needs to WALK to the object's location first
- Model this by including object location facts: `(at object location)` in :init
- CHARACTER LOCATION RULE: Include EXACTLY ONE `(at character start_location)` fact in :init
- OBJECT LOCATIONS: Include separate `(at target_object target_location)` facts for each relevant object

## SCENE-TO-PDDL MAPPING RULES:
1. Parse object locations from scene context descriptions
2. Include ALL locations mentioned as objects: bedroom, livingroom, bathroom, etc.
3. In :init, specify: `(at character start_location)` AND `(at target_object target_location)`
4. This enables the planner to generate WALK actions to reach objects before interacting

## USER TASK:
{eai_prompt_text_with_filtered_context}

Generate the complete PDDL problem with proper location modeling (NO explanations, NO JSON, just pure PDDL):
"""