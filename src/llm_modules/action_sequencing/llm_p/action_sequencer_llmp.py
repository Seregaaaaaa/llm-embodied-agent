# src/llm_modules/action_sequencing/llm_p/action_sequencer_llmp.py

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from collections import OrderedDict
from typing import TypedDict, List, Optional, Dict, Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END

from src.llm_clients.api import client
from .prompts import PDDL_GENERATION_PROMPT
from src.utils.scene_parser import format_and_filter_scene_for_prompt


class GraphState(TypedDict):
    """
    Represents the state of our PDDL generation and validation graph.

    Attributes:
        eai_prompt: The initial, complete prompt from the eai-eval dataset.
        pddl_code: The string of the last generated PDDL code.
        validation_errors: A list of error messages from the validator.
        retry_count: The number of correction attempts made.
        domain_predicates: A set of valid predicate names from the domain file.
    """
    eai_prompt: str
    pddl_code: Optional[str]
    validation_errors: Optional[List[str]]
    retry_count: int
    domain_predicates: set


class LLMToPDDLGenerator:
    """Handles the conversion from natural language to PDDL using an LLM."""
    
    def __init__(self):
        # Create the prompt template and chain
        prompt_template = ChatPromptTemplate.from_template(PDDL_GENERATION_PROMPT)
        self.chain = prompt_template | client | StrOutputParser()

    def generate(self, eai_prompt_text: str) -> str:
        """Generates PDDL problem code as a string."""
        print("  🤖 Generating PDDL problem file from prompt...")
        pddl_code = self.chain.invoke({"eai_prompt_text_with_filtered_context": eai_prompt_text})
        
        # Clean markdown formatting from LLM response
        pddl_code = self._clean_pddl_response(pddl_code)
        
        print(f"  📝 Generated PDDL problem ({len(pddl_code)} characters)")
        return pddl_code
    
    def _clean_pddl_response(self, raw_response: str) -> str:
        """
        Robustly extracts PDDL code from a raw LLM response, typically formatted
        in a markdown block.
        """
        # Find the PDDL code block, allowing for optional 'pddl' language hint
        match = re.search(r"```(?:pddl)?\s*\((.*)\)\s*```", raw_response, re.DOTALL)
        if match:
            # If found, reconstruct the full PDDL
            pddl_code = f"({match.group(1).strip()})"
        else:
            # Fallback: if no markdown, assume the whole string is PDDL but clean it
            pddl_code = raw_response.strip()

        # Ensure it starts correctly, otherwise it's likely not PDDL
        if not pddl_code.startswith("(define (problem"):
            # Find the start of the actual PDDL definition if it's buried in text
            start_index = pddl_code.find("(define (problem")
            if start_index != -1:
                pddl_code = pddl_code[start_index:]
            else:
                # If still not found, this is likely not valid PDDL
                return "" 

        return pddl_code

    def generate_corrected(self, original_pddl: str, errors: List[str]) -> str:
        """Generate corrected PDDL based on validation errors."""
        print("  🔧 Generating corrected PDDL...")
        correction_prompt = (
            "The following PDDL code is invalid. Please fix it and return ONLY the corrected PDDL code.\n\n"
            f"ERRORS:\n- {'\n- '.join(errors)}\n\n"
            f"INVALID PDDL:\n{original_pddl}\n\n"
            "Rules:\n"
            "- Ensure all opening parentheses `(` have a matching closing parenthesis `)`.\n"
            "- In :objects, declare ALL objects; use typed objects: all non-'character' names with type 'object', and 'character - character'.\n"
            "- Include in :init: `(handempty character)` and EXACTLY ONE `(at character <start_loc>)` where `<start_loc>` is declared in :objects.\n"
            "- CRITICAL: For SWITCHON goals, model object locations properly: add `(at target_object target_location)` to :init.\n"
            "- The character starts in ONE location, target objects may be in DIFFERENT locations - this enables WALK planning.\n"
            "- NEVER include multiple `(at character <loc>)` facts - character can only be in one place at a time.\n"
            "- If the goal contains `(is_closed X)`, ensure :init has either `(is_closed X)` or `(is_open X)` so the goal is reachable.\n"
            "- If the goal contains `(is_on X)`, ensure :init has `(is_off X)` and `(is_plugged_in X)` so SWITCHON is applicable.\n"
            "- Reflect scene relations in :init when relevant: use `(on_top A B)` and `(inside A B)` as provided by context.\n"
            "- Use ONLY these predicates: handempty, holding, at, is_open, is_closed, is_on, is_off, is_plugged_in, on_top, inside.\n\n"
            "Provide ONLY the fully corrected PDDL code (no explanations)."
        )
        
        corrected_pddl = client.invoke(correction_prompt).content
        return self._clean_pddl_response(corrected_pddl)

class ClassicalPlanner:
    """Wrapper for the Fast Downward classical planner."""
    
    def __init__(self, planner_executable_path: str):
        self.planner_path = planner_executable_path
        print(f"  🔧 Fast Downward planner initialized: {self.planner_path}")

    def solve(self, domain_pddl_path: str, problem_pddl_path: str) -> str:
        """
        Run the planner on domain and problem files.
        Returns the path to the generated plan file.
        """
        command = [
            "python3", self.planner_path,
            "--alias", "lama-first",
            domain_pddl_path, problem_pddl_path
        ]
        
        print(f"  ⚙️ Running planner: {' '.join(command)}")
        
        result = subprocess.run(command, capture_output=True, text=True)
        
        if result.returncode != 0:
            print(f"  ❌ Planner failed with return code {result.returncode}")
            print(f"  📤 Stdout:\n{result.stdout}")
            print(f"  📤 Stderr:\n{result.stderr}")
            raise Exception(f"Fast Downward failed to find a plan. Return code: {result.returncode}")
        
        print("  ✅ Planner found a solution.")
        return Path("sas_plan").resolve()

class PlanParser:
    """Parses planner output into the evaluator-expected JSON format."""

    def _extract_object_ids(self, scene_context: str) -> Dict[str, str]:
        """Extract mapping from object class name to id string from the prompt/context."""
        id_map: Dict[str, str] = {}
        patterns = [
            r"(\w+),\s*id:\s*(\d+)",   # "washing_machine, id: 1001"
            r"(\w+)\s*\(\s*id:\s*(\d+)\s*\)",  # "washing_machine (id: 1001)"
            r"<(\w+)>\s*\((\d+)\)",   # "<washing_machine> (1001)"
            r"(\w+)\s*\((\d+)\)",     # "washing_machine (1001)"
            r"(\w+)\.(\d+)",            # "washing_machine.1001"
        ]
        for pat in patterns:
            for name, oid in re.findall(pat, scene_context):
                id_map[name.lower()] = str(oid)
        return id_map

    def parse_to_final_json(self, plan_file_path: Path, scene_context: str) -> str:
        """
        Reads a sas_plan file and converts it to a JSON list of single-key dicts
        as expected by the evaluator, e.g.:
        [{"SWITCHON": ["light", "411"]}, {"PUTIN": ["soap", "1006", "washing_machine", "1001"]}]

        Rules:
        - Keep action names from the domain (e.g., SWITCHON, OPEN, CLOSE, GRAB, PUTIN, PUTBACK, WALK). Skip unsupported ones.
        - Drop the agent token 'character'.
        - For actions with a location argument, ignore the location when building the name-id pairs.
        - For WALK, target the destination location/object (use to_loc where available).
        - Use object IDs extracted from the prompt/context; if missing, omit the ID (best effort).
        """
        if not plan_file_path.exists():
            raise FileNotFoundError(f"Plan file not found: {plan_file_path}")

        with open(plan_file_path, 'r') as f:
            lines = f.readlines()
        
        print(f"  📄 Reading plan file with {len(lines)} lines")

        # Evaluator expects list of dicts with single action key -> [name, id, ...]
        supported_actions = {
            "WALK", "GRAB", "OPEN", "CLOSE", "SWITCHON", "SWITCHOFF", "PUTIN", "PUTBACK"
        }
        # Actions to skip entirely (not in evaluator / cause mismatches)
        skip_actions = {"PLUGIN", "PLUGOUT"}

        id_map = self._extract_object_ids(scene_context or "")

        final_actions: List[Dict[str, List[str]]] = []
        for line in lines:
            line = line.strip()
            if not line or line.startswith(';'):
                continue
            
            match = re.match(r"\(([\w-]+)\s*(.*?)\)", line)
            if not match:
                continue
            
            action_name = match.group(1).upper()
            if action_name in skip_actions or action_name not in supported_actions:
                continue

            tokens = [t for t in match.group(2).split() if t and t != 'character']
            if not tokens:
                continue

            # Build parameter name list depending on action arity from domain.pddl
            params_names: List[str] = []
            if action_name == "WALK":
                # domain: WALK ?c ?from ?to -> we need to_loc
                if len(tokens) >= 2:
                    params_names = [tokens[1]] # to_loc is the second object
                else:
                    params_names = tokens # fallback
            elif action_name in {"GRAB", "OPEN", "CLOSE", "SWITCHON", "SWITCHOFF"}:
                # domain: (?c ?obj ?loc) -> we need obj
                params_names = [tokens[0]]
            elif action_name in {"PUTIN", "PUTBACK"}:
                # domain: (?c ?obj1 ?obj2 ?loc) -> we need obj1 and obj2
                params_names = tokens[:2]
            else:
                continue # Should not happen due to supported_actions check

            # Convert names to [name, id] pairs using id_map
            name_id_pairs: List[str] = []
            for name in params_names:
                clean_name = name.lower()
                # Find the corresponding ID from the context map
                oid = id_map.get(clean_name)
                if oid:
                    name_id_pairs.extend([name, oid])
                else:
                    # If no ID found, still add name and empty ID to maintain structure
                    name_id_pairs.extend([name, ""])

            final_actions.append({action_name: name_id_pairs})

        json_output = json.dumps(final_actions, indent=2)
        print(f"  📋 Parsed plan into JSON with {len(final_actions)} steps.")

        return f"```json\n{json_output}\n```"


class ActionSequencerLLMP:
    """
    Orchestrates the LLM+P pipeline using a LangGraph-based self-correcting loop
    for robust PDDL generation.
    """
    
    def __init__(self, planner_executable_path: str):
        self.pddl_generator = LLMToPDDLGenerator()
        self.planner = ClassicalPlanner(planner_executable_path)
        self.parser = PlanParser()
        self.domain_pddl_path = Path(__file__).parent / "domain.pddl"
        self.domain_predicates = self._load_domain_predicates()
        # Telemetry
        self.last_trace: list[dict] = []

        # Compile the graph
        self.graph = self._build_graph()
        print("🚀 LLM+P Action Sequencer initialized successfully!")

    def _load_domain_predicates(self) -> set:
        """Loads valid predicate names from the domain.pddl file for validation."""
        with open(self.domain_pddl_path, 'r') as f:
            content = f.read()
        
        # Extract predicates from (:predicates ... ) section - match until next closing paren at same level
        predicates_match = re.search(r'\(:predicates\s+(.*?)\n\s*\)', content, re.DOTALL)
        if predicates_match:
            predicates_text = predicates_match.group(1)
            # Find predicate names like (handempty ?c) or (at ?c - character ?loc - object)
            predicates = re.findall(r'\(\s*([a-z_]+)\s+\?[^)]+\)', predicates_text)
            found_predicates = set(predicates)
            print(f"  🔍 Loaded domain predicates: {sorted(found_predicates)}")
            if found_predicates:
                return found_predicates
        
        # Fallback to manual list if parsing fails
        fallback = {'handempty', 'holding', 'at', 'is_open', 'is_closed', 'is_on', 'is_off', 'is_plugged_in', 'on_top', 'inside'}
        print(f"  ⚠️ Using fallback predicates: {sorted(fallback)}")
        return fallback

    # --- GRAPH NODES ---

    def _node_generate_pddl(self, state: GraphState) -> dict:
        """Node to generate the initial PDDL code."""
        print("--- Node: Generating initial PDDL ---")
        pddl_code = self.pddl_generator.generate(state['eai_prompt'])
        # Trace
        try:
            self.last_trace.append({
                "node": "generate",
                "attempt": state.get('retry_count', 0) + 1,
                "pddl_length": len(pddl_code) if pddl_code else 0,
            })
        except Exception:
            pass
        return {"pddl_code": pddl_code, "retry_count": 1}

    def _node_validate_pddl(self, state: GraphState) -> dict:
        print("--- Node: Validating PDDL ---")
        pddl_code = state['pddl_code']
        errors = []

        if not pddl_code:
            errors.append("LLM returned empty PDDL code after cleaning.")
            return {"validation_errors": errors}

        # --- NEW: Syntax Validation (run this first!) ---
        if pddl_code.count("(") != pddl_code.count(")"):
            errors.append(f"Syntax Error: Unbalanced parentheses. Found {pddl_code.count('(')} opening and {pddl_code.count(')')} closing brackets.")
            # If parentheses are unbalanced, no other validation makes sense.
            return {"validation_errors": errors}

        # --- Standard Validation Logic ---
        try:
            m_objs = re.search(r"\(:objects\s*(.*?)\)", pddl_code, re.DOTALL)
            if m_objs and m_objs.group(1):
                declared_objects_str = m_objs.group(1)
                declared_objects = set(d for d in re.split(r"\s+", declared_objects_str) if d and d not in {'-','object','character'})
            else:
                declared_objects = set()
                errors.append("Missing or empty :objects section.")

            # Type sanity: ensure character is correctly typed as 'character'
            if m_objs:
                objs_block = m_objs.group(1)
                # Quick checks on typing of 'character'
                has_character = re.search(r"\bcharacter\b", objs_block) is not None
                correct_typed_character = re.search(r"\bcharacter\s*-\s*character\b", objs_block) is not None
                wrong_typed_character = re.search(r"\bcharacter\s*-\s*object\b", objs_block) is not None
                if not has_character:
                    errors.append("Missing 'character' in :objects section.")
                elif not correct_typed_character:
                    errors.append("'character' must be declared with type 'character' (e.g., 'character - character').")
                if wrong_typed_character:
                    errors.append("Invalid typing: 'character - object'. Should be 'character - character'.")

            # Only validate facts from (:init ...) and (:goal ...) sections to avoid parsing header tokens
            used_entities = []
            init_facts = []
            init_match = re.search(r"\(:init\s*(.*?)\)\s*\(:goal", pddl_code, re.DOTALL | re.IGNORECASE)
            if not init_match:
                init_match = re.search(r"\(:init\s*(.*?)\)\s*\)", pddl_code, re.DOTALL | re.IGNORECASE)

            if init_match:
                init_block = init_match.group(1)
                # Find all tokens within the init block
                for pred_match in re.finditer(r"\(([\w-]+)\s*([^)]*)\)", init_block):
                    pred, args_str = pred_match.group(1), pred_match.group(2)
                    used_entities.append((pred, args_str))
                    init_facts.append((pred, args_str))
            else:
                errors.append("Missing :init section.")

            goal_match = re.search(r"\(:goal\s*\(and\s*(.*?)\)\s*\)", pddl_code, re.DOTALL | re.IGNORECASE)
            goal_facts = []
            if goal_match:
                goal_block = goal_match.group(1)
                # Find all tokens within the goal block
                for pred_match in re.finditer(r"\(([\w-]+)\s*([^)]*)\)", goal_block):
                    pred, args_str = pred_match.group(1), pred_match.group(2)
                    used_entities.append((pred, args_str))
                    goal_facts.append((pred, args_str))
            else:
                errors.append("Missing :goal section.")

            # Basic validation: check that used objects exist in declared objects
            for pred, args_str in used_entities:
                # Check for valid predicates
                if pred.lower() not in self.domain_predicates:
                     errors.append(f"Undeclared predicate used: {pred}")
                
                args = [a for a in re.split(r"\s+", args_str.strip()) if a]
                for a in args:
                    if a not in declared_objects and a != 'character':
                        errors.append(f"Undeclared object used in predicate '{pred}': {a}")

            # Domain-specific feasibility checks (prevent unsolvable goals)
            # Helper to find unary facts like (is_closed X) in a list of facts
            def has_unary(facts: list[tuple[str, str]], name: str, obj: str) -> bool:
                for _pred, _args in facts:
                    if _pred.lower() == name and _args.strip() == obj:
                        return True
                return False

            # Parse convenient sets for init facts
            init_unaries = {}
            for _pred, _args in init_facts:
                args = [a for a in re.split(r"\s+", _args.strip()) if a]
                if len(args) == 1:
                    init_unaries.setdefault(_pred.lower(), set()).add(args[0])

            goal_unaries = {}
            for _pred, _args in goal_facts:
                args = [a for a in re.split(r"\s+", _args.strip()) if a]
                if len(args) == 1:
                    goal_unaries.setdefault(_pred.lower(), set()).add(args[0])

            # If goal requires (is_closed X), then init must contain either (is_closed X) or (is_open X)
            for obj in goal_unaries.get('is_closed', set()):
                if obj not in init_unaries.get('is_closed', set()) and obj not in init_unaries.get('is_open', set()):
                    errors.append(f"Unsolvable goal under current domain: goal requires (is_closed {obj}) but :init has neither (is_closed {obj}) nor (is_open {obj}).")

            # If goal requires (is_on X), ensure init has required preconditions for SWITCHON
            for obj in goal_unaries.get('is_on', set()):
                if obj not in init_unaries.get('is_off', set()):
                    errors.append(f"Goal requires (is_on {obj}) but :init is missing (is_off {obj}) needed for SWITCHON.")
                if obj not in init_unaries.get('is_plugged_in', set()):
                    errors.append(f"Goal requires (is_on {obj}) but :init is missing (is_plugged_in {obj}) needed for SWITCHON.")

            # Ensure there is exactly one character declared correctly
            # If multiple 'character' tokens appear in objects without proper typing, flag it
            if m_objs:
                char_tokens = re.findall(r"\bcharacter\b", m_objs.group(1))
                if len(char_tokens) == 0:
                    errors.append("No 'character' declared in :objects section.")

            # Essential init checks: (handempty character) and (at character <loc>)
            init_has_handempty = any(p.lower() == 'handempty' and args_str.strip() == 'character' for p, args_str in init_facts)
            if not init_has_handempty:
                errors.append("Missing `(handempty character)` in :init.")
            # Filter only (at character ...) facts, allow (at object ...) facts for other objects
            init_at_character_matches = [args_str.strip() for p, args_str in init_facts 
                                       if p.lower() == 'at' and args_str.strip().startswith('character')]
            if len(init_at_character_matches) == 0:
                errors.append("Missing `(at character <loc>)` in :init.")
            elif len(init_at_character_matches) > 1:
                errors.append("Multiple `(at character <loc>)` facts found in :init. There must be exactly one.")
            else:
                at_args = init_at_character_matches[0].split()
                if len(at_args) != 2 or at_args[0] != 'character':
                    errors.append("`(at character <loc>)` malformed. Expected exactly two args: `character` and a declared location.")
                else:
                    at_loc = at_args[1]
                    if at_loc not in declared_objects:
                        errors.append(f"`(at character {at_loc})` location must be declared in :objects.")
        
        except Exception as e:
            errors.append(f"Core validation failed with an exception: {e}")
        
        # --- Targeted Auto-Fix: inject minimal missing :init facts for known solvability issues ---
        try:
            fixes_applied = []
            missing_facts = []
            remaining_errors = []
            # Work on a copy of errors to avoid modifying while iterating
            for err in errors:
                m1 = re.search(r"goal requires \(is_closed\s+([\w\-]+)\).*", err)
                if m1:
                    obj = m1.group(1)
                    fact = f"(is_closed {obj})"
                    if fact not in [f for f in missing_facts]:
                        missing_facts.append(fact)
                        fixes_applied.append(f"added {fact} to :init")
                    continue
                m2 = re.search(r"Goal requires \(is_on\s+([\w\-]+)\).*missing \(is_off\s+\1\).*", err)
                    
                if m2:
                    obj = m2.group(1)
                    fact = f"(is_off {obj})"
                    if fact not in missing_facts:
                        missing_facts.append(fact)
                        fixes_applied.append(f"added {fact} to :init")
                    continue
                m3 = re.search(r"Goal requires \(is_on\s+([\w\-]+)\).*missing \(is_plugged_in\s+\1\).*", err)
                if m3:
                    obj = m3.group(1)
                    fact = f"(is_plugged_in {obj})"
                    if fact not in missing_facts:
                        missing_facts.append(fact)
                        fixes_applied.append(f"added {fact} to :init")
                    continue
                # keep other errors
                remaining_errors.append(err)

            if missing_facts and init_match:
                # Rebuild the init block by appending missing facts at the end
                full_match = init_match.group(0)  # '(:init ... ) (:goal'
                init_content = init_match.group(1)
                # Ensure spacing/newlines
                augmented = init_content.rstrip() + "\n    " + "\n    ".join(missing_facts) + "\n  "
                new_full = "(:init\n  " + augmented + ") (:goal"
                pddl_code = pddl_code.replace(full_match, new_full, 1)
                state['pddl_code'] = pddl_code
                errors = remaining_errors
                if fixes_applied:
                    print("  🛠️ Auto-fixed :init facts: " + "; ".join(fixes_applied))
        except Exception as _af_e:
            print(f"  ⚠️ Auto-fix pass skipped due to error: {_af_e}")

        # --- Targeted Auto-Fix: declare missing objects in :objects ---
        try:
            # Build set of used object tokens from all predicates (excluding 'character')
            used_tokens = set()
            for pred, args_str in used_entities:
                args = [a for a in re.split(r"\s+", args_str.strip()) if a]
                for a in args:
                    if a != 'character':
                        used_tokens.add(a)

            missing_objects = sorted(list(used_tokens - declared_objects))
            if missing_objects:
                # Rebuild :objects block with proper typing
                objects_line = (" ".join(sorted(list((declared_objects | set(missing_objects)) - {'character'}))) + " - object") if (declared_objects or missing_objects) else ""
                new_objs_block = "(:objects\n    " + (objects_line + "\n    " if objects_line else "") + "character - character\n  )"

                if m_objs:
                    pddl_code = pddl_code.replace(m_objs.group(0), new_objs_block, 1)
                else:
                    # Insert after (:domain ...)
                    m_domain = re.search(r"\(:domain\s+[^\)]+\)", pddl_code, re.IGNORECASE)
                    if m_domain:
                        pddl_code = pddl_code.replace(m_domain.group(0), m_domain.group(0) + "\n  " + new_objs_block, 1)
                    else:
                        # Fallback: insert after (define ...)
                        m_define = re.search(r"\(define\s*\(problem[^\)]*\)\s*", pddl_code, re.IGNORECASE)
                        if m_define:
                            idx = pddl_code.find(m_define.group(0)) + len(m_define.group(0))
                            pddl_code = pddl_code[:idx] + "\n  " + new_objs_block + pddl_code[idx:]

                state['pddl_code'] = pddl_code
                # Drop undeclared object errors as we've declared them now
                errors = [e for e in errors if 'Undeclared object used in predicate' not in e and 'location must be declared' not in e]
                print(f"  🛠️ Auto-fixed :objects by adding missing: {', '.join(missing_objects[:8])}{'...' if len(missing_objects)>8 else ''}")
        except Exception as _af2_e:
            print(f"  ⚠️ Auto-fix objects pass skipped due to error: {_af2_e}")

        return {"validation_errors": list(set(errors)), "pddl_code": pddl_code}

    def _node_correct_pddl(self, state: GraphState) -> dict:
        """Node to ask the LLM to correct the PDDL based on errors."""
        print(f"--- Node: Correcting PDDL (Attempt {state['retry_count']}) ---")
        corrected_pddl = self.pddl_generator.generate_corrected(
            state['pddl_code'], 
            state['validation_errors']
        )
        try:
            self.last_trace.append({
                "node": "correct",
                "attempt": state['retry_count'],
                "errors_sample": state['validation_errors'][:3] if state.get('validation_errors') else [],
                "pddl_length": len(corrected_pddl) if corrected_pddl else 0,
            })
        except Exception:
            pass
        return {"pddl_code": corrected_pddl, "retry_count": state['retry_count'] + 1}

    # --- CONDITIONAL EDGE ---
    
    def _should_continue_or_end(self, state: GraphState) -> str:
        """Determines the next step after validation."""
        if state['validation_errors']:
            if state['retry_count'] >= 3:
                print("--- Condition: Max retries reached. END. ---")
                return "end"
            else:
                print("--- Condition: PDDL invalid. Route to CORRECT. ---")
                return "correct"
        else:
            print("--- Condition: PDDL valid. Route to END. ---")
            return "end"

    # --- GRAPH ASSEMBLY ---
            
    def _build_graph(self) -> StateGraph:
        """Compiles the complete LangGraph workflow."""
        workflow = StateGraph(GraphState)

        workflow.add_node("generate", self._node_generate_pddl)
        workflow.add_node("validate", self._node_validate_pddl)
        workflow.add_node("correct", self._node_correct_pddl)

        workflow.set_entry_point("generate")
        
        workflow.add_edge("generate", "validate")
        workflow.add_conditional_edges(
            "validate",
            self._should_continue_or_end,
            {"correct": "correct", "end": END}
        )
        workflow.add_edge("correct", "validate")
        
        return workflow.compile()

    # --- MAIN PUBLIC METHOD ---

    def get_raw_response(self, llm_prompt_text: str) -> str:
        """The main entry point that runs the graph and the rest of the pipeline."""
        problem_pddl_path = Path("problem.pddl").resolve()
        
        print("🔄 Starting LLM+P pipeline...")
        # Reset trace per call
        self.last_trace = []
        
        initial_state = {
            "eai_prompt": llm_prompt_text,
            "pddl_code": None,
            "validation_errors": None,
            "retry_count": 0,
            "domain_predicates": self.domain_predicates,
        }
        
        # Run the graph
        final_state = self.graph.invoke(initial_state)

        # Check if we have valid PDDL
        if final_state.get('validation_errors'):
            error_message = f"LLM failed to generate valid PDDL after {final_state['retry_count']} attempts. Errors: {'; '.join(final_state['validation_errors'])}"
            print(f"  ❌ LLM+P pipeline failed: {error_message}")
            try:
                self.last_trace.append({
                    "phase": "graph_end",
                    "status": "invalid_pddl",
                    "attempts": final_state.get('retry_count'),
                    "errors_count": len(final_state.get('validation_errors') or []),
                })
            except Exception:
                pass
            return f"```json\n{{\"error\": \"{error_message}\"}}\n```"
            
        valid_pddl_code = final_state['pddl_code']
        
        # Save PDDL to file
        with open(problem_pddl_path, "w") as f:
            f.write(valid_pddl_code)
        print(f"  💾 Saved PDDL problem to: {problem_pddl_path}")
        # Also write a persistent debug copy (do not remove) for inspection when the planner/translator fails
        debug_path = Path("problem_debug_raw.pddl").resolve()
        try:
            with open(debug_path, "w", encoding="utf-8") as df:
                df.write(valid_pddl_code)
            print(f"  🐞 Wrote debug PDDL copy to: {debug_path}")
        except Exception:
            print("  ⚠️ Could not write debug PDDL copy")
            
        try:
            # Run the classical planner
            plan_file_path = self.planner.solve(str(self.domain_pddl_path), str(problem_pddl_path))
            try:
                # Record planner outcome
                with open(plan_file_path, 'r') as pf:
                    lines = pf.readlines()
                self.last_trace.append({
                    "phase": "planner",
                    "status": "solved",
                    "plan_lines": len(lines),
                })
            except Exception:
                pass
            
            # Parse the plan to JSON (use the same prompt text to extract object IDs)
            final_output = self.parser.parse_to_final_json(plan_file_path, llm_prompt_text)
            try:
                # Attempt to count actions for list-of-steps format
                import json as _json
                import re as _re
                m = _re.search(r"```json\n(.*)\n```", final_output, _re.DOTALL)
                payload = m.group(1) if m else final_output
                data = _json.loads(payload)
                if isinstance(data, list):
                    actions_count = len(data)
                elif isinstance(data, dict) and "actions" in data:
                    actions_count = len(data.get("actions", []))
                else:
                    actions_count = None
                self.last_trace.append({
                    "phase": "parse",
                    "status": "ok",
                    "actions_count": actions_count,
                })
            except Exception:
                pass
            
            print("✅ LLM+P pipeline completed successfully!")
            return final_output
            
        except Exception as e:
            print(f"  ❌ LLM+P pipeline failed: {e}")
            try:
                self.last_trace.append({
                    "phase": "planner_or_parse",
                    "status": "error",
                    "error": str(e),
                })
            except Exception:
                pass
            return f"```json\n{{\"error\": \"Planner or Parser failed: {e}\"}}\n```"
        finally:
            # Cleanup temporary files
            if problem_pddl_path.exists():
                os.remove(problem_pddl_path)
                print(f"  🧹 Cleaned up: {problem_pddl_path}")
            
            plan_file = Path("sas_plan").resolve()
            if plan_file.exists():
                os.remove(plan_file)
                print(f"  🧹 Cleaned up: {plan_file}")