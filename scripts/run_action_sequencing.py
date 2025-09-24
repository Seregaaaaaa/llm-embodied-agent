#!/usr/bin/env python3
"""
Main script for Module 3: Action Sequencing.
This script can run different methods (few_shot, react, llm_p) to generate
and package results for eai-eval.
"""
import argparse
import json
from pathlib import Path
import time
import sys

# Ensure project root on sys.path for absolute imports (src.*)
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config import settings
from src.utils.data_loader import load_prompts_data, load_task_json
from src.utils.scene_parser import filter_and_format_scene_for_prompt, get_initial_and_goal_states_from_prompt
from src.llm_modules.action_sequencing.few_shot.action_sequencer_fs import ActionSequencerFewShot
# Placeholder for future imports
# from src.llm_modules.action_sequencing.react.action_sequencer_react import ActionSequencerReAct
from src.llm_modules.action_sequencing.llm_p.action_sequencer_llmp import ActionSequencerLLMP
from src.schemas.action_sequencing_schemas import ActionSequenceLLMOutput

def main():
    """Main execution function to run different action sequencing methods."""
    parser = argparse.ArgumentParser(description="Generate and package results for Action Sequencing.")
    parser.add_argument(
        "--method", 
        type=str, 
        required=True, 
        choices=['few_shot', 'react', 'llm_p'], 
        help="The method to use for action sequencing."
    )
    parser.add_argument("--limit", type=int, default=-1, help="Limit the number of tasks to process.")
    parser.add_argument("--file_name", type=str, default="my_agent", help="Basename for the output file.")
    args = parser.parse_args()

    # --- 1. Setup ---
    prompts_dir = settings.PROMPTS_DIR / "action_sequencing" / "virtualhome" / "action_sequencing"
    final_output_dir = settings.RESULTS_DIR / "virtualhome" / "action_sequencing"
    final_output_file = final_output_dir / f"{args.file_name}_{args.method}_outputs.json"
    meta_output_file = final_output_dir / f"{args.file_name}_{args.method}_meta.json"
    traces_output_file = final_output_dir / f"{args.file_name}_{args.method}_traces.json"
    # Source tasks JSONs (VirtualHome scene graphs)
    source_tasks_dir = settings.PROMPTS_DIR / "virtualhome" / "source_tasks"
    
    final_output_dir.mkdir(parents=True, exist_ok=True)

    print(f"🔧 Method selected: {args.method}")
    print(f"📁 Loading prompts from: {prompts_dir}")
    print(f"🎯 Final results will be saved to: {final_output_file}")
    
    # --- 2. Load Data and Initialize Selected Module ---
    try:
        prompts = load_prompts_data(prompts_dir)
    except FileNotFoundError as e:
        print(f"❌ ERROR: Could not load prompts data. {e}")
        sys.exit(1)

    # DEFINE THE PATH TO YOUR fast-downward.py EXECUTABLE (resolved relative to repo root)
    PLANNER_PATH = project_root / "downward" / "fast-downward.py"
    if not PLANNER_PATH.exists():
        print(f"❌ FATAL ERROR: fast-downward.py not found at {PLANNER_PATH}")
        print("   Please ensure the 'downward' submodule/folder is available and path is correct.")
        sys.exit(1)

    sequencer = None
    if args.method == 'few_shot':
        sequencer = ActionSequencerFewShot()
    elif args.method == 'react':
        # sequencer = ActionSequencerReAct() # <-- To be implemented
        print("❌ ERROR: 'react' method is not yet implemented.")
        sys.exit(1)
    elif args.method == 'llm_p':
        sequencer = ActionSequencerLLMP(planner_executable_path=str(PLANNER_PATH))

    tasks_to_process = list(prompts.keys())
    if args.limit > 0:
        tasks_to_process = tasks_to_process[:args.limit]
        print(f"⚠️  Limiting processing to the first {args.limit} tasks.")

    # --- 3. Main Processing Loop ---
    packaged_results = []
    traces = []
    total_runtime_sec = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    total_tokens = 0
    per_task_meta = []
    total_tasks = len(tasks_to_process)
    
    for i, task_id in enumerate(tasks_to_process):
        print(f"\n--- [Processing Task {i+1}/{total_tasks}] ID: {task_id} ---")
        try:
            t0 = time.time()
            # Step A: Load the base prompt text
            base_prompt_text = prompts[task_id]
            
            # Step B: Load the full source JSON for the task
            task_json_data = load_task_json(task_id)
            
            # Step C: Extract initial and goal states from the base prompt for action_sequencing format
            initial_states_str = ""
            goal_states_str = ""
            
            # Extract current environment section
            try:
                current_env_start = base_prompt_text.find("The current environment state is")
                node_goals_start = base_prompt_text.find("Node goals are:")
                if current_env_start != -1 and node_goals_start != -1:
                    initial_states_str = base_prompt_text[current_env_start:node_goals_start].strip()
            except:
                pass
            
            # Extract all goals sections
            try:
                node_goals_start = base_prompt_text.find("Node goals are:")
                edge_goals_start = base_prompt_text.find("Edge goals are:")
                action_goals_start = base_prompt_text.find("Action goals are:")
                
                if node_goals_start != -1 and edge_goals_start != -1:
                    node_goals_str = base_prompt_text[node_goals_start:edge_goals_start].strip()
                else:
                    node_goals_str = ""
                
                if edge_goals_start != -1 and action_goals_start != -1:
                    edge_goals_str = base_prompt_text[edge_goals_start:action_goals_start].strip()
                else:
                    edge_goals_str = ""
                
                goal_states_str = f"{node_goals_str}\n{edge_goals_str}".strip()
            except:
                pass

            # Step D: Filter and format the scene into a compact context block
            filtered_context = filter_and_format_scene_for_prompt(
                task_json_data, initial_states_str, goal_states_str
            )
            
            # Step E: Create the final, enriched prompt
            enriched_prompt = f"{base_prompt_text}\n\n{filtered_context}"
            
            # Step F: Pass this enriched prompt to the sequencer
            raw_llm_output = sequencer.get_raw_response(enriched_prompt)
            dt = time.time() - t0
            total_runtime_sec += dt
            usage = getattr(sequencer, 'last_usage', None)
            input_tok = output_tok = total_tok = None
            if isinstance(usage, dict):
                input_tok = usage.get('input_tokens') or usage.get('inputTokens')
                output_tok = usage.get('output_tokens') or usage.get('outputTokens')
                total_tok = usage.get('total_tokens') or usage.get('totalTokens')
                for v, acc in ((input_tok, 'total_input_tokens'), (output_tok, 'total_output_tokens'), (total_tok, 'total_tokens')):
                    if isinstance(v, int):
                        if acc == 'total_input_tokens':
                            total_input_tokens += v
                        elif acc == 'total_output_tokens':
                            total_output_tokens += v
                        elif acc == 'total_tokens':
                            total_tokens += v
            
            # Schema validation (best-effort)
            schema_valid = False
            validation_error = None
            try:
                import re as _re
                import json as _json
                m = _re.search(r"```json\n(.*)\n```", raw_llm_output, _re.DOTALL)
                payload = m.group(1) if m else raw_llm_output
                data = _json.loads(payload)
                ActionSequenceLLMOutput.from_unknown(data)
                schema_valid = True
            except Exception as ve:
                validation_error = str(ve)

            packaged_results.append({
                "identifier": task_id,
                "llm_output": raw_llm_output
            })
            per_task_meta.append({
                "identifier": task_id,
                "runtime_sec": round(dt, 3),
                "input_tokens": input_tok,
                "output_tokens": output_tok,
                "total_tokens": total_tok,
                "schema_valid": schema_valid,
                "validation_error": validation_error,
            })
            # traces
            task_trace = getattr(sequencer, 'last_trace', None)
            if task_trace:
                traces.append({
                    "identifier": task_id,
                    "trace": task_trace,
                    "method": args.method,
                })
            
        except Exception as e:
            print(f"❌ ERROR processing {task_id}: {e}")
            packaged_results.append({
                "identifier": task_id,
                "llm_output": f"```json\n{{\"error\": \"Failed to process task: {e}\"}}\n```"
            })
            per_task_meta.append({
                "identifier": task_id,
                "runtime_sec": None,
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "error": str(e),
            })
            task_trace = getattr(sequencer, 'last_trace', None)
            if task_trace:
                traces.append({
                    "identifier": task_id,
                    "trace": task_trace,
                    "method": args.method,
                    "error": str(e)
                })
        
        time.sleep(1.2) # Slightly longer delay for potentially more complex generation

    # --- 4. Save Final Output File ---
    with open(final_output_file, 'w', encoding='utf-8') as f:
        json.dump(packaged_results, f, indent=4)

    # --- 5. Save Meta and Traces ---
    meta_payload = {
        "file": str(final_output_file),
        "method": args.method,
        "tasks": len(packaged_results),
        "total_runtime_sec": round(total_runtime_sec, 3),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_tokens": total_tokens,
        "per_task": per_task_meta,
    }
    with open(meta_output_file, 'w', encoding='utf-8') as mf:
        json.dump(meta_payload, mf, indent=4)

    with open(traces_output_file, 'w', encoding='utf-8') as tf:
        json.dump(traces, tf, indent=2)

    print(f"\n{'='*60}")
    print("🎉 Process complete!")
    print(f"✅ Final evaluation file created: {final_output_file}")
    print(f"   Run eai-eval for action_sequencing using the results in {final_output_dir}")
    print(f"🧾 Meta saved: {meta_output_file}")
    print(f"🪵 Traces saved: {traces_output_file}")

if __name__ == "__main__":
    main()