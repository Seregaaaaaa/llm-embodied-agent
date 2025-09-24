#!/usr/bin/env python3
"""
Final script for Module 2: Subgoal Decomposition.
This script generates raw LLM responses for each task and packages them
into a single file in the correct format and location for eai-eval.
"""
import argparse
import json
from pathlib import Path
import time
import sys

# Add project root to path to allow absolute imports
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config import settings
from src.llm_modules.subgoal_decomposition.subgoal_decomposer import SubgoalDecomposer
from src.schemas.subgoal_schemas import SubgoalDecompositionLLMOutput
from src.utils.data_loader import load_prompts_data, load_task_json
from src.utils.scene_parser import filter_and_format_scene_for_prompt, get_initial_and_goal_states_from_prompt

def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Generate and package results for Subgoal Decomposition.")
    parser.add_argument("--limit", type=int, default=-1, help="Limit the number of tasks to process for testing.")
    parser.add_argument("--file_name", type=str, default="my_agent", help="Basename for the output file (without extension).")
    args = parser.parse_args()

    # --- 1. Setup Paths and Configuration ---
    # Use module-specific prompts directory (dataset layout: data/subgoal_decomposition/virtualhome/subgoal_decomposition)
    prompts_dir = settings.PROMPTS_DIR / "subgoal_decomposition" / "virtualhome" / "subgoal_decomposition"
    final_output_dir = settings.RESULTS_DIR / "virtualhome" / "subgoal_decomposition"
    final_output_file = final_output_dir / f"{args.file_name}_outputs.json"
    traces_output_file = final_output_dir / f"{args.file_name}_traces.json"
    
    final_output_dir.mkdir(parents=True, exist_ok=True)

    print(f"📁 Loading prompts from: {prompts_dir}")
    print(f"🎯 Final results will be saved to: {final_output_file}")
    
    # --- 2. Load Data and Initialize Modules ---
    try:
        prompts = load_prompts_data(prompts_dir)
    except FileNotFoundError as e:
        print(f"❌ ERROR: Could not load prompts data. {e}")
        sys.exit(1)
        
    decomposer = SubgoalDecomposer()
    
    tasks_to_process = list(prompts.keys())
    if args.limit > 0:
        tasks_to_process = tasks_to_process[:args.limit]
        print(f"⚠️  Limiting processing to the first {args.limit} tasks.")
    
    # --- 3. Main Processing Loop ---
    packaged_results = []
    traces = []
    total_runtime_sec = 0.0
    per_task_meta = []
    total_tasks = len(tasks_to_process)
    
    for i, task_id in enumerate(tasks_to_process):
        print(f"\n--- [Processing Task {i+1}/{total_tasks}] ID: {task_id} ---")
        try:
            # Step A: Load the base prompt from dataset
            base_prompt_text = prompts[task_id]

            # Step B: Load the full source JSON for the task
            task_json_data = load_task_json(task_id)
            
            # Step C: Extract initial and goal state strings to guide the filter
            initial_states_str, goal_states_str = get_initial_and_goal_states_from_prompt(base_prompt_text)
            
            # Step D: Filter and format the scene into a compact context block
            filtered_context = filter_and_format_scene_for_prompt(
                task_json_data, initial_states_str, goal_states_str
            )
            
            # Step E: Create the final, enriched prompt
            enriched_prompt = f"{base_prompt_text}\n\n{filtered_context}"

            # Step E: Pass the enriched prompt to the decomposer
            t0 = time.time()
            raw_llm_output = decomposer.get_raw_response(enriched_prompt)
            dt = time.time() - t0
            total_runtime_sec += dt

            # Try schema validation (best-effort)
            validated_ok = False
            validation_error = None
            try:
                import re as _re
                import json as _json
                m = _re.search(r"```json\n(.*)\n```", raw_llm_output, _re.DOTALL)
                payload = m.group(1) if m else raw_llm_output
                data = _json.loads(payload)
                SubgoalDecompositionLLMOutput.model_validate(data)
                validated_ok = True
            except Exception as ve:
                validation_error = str(ve)
            # Capture trace if available
            if getattr(decomposer, 'last_trace', None):
                traces.append({
                    "identifier": task_id,
                    "trace": decomposer.last_trace,
                })
            
            # Append the result in the required format for eai-eval
            packaged_results.append({
                "identifier": task_id,
                "llm_output": raw_llm_output
            })
            per_task_meta.append({
                "identifier": task_id,
                "runtime_sec": round(dt, 3),
                "schema_valid": validated_ok,
                "validation_error": validation_error,
            })
            

        except Exception as e:
            print(f"❌ ERROR processing {task_id}: {e}")
            # Still append an error record to maintain output structure
            packaged_results.append({
                "identifier": task_id,
                "llm_output": f"```json\n{{\"error\": \"Failed to process task: {e}\"}}\n```"
            })
            if getattr(decomposer, 'last_trace', None):
                traces.append({
                    "identifier": task_id,
                    "trace": decomposer.last_trace,
                    "error": str(e)
                })
        
        # Optional delay to avoid hitting API rate limits
        time.sleep(1)

    # --- 4. Save Final Output File ---
    with open(final_output_file, 'w', encoding='utf-8') as f:
        json.dump(packaged_results, f, indent=4)

    # --- 5. Save traces and meta files ---
    with open(traces_output_file, 'w', encoding='utf-8') as tf:
        json.dump(traces, tf, indent=2)

    meta_output_file = final_output_dir / f"{args.file_name}_meta.json"
    meta_payload = {
        "file": str(final_output_file),
        "tasks": len(packaged_results),
        "total_runtime_sec": round(total_runtime_sec, 3),
        "per_task": per_task_meta,
    }
    with open(meta_output_file, 'w', encoding='utf-8') as mf:
        json.dump(meta_payload, mf, indent=4)

    print(f"\n{'='*60}")
    print("🎉 Process complete!")
    print(f"✅ Final evaluation file created: {final_output_file}")
    print(f"🪵 Traces file created: {traces_output_file}")
    print(f"🧾 Meta saved: {meta_output_file}")
    print("   You can now run the eai-eval script for the subgoal_decomposition module.")

if __name__ == "__main__":
    main()