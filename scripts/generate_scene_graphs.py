#!/usr/bin/env python3
"""
Generator script for creating complete scene graph JSON files from the VirtualHome simulator.

This script MUST be run from the Python environment where `virtualhome` is installed
(e.g., env_for_vh/vh_env), as it directly interacts with the UnityCommunication API.

Workflow:
1. Initializes the simulator.
2. Finds all task prompts from the eai-eval dataset.
3. For each task, it finds the initial state definition (placeholder for now).
4. It sets up the scene in the simulator (currently: reset to a known scene).
5. It captures the resulting scene graph.
6. It saves the graph to a JSON file for the planning agent to use later.
"""
import json
import argparse
from pathlib import Path
import sys
import time
from typing import List
import importlib.util
import importlib

# Add project root to path for local imports
sys.path.append(str(Path(__file__).resolve().parent.parent))

# Try to import project settings, but gracefully fallback to local ./data paths if unavailable
try:
    from src.config import settings as project_settings  # type: ignore
except Exception:
    project_settings = None


def _import_unity_communication():
    """Import UnityCommunication from VirtualHome, with robust fallbacks.

    Some VirtualHome builds ship the module tree as
    `virtualhome/simulation/unity_simulator/...`, while their `virtualhome/__init__.py`
    tries to import a top-level package `unity_simulator`, which may not exist.
    This fallback locates the installed files and imports `comm_unity.py` directly
    to avoid the broken top-level import.
    """
    e1 = e2 = e3 = None
    # 1) Preferred: package root export (may fail if __init__ imports top-level unity_simulator)
    try:
        from virtualhome import UnityCommunication  # type: ignore
        return UnityCommunication
    except Exception as ex:
        e1 = ex

    # 2) Try namespaced path (will still execute virtualhome.__init__ and can fail the same way)
    try:
        from virtualhome.simulation.unity_simulator import UnityCommunication  # type: ignore
        return UnityCommunication
    except Exception as ex:
        e2 = ex

    # 3) Try top-level package variant
    try:
        from unity_simulator.comm_unity import UnityCommunication  # type: ignore
        return UnityCommunication
    except Exception as ex:
        e3 = ex

    # 4) Direct file import: locate installed virtualhome path and load comm_unity.py bypassing __init__
    try:
        spec_vh = importlib.util.find_spec("virtualhome")
        if spec_vh and spec_vh.submodule_search_locations:
            base_dir = Path(list(spec_vh.submodule_search_locations)[0])
            sim_dir = base_dir / "simulation"
            us_dir = sim_dir / "unity_simulator"
            comm_file = us_dir / "comm_unity.py"

            # Option A: add `.../virtualhome/simulation` to sys.path and import as top-level `unity_simulator`
            if us_dir.is_dir():
                sim_dir_str = str(sim_dir)
                if sim_dir_str not in sys.path:
                    sys.path.insert(0, sim_dir_str)
                try:
                    from unity_simulator.comm_unity import UnityCommunication  # type: ignore
                    return UnityCommunication
                except Exception:
                    pass

            # Option B: load the file directly
            if comm_file.exists():
                module_name = "vh_unity_comm_unity"
                spec = importlib.util.spec_from_file_location(module_name, str(comm_file))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
                    if hasattr(mod, "UnityCommunication"):
                        return getattr(mod, "UnityCommunication")
    except Exception as e4:
        # Will fall through to fatal error below including e4 in diagnostics
        e4_msg = str(e4)
    else:
        e4_msg = "(no additional error)"

    print("FATAL ERROR: Could not import UnityCommunication from VirtualHome.")
    print(f"  Attempt 1 (virtualhome): {e1}")
    print(f"  Attempt 2 (virtualhome.simulation.unity_simulator): {e2}")
    print(f"  Attempt 3 (unity_simulator.comm_unity): {e3}")
    print(f"  Attempt 4 (direct file import): {e4_msg}")
    print("Please run this script from your dedicated VirtualHome environment (e.g., env_for_vh/vh_env),\n"
          "and ensure the 'virtualhome' package is installed. If this error persists, the package layout\n"
          "likely exposes 'unity_simulator' only under 'virtualhome/simulation'; this script now attempts\n"
          "to handle that automatically.")
    sys.exit(1)


def find_task_ids(prompts_dir: Path) -> List[str]:
    """Read helm_prompt.json and return all task identifiers."""
    prompts_file = prompts_dir / "helm_prompt.json"
    if not prompts_file.exists():
        raise FileNotFoundError(f"EAI prompt file not found at {prompts_file}")
    with prompts_file.open("r", encoding="utf-8") as f:
        tasks = json.load(f)
    return [t["identifier"] for t in tasks]


def find_init_script_from_prompt(prompt_text: str) -> List[str]:
    """
    Parses an init action script from the prompt if available.
    NOTE: Placeholder. Current implementation resets the scene instead of executing a script.
    """
    return []


def main():
    parser = argparse.ArgumentParser(description="Generate scene graph JSONs from VirtualHome simulator.")
    parser.add_argument("--limit", type=int, default=-1, help="Limit the number of scenes to generate.")
    parser.add_argument("--scene", type=int, default=1, help="VirtualHome scene index to load (default: 1).")
    parser.add_argument("--executable", type=str, default=None, help="Path to the Unity executable (optional, system-dependent).")
    parser.add_argument("--port", type=int, default=None, help="Port for UnityCommunication (optional).")
    parser.add_argument("--module", type=str, choices=["goal_interpretation", "subgoal_decomposition"], default="goal_interpretation", help="Which module's prompts to read task IDs from (default: goal_interpretation).")
    parser.add_argument("--prompts-dir", type=str, default=None, help="Override prompts directory path (expects a folder containing helm_prompt.json).")
    args = parser.parse_args()

    # --- 1. Setup Paths ---
    if project_settings is not None:
        data_root = project_settings.PROMPTS_DIR
    else:
        # Fallback to repository-local data directory
        data_root = Path(__file__).resolve().parent.parent / "data"

    # Resolve prompts directory: explicit override wins; otherwise pick by module
    if args.prompts_dir:
        prompts_dir = Path(args.prompts_dir)
    else:
        if args.module == "goal_interpretation":
            # data/virtualhome/goal_interpretation
            prompts_dir = data_root / "virtualhome" / "goal_interpretation"
        elif args.module == "subgoal_decomposition":
            # data/subgoal_decomposition/virtualhome/subgoal_decomposition
            prompts_dir = data_root / "subgoal_decomposition" / "virtualhome" / "subgoal_decomposition"
        else:
            # Fallback to previous behavior
            prompts_dir = data_root / "virtualhome" / args.module
    # Write outputs under project data dir
    output_dir = data_root / "virtualhome" / "source_tasks"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"🔍 Reading task IDs from: {prompts_dir}")
    print(f"💾 Scene graphs will be saved to: {output_dir}")

    # --- 2. Load Task IDs ---
    task_ids = find_task_ids(prompts_dir)
    if args.limit > 0:
        task_ids = task_ids[: args.limit]
        print(f"⚠️  Limiting generation to {args.limit} tasks.")

    # --- 3. Initialize and Run Simulator ---
    UnityCommunication = _import_unity_communication()
    comm = None
    try:
        print("🔌 Starting VirtualHome simulator...")
        # Initialize with optional executable and port if provided
        if args.executable and args.port:
            comm = UnityCommunication(file_name=args.executable, port=str(args.port))
        elif args.executable:
            comm = UnityCommunication(file_name=args.executable)
        elif args.port:
            comm = UnityCommunication(port=str(args.port))
        else:
            comm = UnityCommunication()

        for i, task_id in enumerate(task_ids):
            output_file = output_dir / f"{task_id}.json"
            if output_file.exists():
                print(f"--- [{i+1}/{len(task_ids)}] SKIPPING Task {task_id} (file already exists) ---")
                continue

            print(f"--- [{i+1}/{len(task_ids)}] Processing Task {task_id} ---")

            # Reset to a clean known scene. If you have per-task init scripts,
            # execute them here after reset to arrange objects as required.
            ok = comm.reset(args.scene)
            if not ok:
                print(f"  ❌ Reset failed for scene {args.scene} (task {task_id})")
                continue

            # Get the scene graph
            # API returns (success: bool, graph: dict)
            success, scene_graph = comm.environment_graph()
            if not success:
                print(f"  ❌ Failed to get scene graph for task {task_id}")
                continue

            final_output = {"scene_graph": scene_graph}

            with output_file.open("w", encoding="utf-8") as f:
                json.dump(final_output, f, indent=4)
            print(f"  ✅ Saved scene graph to {output_file}")

            time.sleep(0.4)  # small delay between scenes

    except Exception as e:
        print(f"\nAn error occurred: {e}")
    finally:
        if comm is not None:
            print("🔌 Closing simulator connection.")
            try:
                comm.close()
            except Exception:
                pass

    print("\n🎉 Scene graph generation complete!")


if __name__ == "__main__":
    main()
