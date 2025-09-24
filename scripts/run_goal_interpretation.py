#!/usr/bin/env python3
"""
Финальный скрипт: генерирует сырые ответы и упаковывает их в ОДИН файл
в правильном формате и в правильном месте для eai-eval.
"""
import argparse
import json
from pathlib import Path
import time
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.config import settings
from src.llm_modules.goal_interpretation.few_shot.goal_interpreter import GoalInterpreterV2
from src.llm_modules.goal_interpretation.react import GoalInterpreterReAct
from src.utils.data_loader import load_prompts_data, load_task_json
from src.utils.scene_parser import filter_and_format_scene_for_prompt, get_initial_and_goal_states_from_prompt

def main():
    parser = argparse.ArgumentParser(description="Генерация и упаковка результатов для Goal Interpretation.")
    parser.add_argument("--limit", type=int, default=-1, help="Ограничить количество обрабатываемых задач.")
    parser.add_argument("--file_name", type=str, default="my_agent", help="Имя выходного файла (без расширения). По умолчанию: my_agent")
    parser.add_argument("--method", type=str, choices=["few_shot", "react"], default="few_shot", 
                        help="Метод интерпретации целей: few_shot (по умолчанию) или react")
    args = parser.parse_args()

    # --- 1. Подготовка ---
    # Фиксированный путь к данным согласно требованиям
    project_root = Path(__file__).parent.parent
    prompts_dir = project_root / "data" / "goal_interpretation" / "virtualhome" / "goal_interpretation"

    final_output_dir = settings.RESULTS_DIR / "virtualhome" / "goal_interpretation"
    final_output_file = final_output_dir / f"{args.file_name}_{args.method}_outputs.json"
    meta_output_file = final_output_dir / f"{args.file_name}_{args.method}_meta.json"
    traces_output_file = final_output_dir / f"{args.file_name}_{args.method}_traces.json"
    
    final_output_dir.mkdir(parents=True, exist_ok=True)

    print(f"📁 Промпты загружаются из фиксированного пути: {prompts_dir}")
    print(f"🎯 Финальный файл результатов будет сохранен в: {final_output_file}")
    print(f"🔧 Используемый метод: {args.method} (поддерживаются только few_shot и react)")
    
    prompts = load_prompts_data(prompts_dir)
    
    # Initialize interpreter based on method
    if args.method == "react":
        interpreter = GoalInterpreterReAct()
    else:  # few_shot
        interpreter = GoalInterpreterV2()
    
    tasks_to_process = list(prompts.keys())
    if args.limit > 0:
        tasks_to_process = tasks_to_process[:args.limit]
    
    # --- 2. Основной цикл: Сбор сырых ответов ---
    packaged_results = []
    # Meta aggregation
    total_runtime_sec = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    total_tokens = 0
    per_task_meta = []
    traces = []  # will store per-task traces for any method
    for i, task_id in enumerate(tasks_to_process):
        print(f"\n--- [{i+1}/{len(tasks_to_process)}] Задача: {task_id} ---")
        try:
            t0 = time.time()
            # 1) Базовый промпт из eai-eval
            base_prompt_text = prompts[task_id]

            # 2) Load the full source JSON for the task
            task_json_data = load_task_json(task_id)
            
            # 3) Extract initial and goal state strings to guide the filter
            initial_states_str, goal_states_str = get_initial_and_goal_states_from_prompt(base_prompt_text)
            
            # 4) Filter and format the scene into a compact context block
            filtered_context = filter_and_format_scene_for_prompt(
                task_json_data, initial_states_str, goal_states_str
            )
            
            # 5) Create the final, enriched prompt
            enriched_prompt = f"{base_prompt_text}\n\n{filtered_context}"

            # 6) Получаем ответ LLM
            if args.method == "react":
                raw_llm_output = interpreter.get_raw_response(base_prompt_text, scene_context=filtered_context)
            else:
                raw_llm_output = interpreter.get_raw_response(enriched_prompt)

            dt = time.time() - t0
            total_runtime_sec += dt

            # Collect usage if present on interpreter
            usage = getattr(interpreter, 'last_usage', None)
            input_tok = output_tok = total_tok = None
            if isinstance(usage, dict):
                input_tok = usage.get('input_tokens')
                output_tok = usage.get('output_tokens')
                total_tok = usage.get('total_tokens')
                if isinstance(input_tok, int):
                    total_input_tokens += input_tok
                if isinstance(output_tok, int):
                    total_output_tokens += output_tok
                if isinstance(total_tok, int):
                    total_tokens += total_tok
            
            # Добавляем результат в список в требуемом формате
            packaged_results.append({
                "identifier": task_id,
                "llm_output": raw_llm_output
            })

            per_task_meta.append({
                "identifier": task_id,
                "runtime_sec": round(dt, 3),
                "input_tokens": input_tok,
                "output_tokens": output_tok,
                "total_tokens": total_tok
            })

            # Save traces if available (for both methods)
            task_trace = getattr(interpreter, 'last_trace', None)
            if task_trace:
                traces.append({
                    "identifier": task_id,
                    "trace": task_trace,
                    "method": args.method,
                })
            
        except Exception as e:
            print(f"❌ ОШИБКА при обработке {task_id}: {e}")
            packaged_results.append({
                "identifier": task_id,
                "llm_output": f'{{"error": "Failed to process: {e}"}}'
            })
            per_task_meta.append({
                "identifier": task_id,
                "runtime_sec": None,
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "error": str(e)
            })
            # Even on error, try to capture any partial trace
            task_trace = getattr(interpreter, 'last_trace', None)
            if task_trace:
                traces.append({
                    "identifier": task_id,
                    "trace": task_trace,
                    "method": args.method,
                    "error": str(e)
                })
        
    time.sleep(1)

    # --- 3. Сохранение единого файла ---
    with open(final_output_file, 'w', encoding='utf-8') as f:
        json.dump(packaged_results, f, indent=4)

    # --- 4. Сохранение meta-файла рядом ---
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

    # --- 5. Сохранение трассировок (любой метод) ---
    with open(traces_output_file, 'w', encoding='utf-8') as tf:
        json.dump(traces, tf, indent=2)
    print(f"🪵 Файл трассировок создан: {traces_output_file}")

    print(f"\n{'='*60}")
    print("🎉 Процесс завершен!")
    print(f"✅ Финальный файл для оценки создан: {final_output_file}")
    print(f"🧾 Meta-файл создан: {meta_output_file}")
    print("   Теперь вы можете запустить eai-eval, указав --llm-response-path ./results")

if __name__ == "__main__":
    main()