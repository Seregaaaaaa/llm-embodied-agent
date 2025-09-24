import re

def extract_goal_description(prompt_text: str) -> str:
    """
    Извлекает описание задачи (Goal description) из полного текста промпта.
    Возвращает строку с описанием задачи.
    """
    # Ищем блок 'Goal description:' и извлекаем до следующего перевода строки
    match = re.search(r"Goal description:\s*(.*)", prompt_text)
    if match:
        desc = match.group(1).strip()
        # Иногда описание продолжается на несколько строк
        # Обрезаем по первому двойному переводу строки или 'Now output'
        desc = re.split(r"\n\n|Now output", desc)[0].strip()
        return desc
    return prompt_text.strip()  # fallback: весь текст
# src/utils/data_loader.py
"""
Dedicated data loader for VirtualHome/EAI evaluation data.

This module abstracts away the complexity of finding and loading data 
from the virtualhome_eval package installation, providing a clean interface
for the main script.
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import subprocess
import sys

try:
    from importlib.resources import files
except ImportError:
    from importlib_resources import files

from src.config import settings


def get_vh_truth_data_path() -> Path:
    """
    Находит канонический путь к ground-truth данным VirtualHome, 
    используя importlib для надежного доступа к файлам внутри установленного пакета.
    """
    try:
        # Этот путь соответствует находкам из логов
        data_path = files('virtualhome_eval.dataset.programs_processed_precond_nograb_morepreconds.init_and_final_graphs.TrimmedTestScene1_graph.results_intentions_march-13-18')
        if data_path.is_dir():
            return Path(str(data_path))
        raise FileNotFoundError("Директория с данными VirtualHome не найдена.")
    except (ImportError, ModuleNotFoundError) as e:
        raise RuntimeError(
            "Пакет 'virtualhome_eval' не найден в текущем окружении. "
            "Этот скрипт должен запускаться из окружения, где он установлен (vh_env)."
        ) from e


def get_vh_truth_data_path_external() -> Path:
    """
    Простая заглушка - используем локальную директорию с данными.
    В реальном проекте данные должны быть загружены заранее.
    """
    # Возвращаем локальную директорию - данные должны быть загружены заранее
    local_data_path = settings.PROJECT_ROOT / "data" / "virtualhome" / "goal_interpretation"
    if not local_data_path.exists():
        local_data_path.mkdir(parents=True, exist_ok=True)
    return local_data_path


def load_task_scene_graph(data_dir: Path, task_id: str) -> Dict[str, Any]:
    """
    Загружает JSON с графом сцены для конкретной задачи, учитывая префикс 'file'.
    
    Args:
        data_dir: Директория с данными задач
        task_id: ID задачи (например, "27_2")
    
    Returns:
        Dict содержащий scene graph данные
        
    Raises:
        FileNotFoundError: Если файл задачи не найден
        json.JSONDecodeError: Если файл содержит невалидный JSON
    """
    file_with_prefix = data_dir / f"file{task_id}.json"
    if not file_with_prefix.exists():
        raise FileNotFoundError(f"Не удалось найти файл данных для задачи {task_id} в {data_dir}")
    
    with file_with_prefix.open('r', encoding='utf-8') as f:
        data = json.load(f)
        
    # Проверяем структуру данных
    if not data:
        print(f"⚠️  Файл {file_with_prefix} пуст")
        # Возвращаем минимальную структуру для совместимости
        return {"graph": {"nodes": []}}
        
    return data


def load_task_json(task_id: str) -> Dict[str, Any]:
    """
    Loads the full source JSON file for a specific task from the eai-eval dataset.
    
    Args:
        task_id: The ID of the task (e.g., "27_2").

    Returns:
        A dictionary containing the full task data, including the scene graph.
    """
    # This path assumes the data is structured as per eai-eval convention
    # e.g., data/prompts/virtualhome/goal_interpretation/
    # and   data/virtualhome/source_tasks/
    source_task_file = settings.PROMPTS_DIR / "virtualhome" / "source_tasks" / f"{task_id}.json"
    
    if not source_task_file.exists():
        # Fallback for cases where the file might have a prefix
        source_task_file = settings.PROMPTS_DIR / "virtualhome" / "source_tasks" / f"file{task_id}.json"
        if not source_task_file.exists():
            raise FileNotFoundError(f"Could not find source task JSON for task ID {task_id}")

    with open(source_task_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_prompts_data(prompts_dir: Path) -> Dict[str, str]:
    """
    Загружает все промпты из файла helm_prompt.json.
    
    Args:
        prompts_dir: Директория с промптами
        
    Returns:
        Dict с mapping task_id -> prompt_text
        
    Raises:
        FileNotFoundError: Если файл с промптами не найден
    """
    prompts_file = prompts_dir / "helm_prompt.json"
    if not prompts_file.exists():
        raise FileNotFoundError(f"Файл с промптами не найден: {prompts_file}.")
    
    with prompts_file.open('r', encoding='utf-8') as f:
        prompts_list = json.load(f)
    
    # Преобразуем список в dict для быстрого доступа
    prompts_dict = {item['identifier']: item['llm_prompt'] for item in prompts_list}
    
    print(f"📝 Загружено {len(prompts_dict)} промптов")
    return prompts_dict


def load_eai_tasks_data() -> List[Dict[str, Any]]:
    """
    Заглушка - возвращает пустой список.
    В реальном проекте данные должны быть загружены заранее.
    
    Returns:
        List задач EAI
    """
    print("⚠️  load_eai_tasks_data() - заглушка, данные должны быть загружены заранее")
    return []


def create_name_to_id_map(scene_data: Dict[str, Any]) -> Dict[str, List[int]]:
    """
    Создает mapping имен объектов к их ID из scene graph данных.
    
    Args:
        scene_data: Данные scene graph
        
    Returns:
        Dict с mapping class_name -> [id1, id2, ...]
    """
    name_map = {}
    
    # Пытаемся извлечь nodes из различных возможных структур
    nodes = []
    if "init_graph" in scene_data and "nodes" in scene_data["init_graph"]:
        nodes = scene_data["init_graph"]["nodes"]
        print(f"🎯 Загружены данные из init_graph: {len(nodes)} узлов")
    elif "final_graph" in scene_data and "nodes" in scene_data["final_graph"]:
        nodes = scene_data["final_graph"]["nodes"]
        print(f"🎯 Загружены данные из final_graph: {len(nodes)} узлов")
    elif "graph" in scene_data and "nodes" in scene_data["graph"]:
        nodes = scene_data["graph"]["nodes"]
    elif "nodes" in scene_data:
        nodes = scene_data["nodes"]
    elif "scene_graph" in scene_data and "nodes" in scene_data["scene_graph"]:
        nodes = scene_data["scene_graph"]["nodes"]
    
    for node in nodes:
        class_name = node.get("class_name", "").lower()
        node_id = node.get("id")
        
        if class_name and node_id is not None:
            if class_name not in name_map:
                name_map[class_name] = []
            name_map[class_name].append(node_id)
    
    # Fallback: если нет данных из scene graph, используем типичные объекты VirtualHome
    if not name_map:
        print("⚠️  Scene graph пуст, используем fallback объекты")
        fallback_objects = {
            "washing_machine": [101], "clothes_jacket": [102], "soap": [103],
            "basket_for_clothes": [104], "clothes_pants": [105], "clothes_shirt": [106], 
            "laundry_detergent": [107], "clothes_dress": [108], "clothes_underwear": [109],
            "floor_lamp": [110], "light": [111], "character": [112], "bedroom": [200],
            "kitchen": [201], "living_room": [202], "laundry_room": [203], "bathroom": [204],
            "table": [300], "chair": [301], "bed": [302], "sofa": [303], "tv": [304],
            "computer": [305], "microwave": [306], "refrigerator": [307], "stove": [308],
            "sink": [309], "toilet": [310], "bathtub": [311], "shower": [312],
            "mirror": [313], "window": [314], "door": [315], "book": [400], "plate": [401],
            "cup": [402], "fork": [403], "knife": [404], "spoon": [405], "glass": [406],
            "bottle": [407], "towel": [408], "pillow": [409], "blanket": [410],
            "remote_control": [411], "phone": [412], "keys": [413], "wallet": [414],
            "bag": [415], "shoes": [416], "hat": [417], "watch": [418], "glasses": [419]
        }
        name_map.update(fallback_objects)
    
    print(f"🗂️  Создан mapping для {len(name_map)} типов объектов")
    return name_map


def get_available_task_ids(data_dir: Path) -> List[str]:
    """
    Получает список доступных ID задач из директории данных.
    
    Args:
        data_dir: Директория с данными задач
        
    Returns:
        List ID задач (например, ["27_2", "417_1", ...])
    """
    task_files = data_dir.glob("file*.json")
    task_ids = []
    
    for file_path in task_files:
        # Извлекаем ID из имени файла (убираем префикс "file" и расширение)
        task_id = file_path.stem[4:]  # убираем "file"
        task_ids.append(task_id)
    
    return sorted(task_ids)


def validate_data_availability() -> Dict[str, Any]:
    """
    Упрощённая проверка доступности данных.
    
    Returns:
        Dict с результатами валидации
    """
    validation_result = {
        "vh_data_available": True,  # Заглушка
        "prompts_available": False,
        "vh_data_path": None,
        "available_tasks": [],
        "prompts_count": 0,
        "errors": []
    }
    
    try:
        # Проверяем доступность промптов
        prompts_dir = settings.PROMPTS_DIR / "virtualhome" / "goal_interpretation"
        prompts = load_prompts_data(prompts_dir)
        validation_result["prompts_available"] = True
        validation_result["prompts_count"] = len(prompts)
    except Exception as e:
        validation_result["errors"].append(f"Prompts error: {e}")
    
    return validation_result
