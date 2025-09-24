# src/utils/scene_parser.py
import json
import re
from typing import Dict, Any, List, Set
from src.config import settings
# src/utils/scene_parser.py
import json
import re
from typing import Dict, Any, List, Set

def _filter_scene_graph(
    scene_graph: dict, 
    initial_states: List[str], 
    goal_states: List[str]
) -> dict:
    """
    Filters a full scene graph to a relevant sub-graph using a 1-hop expansion
    from key objects.
    """
    nodes = scene_graph.get('nodes', [])
    edges = scene_graph.get('edges', [])
    
    key_object_names = set()
    # Extract object names from initial and goal states (e.g., "ON(light.1)")
    for state_str in initial_states + goal_states:
        entities = re.findall(r'([\w.-]+)', state_str)
        if entities:
            key_object_names.update(e.split('.')[0] for e in entities[1:])

    # Always include the character
    key_object_names.add("character")
    
    # Get initial set of relevant IDs
    relevant_ids = {node['id'] for node in nodes if node['class_name'] in key_object_names}
    
    # 1-hop expansion: include directly related objects (like the room an object is in)
    one_hop_ids = set(relevant_ids)
    for edge in edges:
        if edge['from_id'] in relevant_ids:
            one_hop_ids.add(edge['to_id'])
        if edge['to_id'] in relevant_ids:
            one_hop_ids.add(edge['from_id'])
    
    relevant_ids.update(one_hop_ids)
            
    # Build the filtered sub-graph
    filtered_nodes = [node for node in nodes if node['id'] in relevant_ids]
    filtered_edges = [edge for edge in edges if edge['from_id'] in relevant_ids and edge['to_id'] in relevant_ids]
    
    return {'nodes': filtered_nodes, 'edges': filtered_edges}


# src/utils/scene_parser.py
import json
import re
from typing import Dict, Any, List, Set

def _extract_entities_from_state_strings(state_strings: List[str]) -> Set[str]:
    """Extracts unique object/character names from a list of PDDL-like state strings."""
    entities = set()
    for state_str in state_strings:
        # Regex to find all words that are likely entities inside parentheses
        found = re.findall(r'\(.*?\s+([\w.-]+)(?:\s+([\w.-]+))?\s*\)', state_str)
        for group in found:
            for entity in group:
                if entity:
                    entities.add(entity.split('.')[0]) # Get class name before '.'
    return entities

def filter_and_format_scene_for_prompt(
    task_json_data: Dict[str, Any],
    initial_states_str: str,
    goal_states_str: str
) -> str:
    """
    Filters the scene graph to a relevant sub-graph and formats it into a compact
    text block for an LLM prompt.
    """
    scene_graph = task_json_data.get("scene_graph")
    if not scene_graph:
        return ""

    nodes = scene_graph.get('nodes', [])
    edges = scene_graph.get('edges', [])
    if not nodes:
        return ""

    # 1. Determine key entities from initial and goal states
    initial_states_list = initial_states_str.strip().split('\n')
    goal_states_list = goal_states_str.strip().split('\n')
    key_entities = _extract_entities_from_state_strings(initial_states_list + goal_states_list)
    key_entities.add("character") # Always include the agent

    # 2. Get initial set of relevant IDs based on key entities
    relevant_ids = {node['id'] for node in nodes if node.get('class_name') in key_entities}

    # 3. Perform 1-hop expansion to include containers and rooms
    one_hop_ids = set(relevant_ids)
    for edge in edges:
        if edge.get('from_id') in relevant_ids:
            one_hop_ids.add(edge.get('to_id'))
        if edge.get('to_id') in relevant_ids:
            one_hop_ids.add(edge.get('from_id'))
    relevant_ids.update(one_hop_ids)

    # 4. Build the filtered sub-graph
    filtered_nodes = [node for node in nodes if node.get('id') in relevant_ids]
    id_to_name_map = {node['id']: node['class_name'] for node in filtered_nodes}

    # 5. Format the filtered context into a compact string
    context_lines = ["## Filtered Scene Context (Relevant Objects Only)"]
    for node in filtered_nodes:
        states_str = ', '.join(node.get('states', [])) or "None"
        location = "Unknown"
        for edge in edges:
            if edge.get('from_id') == node.get('id') and edge.get('relation_type', '').upper() == 'INSIDE':
                location = id_to_name_map.get(edge.get('to_id'), "Unknown")
                break
        context_lines.append(
            f"- {node['class_name']} (id: {node.get('id')}): states=[{states_str}], location={location}"
        )

    return "\n".join(context_lines)

def get_initial_and_goal_states_from_prompt(prompt_text: str) -> tuple[str, str]:
    """Extracts the Initial States and Goal States sections as clean strings."""
    try:
        initial_states_str = prompt_text.split("## Initial States")[1].split("## Goal States")[0].strip()
        goal_states_str = prompt_text.split("## Goal States")[1].split("##")[0].strip()
    except IndexError:
        return "", ""
    return initial_states_str, goal_states_str

# Legacy function for backward compatibility
def format_and_filter_scene_for_prompt(task_json_data, init_unity_graph, goal):
    """
    Legacy function for backward compatibility. 
    Redirects to new intelligent filtering function.
    """
    # For legacy calls, we need to construct state strings
    initial_states_str = ""
    goal_states_str = ""
    
    if hasattr(init_unity_graph, '__iter__'):
        initial_states_str = '\n'.join(str(state) for state in init_unity_graph)
    
    if hasattr(goal, '__iter__'):
        goal_states_str = '\n'.join(str(state) for state in goal)
    
    return filter_and_format_scene_for_prompt(task_json_data, initial_states_str, goal_states_str)
