from pydantic import RootModel
from typing import List, Dict, Any


class ActionStep(RootModel[Dict[str, List[str]]]):
    """One ordered action step represented as a single-key dict.

    Example: {"WALK": ["washing_machine.1001"]}
    """

    def action_name(self) -> str:
        keys = list(self.root.keys())
        return keys[0] if keys else ""

    def params(self) -> List[str]:
        if not self.root:
            return []
        return list(self.root.values())[0]


class ActionSequenceLLMOutput(RootModel[List[ActionStep]]):
    """Unified format: list of ActionStep preserving order."""

    @classmethod
    def from_unknown(cls, payload: Any) -> "ActionSequenceLLMOutput":
        """Best-effort conversion from dict/list/JSON string to ActionSequenceLLMOutput."""
        import json
        data = payload
        if isinstance(payload, str):
            data = json.loads(payload)
        if isinstance(data, dict):
            lst: List[ActionStep] = []
            for k, v in data.items():
                params = v if isinstance(v, list) else [v]
                lst.append(ActionStep.model_validate({str(k): [str(p) for p in params]}))
            return cls.model_validate(lst)
        # Handle list-like inputs
        if isinstance(data, list):
            # Case A: already in [{"ACTION": ["obj", ...]}, ...] format
            if data and isinstance(data[0], dict) and len(data[0].keys()) == 1 and "action" not in data[0]:
                return cls.model_validate(data)
            # Case B: evaluator-style: [{"action": "OPEN", "object": "fridge"}, ...]
            if data and isinstance(data[0], dict) and "action" in data[0] and "object" in data[0]:
                lst: List[ActionStep] = []
                for item in data:
                    action_name = str(item.get("action", ""))
                    obj_field = item.get("object")
                    if isinstance(obj_field, str):
                        # split by comma into up to two objects, trim spaces
                        params = [s.strip() for s in obj_field.split(",") if s.strip()]
                    elif isinstance(obj_field, list):
                        params = [str(p) for p in obj_field]
                    else:
                        params = []
                    lst.append(ActionStep.model_validate({action_name: params}))
                return cls.model_validate(lst)
        # Fallback: try to validate as-is
        return cls.model_validate(data)

    def to_markdown_json(self) -> str:
        import json
        return f"```json\n{json.dumps([step.root for step in self.root], indent=2)}\n```"
