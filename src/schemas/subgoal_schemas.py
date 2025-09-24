from pydantic import BaseModel, Field
from typing import List, Literal


class SubgoalDecompositionLLMOutput(BaseModel):
    """Schema for Subgoal Decomposition LLM output as required by our system prompt.

    Expected JSON keys:
    - necessity_to_use_action: "yes" | "no"
    - actions_to_include: list of action names to include explicitly (can be empty)
    - output: list of subgoal strings in temporal order
    """

    necessity_to_use_action: Literal["yes", "no"] = Field(
        ..., description="Whether actions must be explicitly included"
    )
    actions_to_include: List[str] = Field(
        default_factory=list, description="List of action names to include if needed"
    )
    output: List[str] = Field(
        default_factory=list, description="Temporally ordered list of subgoal strings"
    )

    class Config:
        use_enum_values = True
