# src/schemas/goal_schemas.py

from pydantic import BaseModel, Field
from typing import List, Literal, Optional
from enum import Enum


class ObjectState(str, Enum):
    """Valid object states in VirtualHome."""
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    ON = "ON"
    OFF = "OFF"
    SITTING = "SITTING"
    DIRTY = "DIRTY"
    CLEAN = "CLEAN"
    LYING = "LYING"
    PLUGGED_IN = "PLUGGED_IN"
    PLUGGED_OUT = "PLUGGED_OUT"
    GRABBED = "GRABBED"
    OCCUPIED = "OCCUPIED"
    EMPTY = "EMPTY"
    FULL = "FULL"
    LOCKED = "LOCKED"
    UNLOCKED = "UNLOCKED"


class Relation(str, Enum):
    """Valid relations between objects."""
    ON = "ON"
    INSIDE = "INSIDE"
    BETWEEN = "BETWEEN"
    CLOSE = "CLOSE"
    FACING = "FACING"
    HOLDS_RH = "HOLDS_RH"
    HOLDS_LH = "HOLDS_LH"


class Action(str, Enum):
    """Valid actions for goal completion."""
    CLOSE = "CLOSE"
    DRINK = "DRINK"
    FIND = "FIND"
    WALK = "WALK"
    GRAB = "GRAB"
    LOOKAT = "LOOKAT"
    LOOKAT_SHORT = "LOOKAT_SHORT"
    LOOKAT_LONG = "LOOKAT_LONG"
    OPEN = "OPEN"
    POINTAT = "POINTAT"
    PUTBACK = "PUTBACK"
    PUTIN = "PUTIN"
    PUTOBJBACK = "PUTOBJBACK"
    RUN = "RUN"
    SIT = "SIT"
    STANDUP = "STANDUP"
    SWITCHOFF = "SWITCHOFF"
    SWITCHON = "SWITCHON"
    TOUCH = "TOUCH"
    TURNTO = "TURNTO"
    WATCH = "WATCH"
    WIPE = "WIPE"
    PUTON = "PUTON"
    PUTOFF = "PUTOFF"
    GREET = "GREET"
    DROP = "DROP"
    READ = "READ"
    LIE = "LIE"
    POUR = "POUR"
    TYPE = "TYPE"
    PUSH = "PUSH"
    PULL = "PULL"
    MOVE = "MOVE"
    WASH = "WASH"
    RINSE = "RINSE"
    SCRUB = "SCRUB"
    SQUEEZE = "SQUEEZE"
    PLUGIN = "PLUGIN"
    PLUGOUT = "PLUGOUT"
    CUT = "CUT"
    EAT = "EAT"
    RELEASE = "RELEASE"


# Temporary schemas for LLM output (name-based)
class TempNodeGoal(BaseModel):
    """Temporary node goal for LLM output using names."""
    name: str = Field(..., description="Name of the object")
    state: ObjectState = Field(..., description="Desired state of the object")
    
    class Config:
        use_enum_values = True

class TempEdgeGoal(BaseModel):
    """Temporary edge goal for LLM output using names."""
    from_name: str = Field(..., description="Source object name")
    relation: Relation = Field(..., description="Relationship type")
    to_name: str = Field(..., description="Target object name")
    
    class Config:
        use_enum_values = True

# Final schemas for eai-eval (ID-based)
class NodeGoal(BaseModel):
    """A node goal specifying desired object state."""
    id: int = Field(..., description="Object ID from the scene")
    class_name: str = Field(..., description="Object class name")
    state: ObjectState = Field(..., description="Desired state of the object")
    
    class Config:
        use_enum_values = True


class EdgeGoal(BaseModel):
    """An edge goal specifying desired relationship between objects."""
    from_id: int = Field(..., description="Source object ID")
    relation_type: Relation = Field(..., description="Relationship type")
    to_id: int = Field(..., description="Target object ID")
    
    class Config:
        use_enum_values = True


class ActionGoal(BaseModel):
    """An action goal specifying required actions."""
    action: Action = Field(..., description="Action to be performed")
    description: str = Field(..., description="Description of what the action does")
    
    class Config:
        use_enum_values = True


# Temporary schema for LLM output (name-based)
class TempSymbolicGoal(BaseModel):
    """Temporary symbolic goal for LLM using names."""
    node_goals: List[TempNodeGoal] = Field(
        default_factory=list, 
        description="List of desired object states",
        alias="node goals"
    )
    edge_goals: List[TempEdgeGoal] = Field(
        default_factory=list, 
        description="List of desired object relationships",
        alias="edge goals"
    )
    action_goals: List[ActionGoal] = Field(
        default_factory=list, 
        description="List of required actions",
        alias="action goals"
    )
    
    class Config:
        populate_by_name = True
        use_enum_values = True


class SymbolicGoal(BaseModel):
    """Complete symbolic goal representation."""
    node_goals: List[NodeGoal] = Field(
        default_factory=list, 
        description="List of desired object states",
        alias="node goals"
    )
    edge_goals: List[EdgeGoal] = Field(
        default_factory=list, 
        description="List of desired object relationships",
        alias="edge goals"
    )
    action_goals: List[ActionGoal] = Field(
        default_factory=list, 
        description="List of required actions",
        alias="action goals"
    )
    
    class Config:
        validate_by_name = True
        use_enum_values = True

    def model_dump(self, **kwargs):
        """Custom serialization to use alias names."""
        data = super().model_dump(by_alias=True, **kwargs)
        return data


class GoalInterpretationResult(BaseModel):
    """Complete result structure for goal interpretation."""
    identifier: str = Field(..., description="Unique identifier from eai-eval")
    symbolic_goal: SymbolicGoal = Field(..., description="Interpreted symbolic goal")
    timestamp: Optional[str] = Field(None, description="Processing timestamp")
    
    class Config:
        use_enum_values = True