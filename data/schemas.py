from enum import Enum
from dataclasses import dataclass
class DataType(Enum):
    SIMULATION = "simulation"
    OBSERVATOIN = "observation"

class SimulationType(Enum):
    MODEL_BASED = "model_based"
    AGENT_BASED = "agent_based"


class ModelType(Enum):
    LINEAR = "linear"
    NONLINEAR = "nonlinear"
    STOCHASTIC = "stochastic"
    DETERMINISTIC = "deterministic"

class ModelInstance(Enum):
    BALL_THROW = "ball_throw"
    PENDULUM = "pendulum"
    EPIDEMIC_SPREAD = "epidemic_spread"
    TRAFFIC_FLOW = "traffic_flow"

@dataclass
class EquationParams:
    equation: str
    functions: list
    activation_matrix: list[list]
    num_vars: int
    

@dataclass
class DataSchema:
    data_type: DataType
    simulation_type: SimulationType
    model_type: ModelType
    model_instance: ModelInstance
    equation: str