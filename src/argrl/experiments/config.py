"""Experiment configs. Unknown or missing keys raise an error."""

from __future__ import annotations
import inspect
from dataclasses import asdict, dataclass, field
from pathlib import Path
import yaml
from argrl.experiments.registry import AGENTS
from argrl.shaping.argumentative import SEMANTICS


@dataclass
class EnvConfig:
    field_size: int
    max_num_food: int
    min_player_level: int
    max_player_level: int
    sight: int
    max_episode_steps: int


@dataclass
class AgentConfig:
    type: str
    params: dict = field(default_factory=dict)


@dataclass
class EvalConfig:
    every: int
    episodes: int
    seed_start: int


@dataclass
class ShapingConfig:
    semantics: str
    scale: float = 1.0
    detour: int = 1


@dataclass
class ExperimentConfig:
    name: str
    env: EnvConfig
    agent: AgentConfig
    n_episodes: int
    seeds: list[int]
    eval: EvalConfig
    shaping: ShapingConfig | None = None  # optional; leaving it out means no shaping (D30)


def from_dict(d: dict) -> ExperimentConfig:
    d = dict(d)
    agent = dict(d.pop("agent"))
    agent_type = agent.pop("type")
    if agent_type not in AGENTS:
        raise ValueError(f"unknown agent type {agent_type!r}; known: {sorted(AGENTS)}")
    allowed = set(inspect.signature(AGENTS[agent_type]).parameters) - {"n_actions", "seed"}
    if unknown := set(agent) - allowed:
        raise TypeError(f"unknown {agent_type} parameters: {sorted(unknown)}")
    shaping = d.pop("shaping", None)
    if shaping is not None:
        if "gamma" in shaping:
            raise ValueError("shaping takes γ from the agent config; a different γ would break invariance (D30)")
        if "shaping" not in inspect.signature(AGENTS[agent_type].update).parameters:
            raise ValueError(f"agent type {agent_type!r} does not learn, so it cannot be shaped")
        shaping = ShapingConfig(**shaping)
        if shaping.semantics not in SEMANTICS:
            raise ValueError(f"unknown semantics {shaping.semantics!r}; known: {list(SEMANTICS)}")
    return ExperimentConfig(
        env=EnvConfig(**d.pop("env")),
        agent=AgentConfig(agent_type, agent),
        eval=EvalConfig(**d.pop("eval")),
        shaping=shaping,
        **d,
    )


def to_dict(cfg: ExperimentConfig) -> dict:
    d = asdict(cfg)
    d["agent"] = {"type": cfg.agent.type, **cfg.agent.params}  
    if cfg.shaping is None:
        del d["shaping"]  # unshaped configs dump exactly as before
    return d


def load_config(path: Path) -> ExperimentConfig:
    return from_dict(yaml.safe_load(Path(path).read_text()))


def dump_config(cfg: ExperimentConfig) -> str:
    return yaml.safe_dump(to_dict(cfg), sort_keys=False)
