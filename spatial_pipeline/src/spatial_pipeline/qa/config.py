"""Configuration for model-free spatial QA generation."""

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

import yaml


TASKS = ("T1", "T2", "T3", "T4")


@dataclass
class QAConfig:
    enabled_tasks: tuple[str, ...] = TASKS
    max_samples_per_task: dict[str, int] = field(default_factory=lambda: dict.fromkeys(TASKS, 100))
    seed: int = 0
    numeric_precision: int = 2
    min_valid_depth_pixels: int = 64
    min_valid_depth_fraction: float = 0.5
    min_reference_separation_m: float = 0.25
    min_motion_observations: int = 4
    min_motion_duration_s: float = 2.0
    max_motion_duration_s: float = 8.0
    max_observation_gap_s: float = 1.6
    min_motion_displacement_m: float = 0.8
    min_motion_coherence: float = 0.65
    relative_margin_deg: float = 20.0
    motion_margin_deg: float = 12.0
    min_camera_observations: int = 6
    min_camera_path_m: float = 2.0
    min_camera_heading_m: float = 0.5
    camera_straight_max_deg: float = 20.0
    camera_turn_min_deg: float = 40.0
    camera_turn_max_deg: float = 140.0
    camera_uturn_min_deg: float = 160.0
    camera_max_heading_excess_deg: float = 65.0

    def __post_init__(self):
        if not isinstance(self.enabled_tasks, (list, tuple)) or not self.enabled_tasks:
            raise ValueError("enabled_tasks must be a nonempty sequence of task names")
        self.enabled_tasks = tuple(self.enabled_tasks)
        if any(task not in TASKS for task in self.enabled_tasks) or len(set(self.enabled_tasks)) != len(self.enabled_tasks):
            raise ValueError(f"enabled_tasks must contain unique names from {TASKS}")
        if not isinstance(self.max_samples_per_task, dict):
            raise ValueError("max_samples_per_task must map task names to integer limits")
        for task, limit in self.max_samples_per_task.items():
            if task not in TASKS or type(limit) is not int or limit < 0:
                raise ValueError("max_samples_per_task requires known tasks and nonnegative integer limits")
        self.max_samples_per_task = dict.fromkeys(TASKS, 100) | self.max_samples_per_task
        if type(self.seed) is not int or type(self.numeric_precision) is not int or not 0 <= self.numeric_precision <= 8:
            raise ValueError("seed must be an integer and numeric_precision must be in [0, 8]")
        for field_name, minimum in (
            ("min_valid_depth_pixels", 1), ("min_motion_observations", 2), ("min_camera_observations", 4),
        ):
            value = getattr(self, field_name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{field_name} must be an integer >= {minimum}")
        for field_name in (
            "min_valid_depth_fraction", "min_reference_separation_m", "min_motion_duration_s",
            "max_motion_duration_s", "max_observation_gap_s", "min_motion_displacement_m",
            "min_motion_coherence", "relative_margin_deg", "motion_margin_deg", "min_camera_path_m",
            "min_camera_heading_m", "camera_straight_max_deg", "camera_turn_min_deg", "camera_turn_max_deg",
            "camera_uturn_min_deg", "camera_max_heading_excess_deg",
        ):
            value = getattr(self, field_name)
            if type(value) not in (float, int) or not isfinite(value) or value <= 0:
                raise ValueError(f"{field_name} must be a positive finite number")
        if self.min_motion_duration_s > self.max_motion_duration_s:
            raise ValueError("min_motion_duration_s exceeds max_motion_duration_s")
        if self.min_valid_depth_fraction > 1 or self.min_motion_coherence > 1:
            raise ValueError("minimum fractions must be <= 1")
        if self.relative_margin_deg >= 45 or self.motion_margin_deg >= 45:
            raise ValueError("directional margins must be < 45 degrees")
        if not (
            self.camera_straight_max_deg < self.camera_turn_min_deg
            < self.camera_turn_max_deg < self.camera_uturn_min_deg <= 180
        ):
            raise ValueError("camera angle thresholds must be strictly increasing through 180 degrees")

    @classmethod
    def load(cls, path: Path | None):
        if path is None:
            return cls()
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("QA config must be a YAML mapping")
        return cls(**values)
