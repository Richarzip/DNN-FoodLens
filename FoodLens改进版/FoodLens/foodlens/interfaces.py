"""Task boundaries. No fabricated nutrition or judge output is supplied."""
from dataclasses import dataclass, asdict
from typing import Protocol

@dataclass
class CaptionResult:
    image: str
    caption: str
    model: str
    token_ids: list[int]
    def to_dict(self): return asdict(self)

@dataclass
class FoodItem:
    name: str
    weight_g: float

@dataclass
class DietRecord:
    items: list[FoodItem]
    total_weight_g: float
    total_calories_kcal: float
    protein_g: float
    fat_g: float
    carbohydrate_g: float
    def to_dict(self): return asdict(self)

class DietProvider(Protocol):
    def predict(self, image: str, caption: CaptionResult) -> DietRecord: ...

class JudgeProvider(Protocol):
    def evaluate(self, image: str, caption: CaptionResult,
                 references: list[str]) -> dict: ...

class RewardProvider(Protocol):
    def __call__(self, candidates: list[str], references: list[list[str]]) -> list[float]: ...
