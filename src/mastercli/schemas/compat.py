from __future__ import annotations

from typing import Any, Type, TypeVar
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

try:
    from pydantic import ConfigDict
    PYDANTIC_V2 = True
except ImportError:
    ConfigDict = None  # type: ignore[assignment]
    PYDANTIC_V2 = False


class StrictModel(BaseModel):
    if PYDANTIC_V2:
        model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    else:
        class Config:
            extra = "forbid"


def dump_model(model: BaseModel) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()  # type: ignore[no-any-return]
    return model.dict()


def validate_model(cls: Type[T], data: Any) -> T:
    if hasattr(cls, "model_validate"):
        return cls.model_validate(data)  # type: ignore[no-any-return]
    return cls.parse_obj(data)
