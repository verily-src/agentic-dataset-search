"""A stored model answer or refusal, with its token usage."""

import dataclasses

import pydantic

from agentic_dataset_search.shared.clients import token_usage


@dataclasses.dataclass(frozen=True)
class Answered:
    """The model's parsed answer, as JSON."""

    answer: dict
    usage: token_usage.Usage


@dataclasses.dataclass(frozen=True)
class Refused:
    """The model refused to answer."""

    usage: token_usage.Usage


Entry = Answered | Refused


def full_answer(output: pydantic.BaseModel) -> dict:
    """Returns the model's answer as JSON, every field kept."""
    return output.model_dump(mode="json")


def to_json(entry: Entry) -> dict:
    """Returns the entry as it is stored."""
    if isinstance(entry, Answered):
        return {"answer": entry.answer, "usage": entry.usage.to_dict()}
    return {"refused": True, "usage": entry.usage.to_dict()}


def from_json(stored: dict) -> Entry:
    """Returns the entry read from its stored form."""
    usage = token_usage.Usage.from_dict(stored["usage"])
    return (
        Answered(stored["answer"], usage)
        if "refused" not in stored
        else Refused(usage)
    )
