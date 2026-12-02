"""The base class for a model call asked once per item."""

import abc
from typing import Any
from typing import ClassVar

import pydantic

from agentic_dataset_search.shared import producer
from agentic_dataset_search.shared.clients import llm


class ModelTask[I, T: pydantic.BaseModel](producer.Producer):
    """Asks a model about each item.

    Its stored answers are dropped when version() changes.
    """

    # Groups the task's store files, e.g. preprocessing or judges.
    group: ClassVar[str]
    name: str
    model: str

    @property
    def path_name(self) -> str:
        """The task's directory under results/model_outputs/."""
        return f"{self.group}/{self.name}"

    def version(self) -> dict[str, Any]:
        """Returns what the answers depend on, the model included."""
        return {"model": self.model, **super().version()}

    @abc.abstractmethod
    def key(self, item: I) -> str:
        """Returns the item's id in the store.

        Cheap, so stored items are found without building their requests.
        """

    @abc.abstractmethod
    def request(self, item: I) -> llm.Request[T]:
        """Returns the one question about the item."""
