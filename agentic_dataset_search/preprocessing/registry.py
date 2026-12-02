"""The per-candidate preprocessors."""

from agentic_dataset_search.preprocessing import candidate_card
from agentic_dataset_search.preprocessing import preprocessor
from agentic_dataset_search.preprocessing import pseudo_queries
from agentic_dataset_search.preprocessing import schema_expansion
from agentic_dataset_search.preprocessing import summarize_metadata
from agentic_dataset_search.preprocessing.subject_area import classify
from agentic_dataset_search.shared.clients import llm

CLASSES: dict[str, type[preprocessor.CardPreprocessor]] = {
    c.name: c
    for c in (
        pseudo_queries.PseudoQueryGenerator,
        summarize_metadata.MetadataSummarizer,
        schema_expansion.SchemaExpander,
        classify.SubjectAreaClassifier,
    )
}


def preprocessors(
    model: str,
    card: candidate_card.PreprocessingCard,
    reasoning: llm.Reasoning,
) -> dict[str, preprocessor.Preprocessor]:
    """Returns every preprocessor by name, with this model, card, reasoning."""
    return {name: cls(model, card, reasoning) for name, cls in CLASSES.items()}
