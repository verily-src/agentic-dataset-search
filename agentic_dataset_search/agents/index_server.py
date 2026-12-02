"""The index search tool, the same for both harnesses.

  Claude Code --in-process-----+
                               +--> IndexServer --> HybridRerankIndex
  Codex -------localhost HTTP--+

Each result's _meta carries the tokens its search made the index models read.
The agent never sees it. The harness reads it back from the agent's tool
results, so one server serves every query of a run and each query is charged
for its own searches.
"""

import asyncio
from collections.abc import AsyncGenerator
from collections.abc import Awaitable
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Mapping
from collections.abc import Sequence
import contextlib
import dataclasses
import logging
import pathlib
import re
import socket
import time
from typing import Annotated
from typing import Any
from typing import Self
from typing import override

import claude_agent_sdk
import mcp.server
import mcp.server.mcpserver
from mcp.server.mcpserver.tools import base as mcp_tools_base
import mcp.types
import pydantic
import uvicorn

from agentic_dataset_search.benchmarks import extract_candidate_text
from agentic_dataset_search.indexing import hybrid_rerank_index
from agentic_dataset_search.indexing import search_outcome
from agentic_dataset_search.shared.clients import token_usage

logger = logging.getLogger(__name__)

SERVER_NAME = "index"
TOOL_NAME = "search"
# How long either harness waits on one search. Far above what a search takes
# while the index is busy, so it never cuts one off.
_TOOL_TIMEOUT_S = 12 * 60 * 60
# Claude Code runs an MCP tool's parallel calls one at a time unless the tool
# is marked read-only.
_ANNOTATIONS = mcp.types.ToolAnnotations(read_only_hint=True)
# The search tool's name in both harnesses' logs.
SEARCH_TOOL = f"mcp__{SERVER_NAME}__{TOOL_NAME}"
# The most of a candidate's label a search hit carries.
_LABEL_CHARS = 120
_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s")


def _description(indexed_files: Sequence[str], sampled_rows: int) -> str:
    """Returns the tool's description, naming what the index reads."""
    files = (
        f"{', '.join(indexed_files[:-1])} and {indexed_files[-1]}"
        if len(indexed_files) > 1
        else indexed_files[0]
    )
    return (
        "Search the corpus for candidates matching one concept. Lexical and "
        "semantic retrieval, fused and reranked: the lexical side indexes "
        f"each candidate's {files} and its content in full. The semantic side "
        "and the reranker see the same files and a sample of about "
        f"{sampled_rows} rows of its content. Returns candidate IDs, each "
        "with a label and a reranker score, most relevant first. The query is "
        "scored as a whole, so rephrasing it returns nearly the same "
        "candidates. Change the concept instead. A candidate whose only match "
        "is a rare value deep in its content can surface, but ranks low. "
        "Scores are comparable within one search, not across searches."
    )


_STARTUP_TIMEOUT_S = 30


class _SdkServerConfig(claude_agent_sdk.McpSdkServerConfig):
    """An in-process server's config, with a timeout for its tool calls."""

    timeout: int


def _codex_overrides(url: str) -> tuple[str, ...]:
    """Returns the Codex config overrides that connect it to the server."""
    key = f"mcp_servers.{SERVER_NAME}"
    return (
        f'{key}.url="{url}"',
        f'{key}.default_tools_approval_mode="approve"',
        f"{key}.tool_timeout_sec={_TOOL_TIMEOUT_S}",
        f"{key}.supports_parallel_tool_calls=true",
        f'{key}.omit_tools_from=["deferred"]',
    )


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Uvicorn(uvicorn.Server):
    """Leaves Ctrl+C to the harness, since several can run in one process."""

    @override
    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None]:
        yield


class RankedCandidate(pydantic.BaseModel):
    """One search hit: a candidate, a label naming it, and its score."""

    candidate_id: str
    label: str
    score: float


class SearchResponse(pydantic.BaseModel):
    """The search tool's structured result, most relevant first."""

    candidates: list[RankedCandidate]


# The _meta keys a search result's usage and its span travel under,
# namespaced as MCP asks. A span is [start, end] in Unix ms.
_USAGE_META_KEY = "agentic-dataset-search/usage"
_SPAN_META_KEY = "agentic-dataset-search/span"


def is_search_result(tool_result: object) -> bool:
    """Returns whether a tool result the harness received is from a search."""
    return isinstance(tool_result, dict) and _USAGE_META_KEY in (
        tool_result.get("_meta") or {}
    )


def search_usage(tool_result: dict[str, Any]) -> token_usage.Usage:
    """Returns the index usage a search's result carries in its _meta."""
    return token_usage.Usage.from_dict(tool_result["_meta"][_USAGE_META_KEY])


def search_span(tool_result: dict[str, Any]) -> search_outcome.Span:
    """Returns when a search ran, from its result's _meta."""
    return search_outcome.Span(*tool_result["_meta"][_SPAN_META_KEY])


def _label(candidate_dir: pathlib.Path) -> str:
    """Labels a candidate by title, else summary sentence, else column names."""
    title = extract_candidate_text.read_metadata(candidate_dir).get("title")
    # Read only when there's no title, as most candidates have one.
    summary = (
        None
        if title
        else extract_candidate_text.read_preprocessing_outputs(
            candidate_dir
        ).summary
    )
    table = candidate_dir / extract_candidate_text.TABLE_FILE
    if title:
        text = title
    elif summary:
        text = _SENTENCE_END_RE.split(summary, maxsplit=1)[0]
    elif table.exists():
        text = ", ".join(extract_candidate_text.read_csv_header(table))
    else:
        text = ""
    label = _WHITESPACE_RE.sub(" ", text).strip()
    return label if len(label) <= _LABEL_CHARS else label[:_LABEL_CHARS] + "…"


@dataclasses.dataclass(frozen=True)
class CandidateLabels:
    """A short label per candidate, so a search hit reads as more than an ID."""

    by_id: Mapping[str, str]

    @classmethod
    def from_corpus(cls, corpus_dir: pathlib.Path) -> Self:
        """Returns labels for every candidate in the corpus."""
        return cls(extract_candidate_text.map_candidates(_label, corpus_dir))

    def label(self, candidate_id: str) -> str:
        """Returns the candidate's label, empty when it has none."""
        return self.by_id.get(candidate_id, "")


class IndexServer:
    """The search tool over one run's indexes, shared by all its queries."""

    def __init__(
        self,
        index: hybrid_rerank_index.HybridRerankIndex,
        *,
        labels: CandidateLabels,
        indexed_files: Sequence[str],
        sampled_rows: int,
        default_search_top_k: int,
        fusion_depth: int,
        rerank_pool: int,
    ) -> None:
        """Initializes the server.

        Args:
            index: The run's index the tool searches.
            labels: The label each hit carries for its candidate.
            indexed_files: The candidate files the index reads, which the
                tool's description names.
            sampled_rows: How many of a candidate's rows the index's dense
                and rerank models see, which the description states.
            default_search_top_k: The tool's number of candidates to return
                when the agent does not ask for one.
            fusion_depth: How deep each retriever's ranking goes into fusion.
            rerank_pool: How many fused candidates the reranker scores.
        """
        self._index = index
        self._labels = labels
        self._description = _description(indexed_files, sampled_rows)
        self._fusion_depth = fusion_depth
        self._rerank_pool = rerank_pool
        self.search = self._search_tool(default_search_top_k)

    def _search_tool(
        self, default_top_k: int
    ) -> Callable[..., Awaitable[mcp.types.CallToolResult]]:
        """Returns the tool's function.

        Its signature is the input schema the agent sees. validate_call
        enforces it for the in-process server, which calls it directly.
        """

        @pydantic.validate_call
        async def search(
            query: Annotated[
                str,
                pydantic.Field(description="One concept to search for."),
            ],
            top_k: Annotated[
                int,
                pydantic.Field(
                    description=(
                        "How many candidates to return, 30 to 50 when "
                        "casting wide."
                    ),
                    ge=1,
                    le=self._rerank_pool,
                ),
            ] = default_top_k,
        ) -> Annotated[mcp.types.CallToolResult, SearchResponse]:
            return await self._search(query, top_k)

        return search

    async def _search(self, query: str, top_k: int) -> mcp.types.CallToolResult:
        start_ms = search_outcome.now_ms()
        outcome = await self._index.search(
            query,
            top_k=top_k,
            fusion_depth=self._fusion_depth,
            rerank_pool=self._rerank_pool,
        )
        span = search_outcome.Span.since(start_ms)
        response = SearchResponse(
            candidates=[
                RankedCandidate(
                    candidate_id=c.candidate_id,
                    label=self._labels.label(c.candidate_id),
                    score=round(c.score, 4),
                )
                for c in outcome.ranked
            ]
        )
        return mcp.types.CallToolResult.model_validate(
            {
                "content": [
                    {"type": "text", "text": response.model_dump_json()}
                ],
                "structuredContent": response.model_dump(),
                "_meta": {
                    _USAGE_META_KEY: outcome.usage.to_dict(),
                    _SPAN_META_KEY: [span.start_ms, span.end_ms],
                },
            }
        )

    def sdk_server(self) -> claude_agent_sdk.McpSdkServerConfig:
        """Returns the search tool as an in-process claude-agent-sdk server.

        Built on mcp's Server, since create_sdk_mcp_server drops a result's
        _meta.
        """
        tool = mcp.types.Tool(
            name=TOOL_NAME,
            description=self._description,
            input_schema=mcp_tools_base.Tool.from_function(
                self.search
            ).parameters,
            output_schema=SearchResponse.model_json_schema(),
            annotations=_ANNOTATIONS,
        )

        async def on_list_tools(
            ctx: mcp.server.ServerRequestContext[dict[str, Any]],
            params: mcp.types.PaginatedRequestParams | None,
        ) -> mcp.types.ListToolsResult:
            return mcp.types.ListToolsResult(tools=[tool])

        async def on_call_tool(
            ctx: mcp.server.ServerRequestContext[dict[str, Any]],
            params: mcp.types.CallToolRequestParams,
        ) -> mcp.types.CallToolResult:
            return await self.search(**(params.arguments or {}))

        server = mcp.server.Server(
            SERVER_NAME, on_list_tools=on_list_tools, on_call_tool=on_call_tool
        )
        return _SdkServerConfig(
            type="sdk",
            name=SERVER_NAME,
            instance=server,
            timeout=_TOOL_TIMEOUT_S * 1000,
        )

    @contextlib.asynccontextmanager
    async def http_server(self) -> AsyncGenerator[tuple[str, ...]]:
        """Serves the search tool over localhost HTTP while the context is open.

        Yields:
            The Codex config overrides that connect Codex to the server.
        """
        logging.getLogger("mcp").setLevel(logging.WARNING)
        server = mcp.server.mcpserver.MCPServer(
            name=SERVER_NAME, log_level="WARNING"
        )
        server.add_tool(
            self.search,
            name=TOOL_NAME,
            description=self._description,
            annotations=_ANNOTATIONS,
        )
        port = _free_port()
        app = server.streamable_http_app(
            stateless_http=True, json_response=True, host="127.0.0.1"
        )
        uvicorn_server = _Uvicorn(
            uvicorn.Config(
                app, host="127.0.0.1", port=port, log_level="warning"
            )
        )
        serving = asyncio.create_task(uvicorn_server.serve())
        try:
            deadline = time.monotonic() + _STARTUP_TIMEOUT_S
            while not uvicorn_server.started:
                if serving.done() or time.monotonic() > deadline:
                    raise RuntimeError(
                        f"Index MCP server did not start on port {port}"
                    )
                await asyncio.sleep(0.05)
            yield _codex_overrides(f"http://127.0.0.1:{port}/mcp")
        finally:
            uvicorn_server.should_exit = True
            await serving
