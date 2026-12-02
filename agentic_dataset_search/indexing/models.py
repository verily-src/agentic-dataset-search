"""The embedding and reranker models, served by vLLM in this process.

Each model is one vLLM AsyncLLM, data parallel across its GPUs, and runs while
its context is open.
"""

import asyncio
from collections.abc import Sequence
import dataclasses
import itertools
import os
from typing import Literal
from typing import Self

import numpy as np
import torch
import vllm
import vllm.config
import vllm.inputs
import vllm.renderers.chat_utils
from vllm.v1.engine import async_llm

from agentic_dataset_search.shared.clients import token_usage

# Both models' context length, from their model cards.
_MAX_MODEL_LEN = 32768
# Neither model has a KV cache, so vLLM reserves nothing for this share. It
# only refuses to start without this much of each GPU free. Enough for one
# model's weights, and low enough for a second model to start beside it.
_GPU_SHARE = 0.42
# PyTorch's allocator setting, read by vLLM's engine processes at startup.
# Lets a model reuse freed memory for passes of any size. Without it the first
# GPU, where both models run, ends up just short of full.
_ALLOCATOR_SETTING = "expandable_segments:True"


@dataclasses.dataclass(frozen=True)
class Pooled:
    """One prompt's pooled result and its length."""

    data: np.ndarray
    prompt_tokens: int


@dataclasses.dataclass(frozen=True)
class CallResult:
    """What one call to a model returned, for prompts submitted together.

    vLLM takes each prompt as its own request, but a provider bills a call
    over many documents, such as a rerank, as one request.
    """

    results: list[Pooled]
    usage: token_usage.Usage


class Model:
    """One model served by vLLM."""

    def __init__(
        self,
        name: str,
        task: Literal["embed", "classify"],
        pooler: vllm.config.PoolerConfig,
        gpus: int,
    ) -> None:
        """Starts the model.

        Args:
            name: The Hugging Face model.
            task: The pooling task.
            pooler: How vLLM pools the model's hidden states.
            gpus: How many GPUs it runs on, starting with the first.
        """
        self.name = name
        self._params = vllm.PoolingParams(task=task)
        self._ids = itertools.count()
        # vLLM answers a request only on the event loop its engine started on.
        self._loop = asyncio.get_running_loop()
        args = vllm.AsyncEngineArgs(
            model=name,
            runner="pooling",
            dtype="bfloat16",
            max_model_len=_MAX_MODEL_LEN,
            pooler_config=pooler,
            data_parallel_size=gpus,
            gpu_memory_utilization=_GPU_SHARE,
        )
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", _ALLOCATOR_SETTING)
        self._engine = async_llm.AsyncLLM.from_engine_args(args)
        self._tokenizer = self._engine.get_tokenizer()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self._engine.shutdown()

    def render(
        self,
        messages: list[vllm.renderers.chat_utils.ChatCompletionMessageParam],
    ) -> vllm.inputs.TextPrompt:
        """Returns the messages as one prompt in the model's chat template."""
        text = self._tokenizer.apply_chat_template(messages, tokenize=False)
        if not isinstance(text, str):
            raise TypeError(f"{self.name}'s template gave {text!r}")
        return {"prompt": text}

    async def encode(
        self, prompts: Sequence[vllm.inputs.TextPrompt]
    ) -> CallResult:
        """Pools each prompt, all submitted at once.

        Raises:
            ValueError: There are no prompts.
            vllm.exceptions.VLLMValidationError: A prompt is longer than the
                model's context.
        """
        return await asyncio.wrap_future(
            asyncio.run_coroutine_threadsafe(self._encode(prompts), self._loop)
        )

    async def _encode(
        self, prompts: Sequence[vllm.inputs.TextPrompt]
    ) -> CallResult:
        if not prompts:
            raise ValueError("encode needs at least one prompt")
        results = await asyncio.gather(*(self._one(p) for p in prompts))
        tokens = dataclasses.replace(
            token_usage.Tokens.zero(),
            input_tokens=sum(r.prompt_tokens for r in results),
        )
        return CallResult(results, token_usage.Usage.of(self.name, tokens))

    async def _one(self, prompt: vllm.inputs.TextPrompt) -> Pooled:
        request_id = f"{self.name}-{next(self._ids)}"
        final = None
        async for output in self._engine.encode(
            prompt,
            self._params,
            request_id,
            tokenization_kwargs={"add_special_tokens": False},
        ):
            final = output
        if final is None:
            raise RuntimeError(f"vLLM returned nothing for {request_id}")
        return Pooled(
            np.asarray(final.outputs.data, dtype=np.float32),
            len(final.prompt_token_ids),
        )


def embedder(name: str, gpus: int) -> Model:
    """Returns the embedding model, with L2-normalized vectors."""
    return Model(
        name,
        "embed",
        vllm.config.PoolerConfig(
            task="embed", pooling_type="MEAN", use_activation=True
        ),
        gpus,
    )


def reranker(name: str, gpus: int) -> Model:
    """Returns the reranker model, which scores a pair as its raw logit."""
    return Model(
        name,
        "classify",
        vllm.config.PoolerConfig(seq_pooling_type="MEAN", use_activation=False),
        gpus,
    )


def gpu_count() -> int:
    """Returns how many GPUs are visible, at least one."""
    return max(torch.cuda.device_count(), 1)
