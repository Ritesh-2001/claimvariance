"""Run a local Qwen model with MLX. Weights load only from an explicit local folder."""

import copy
import math
import time
from importlib.metadata import version
from pathlib import Path

from .evaluator import ModelError, Reply, Verdict
from .prompts import STATEMENT, VERDICTS, Messages

PREFILL = 2048


class MLXModel:
    """Implements evaluator.Model. Keeps the evidence of the latest question in memory."""

    def __init__(self, folder: Path):
        folder = Path(folder)
        if not (folder / "config.json").is_file():
            raise FileNotFoundError("expected a local model folder with config.json")
        import mlx.core as mx
        from mlx_lm import load

        if not mx.metal.is_available():
            raise RuntimeError("Metal is unavailable")
        self.mx = mx
        self.model, self.tokenizer = load(str(folder))
        self.text_model = self.model.language_model
        self.context = self.text_model.args.max_position_embeddings
        self.special = frozenset(self.tokenizer.get_added_vocab().values())
        # Snapshot folders are named by revision, so this pins weights and tokenizer.
        packages = ", ".join(f"{p} {version(p)}" for p in ("mlx", "mlx-lm", "transformers"))
        self.name = f"{folder.parent.parent.name}@{folder.name} ({packages})"
        self._shared: tuple[list[int], list, float] | None = None
        self._labels = [self._encode(word) for word in VERDICTS]
        if any(len(ids) != 1 for ids in self._labels) or self._labels[0] == self._labels[1]:
            raise RuntimeError("verdict words must be two different single tokens")

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _render(self, messages: Messages) -> str:
        for message in messages:
            if self.special.intersection(self._encode(message["content"])):
                raise ValueError("a prompt contains a control token")
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    def generate(
        self, messages: Messages, *, temperature: float, seed: int, max_tokens: int
    ) -> Reply:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        ids = self._encode(self._render(messages))
        if len(ids) + max_tokens > self.context:
            raise ModelError("prompt is too long")
        start, text, last = time.perf_counter(), "", None
        self.mx.random.seed(seed)
        try:
            for last in stream_generate(
                self.model,
                self.tokenizer,
                ids,
                max_tokens=max_tokens,
                sampler=make_sampler(temp=temperature),
                prefill_step_size=PREFILL,
            ):
                text += last.text
        except RuntimeError as error:
            raise ModelError(str(error)) from error
        seconds = time.perf_counter() - start
        return Reply(
            text, last.finish_reason == "stop", len(ids), last.generation_tokens, seconds
        )

    def _run(self, ids: list[int], cache: list):
        """Feed tokens and return the hidden state at the last one."""
        mx = self.mx
        for i in range(0, len(ids), PREFILL):
            hidden = self.text_model.model(mx.array([ids[i : i + PREFILL]]), cache)[:, -1:]
            mx.eval(hidden, [c.state for c in cache])
        return hidden

    def _read_shared(self, ids: list[int]) -> float:
        """Read the evidence once and keep the result. Returns the seconds it took."""
        from mlx_lm.models.cache import make_prompt_cache

        if self._shared is None or self._shared[0] != ids:
            self._shared = None
            start, cache = time.perf_counter(), make_prompt_cache(self.model)
            self._run(ids, cache)
            self._shared = ids, cache, time.perf_counter() - start
        return self._shared[2]

    def verdict(self, messages: Messages, *, reuse: bool = True) -> Verdict:
        """Probability of Yes against No for the next token.

        The output head runs in float32, because its native bfloat16 result is too coarse
        and would create artificial ties.
        """
        mx, lm = self.mx, self.text_model
        text = self._render(messages)
        ids = self._encode(text)
        if len(ids) >= self.context:
            raise ModelError("prompt is too long")
        for word, label in zip(VERDICTS, self._labels, strict=True):
            if self._encode(text + word) != ids + label:
                raise RuntimeError(f"{word} is not a single next token")
        # Drop the last tokens of the shared part, since they can merge with the statement.
        shared = self._encode(text[: text.rindex(STATEMENT)])[:-2]
        if ids[: len(shared)] != shared:
            raise RuntimeError("the evidence does not tokenize the same way in every prompt")
        try:
            shared_seconds = self._read_shared(shared)
            cache = copy.deepcopy(self._shared[1])
            if not reuse:
                from mlx_lm.models.cache import make_prompt_cache

                cache, shared = make_prompt_cache(self.model), []
            start = time.perf_counter()
            hidden = self._run(ids[len(shared) :], cache)
            tied = lm.args.tie_word_embeddings
            head = lm.model.embed_tokens.as_linear if tied else lm.lm_head
            logits = head(hidden.astype(mx.float32))[0, -1]
            logits = logits - mx.logsumexp(logits)
            yes, no = (logits[label[0]].item() for label in self._labels)
        except RuntimeError as error:
            raise ModelError(str(error)) from error
        return Verdict(
            margin=yes - no,
            mass=math.exp(yes) + math.exp(no),
            input_tokens=len(ids),
            output_tokens=1,
            seconds=time.perf_counter() - start,
            shared_tokens=len(shared),
            shared_seconds=shared_seconds if reuse else 0.0,
        )
