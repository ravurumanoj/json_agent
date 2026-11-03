"""The agent loop: phases, tool calls, verification, compaction, delegation.

Part 4 of the agent core, and the one most callers touch.  It brings together
``json_agent_data.py`` (the data), ``json_agent_tools.py`` (the nine tools),
``json_agent_prompts.py`` (every word sent to the model) and
``json_agent_llm.py`` (how the model is called and measured).

What is inside:

1.  ``JsonAgentResult`` - what ``run()`` gives back.
2.  ``_RunState``      - everything that changes during one run.
3.  ``JsonAgent``      - the loop: phases, parallel tool calls, error policy,
    map-reduce compaction, delegation and usage counting.
4.  Helpers for compaction.
5.  ``create_json_agent`` / ``run_json_agent`` - the two functions most callers use.

How one turn works
------------------
The LLM replies with a one-line thought, some tool calls (or the final
answer), and - through the ``next_step`` control tool - the phase it wants
to go to next.  Python runs the tools, checks that the phase move is
allowed, and appends the results.  Python never suggests a phase; it only
steps in at a hard limit (context full, steps or time exhausted, error
budget spent), and every such override is recorded in
``result.debug.overrides``.

The phases are ``analyse`` (decide how to work), ``work`` (fetch and
calculate), ``compact`` (shrink the history without losing numbers),
``delegate`` (split the question across sub-agents), ``consolidate``
(combine their findings) and ``finish``.

Typical use::

    from json_agent_module.json_agent_core import create_json_agent

    agent = create_json_agent(llm=llm, data=clients, verbose=True)
    result = agent.run("What is the total equity value of C1001?")
    print(result.response, result.usage.tokens.total)
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

try:  # as a package: json_agent_module.json_agent_core
    from . import json_agent_prompts as prompts
    from .json_agent_data import (
        JsonAgentConfig,
        ToolError,
        ToolFailure,
        ToolResult,
        compact_json,
        estimate_tokens,
        resolve_path,
        to_number,
        tokenizer_name,
    )
    from .json_agent_llm import (
        DebugErrorEntry,
        DebugInfo,
        LlmError,
        LlmReply,
        PerCall,
        PhaseEntry,
        RateLimiter,
        StepEntry,
        ToolCallRequest,
        ToolUsage,
        Usage,
        Verbose,
        classify_llm_error,
        detect_adapter,
        extract_json_object,
    )
    from .json_agent_tools import DATA_TOOLS, ToolBox, build_tool_definitions
except ImportError:  # the core files dropped into a folder of their own
    import json_agent_prompts as prompts  # type: ignore[no-redef]
    from json_agent_data import (  # type: ignore[no-redef]
        JsonAgentConfig,
        ToolError,
        ToolFailure,
        ToolResult,
        compact_json,
        estimate_tokens,
        resolve_path,
        to_number,
        tokenizer_name,
    )
    from json_agent_llm import (  # type: ignore[no-redef]
        DebugErrorEntry,
        DebugInfo,
        LlmError,
        LlmReply,
        PerCall,
        PhaseEntry,
        RateLimiter,
        StepEntry,
        ToolCallRequest,
        ToolUsage,
        Usage,
        Verbose,
        classify_llm_error,
        detect_adapter,
        extract_json_object,
    )
    from json_agent_tools import DATA_TOOLS, ToolBox, build_tool_definitions  # type: ignore[no-redef]

__all__ = [
    "JsonAgent",
    "JsonAgentResult",
    "Citation",
    "JsonAgentConfig",
    "create_json_agent",
    "run_json_agent",
    "RateLimiter",
    "LlmError",
    "detect_adapter",
]


# ---------------------------------------------------------------------------
# 1. The result of a run
# ---------------------------------------------------------------------------

class Citation(BaseModel):
    """The figures in an answer that were worked out rather than read.

    One citation per tool call, so a single grouped ``aggregate`` behind a
    ten-row table is one entry with ten values, not ten entries.  Values read
    straight from the data are not cited at all: their absence is the signal
    that they come from the data as it stands.

    Attributes:
        label: what the figures are, taken from the answer's ``key_values``
            where one matches, otherwise built from the call.
        values: the figures this call produced, as the answer writes them.
        note: one line saying how they were worked out.
    """

    model_config = ConfigDict(extra="forbid")

    label: str
    values: list[str] = Field(default_factory=list)
    note: str


class JsonAgentResult(BaseModel):
    """What ``run()`` returns.

    Attributes:
        response: the answer in words, ready to show to a user.
        status: ``success``, ``partial``, ``llm_error``, ``invalid_input`` or ``timeout``.
        stopped_reason: why the loop ended.
        answer: the structured ``final_answer`` (key values, evidence, ...).
        verified: Python checked that every evidence path exists and that every
            number in the answer came from a tool result.  ``False`` means
            the answer is still shown, but it could not be backed up.
        citations: the figures in the answer that a tool worked out, and the
            ones no tool returned at all.  Everything else in the answer was
            read from the data, so it is deliberately not listed.
        usage: calls, tokens, timings.
        debug: errors, steps, phases, overrides.
        messages: the whole chat history, only when ``return_messages`` is on.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    response: str = ""
    status: Literal["success", "partial", "llm_error", "invalid_input", "timeout"] = "success"
    stopped_reason: str = "final_answer"
    answer: dict | None = None
    verified: bool = False
    citations: list[Citation] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    debug: DebugInfo = Field(default_factory=DebugInfo)
    messages: list[dict] | None = None
    tasks: list["JsonAgentResult"] | None = None
    load_report: list[dict] | None = None



# ---------------------------------------------------------------------------
# 2. Run state
# ---------------------------------------------------------------------------

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _numbers_in(text: str) -> set[float]:
    """Every number written in a piece of text."""
    found: set[float] = set()
    for item in _NUMBER_RE.findall(text):
        try:
            found.add(float(item))
        except ValueError:  # pragma: no cover - defensive
            pass
    return found


def _is_one_of(value: float, pool: set[float]) -> bool:
    """Did a tool really produce this number? (rounding of a cent is allowed)

    Used both to check the final answer and to check the facts that
    compaction keeps, so a number can never be invented at either point.
    """
    return any(abs(value - seen) <= max(0.01, abs(value) * 1e-6) for seen in pool)


# A number as a person writes it, so "1,284,500" is one number and not three.
# The boundaries keep identifiers out: the "-00532" of a code like CP-00532 is
# part of a name, not a figure anybody worked out.
_WRITTEN_NUMBER_RE = re.compile(r"(?<![\w.,-])-?\d[\d,]*(?:\.\d+)?(?![\w-])")

# Below this, a bare whole number written in the text and matching no tool
# result is a rank, a list position or a count the reader can see for
# themselves ("| 3 | CP-00593 |"), not a figure that was invented.  Figures
# in ``key_values`` are checked whatever their size: there the model is
# asserting a number rather than numbering a row.
_ENUMERATION_LIMIT = 20


def _all_numbers(value: Any, found: set[float]) -> None:
    """Every number inside a result, however deeply it is nested."""
    if isinstance(value, bool):
        return  # True is not 1 here
    if isinstance(value, (int, float)):
        found.add(float(value))
        return
    if isinstance(value, str):
        converted = to_number(value)
        if converted.status == "ok":
            found.add(float(converted.value))
        return
    if isinstance(value, Mapping):
        for item in value.values():
            _all_numbers(item, found)
    elif isinstance(value, list):
        for item in value:
            _all_numbers(item, found)


def _numbers_at(value: Any, keys: set[str], found: set[float]) -> None:
    """The numbers stored under any of ``keys``, however deeply nested.

    This is what separates a figure a tool worked out from one it merely read:
    in a ``query_records`` result only the ``compute`` aliases were worked out,
    the other fields are the data as it stands.
    """
    if isinstance(value, Mapping):
        for name, item in value.items():
            if name in keys:
                _all_numbers(item, found)
            else:
                _numbers_at(item, keys, found)
    elif isinstance(value, list):
        for item in value:
            _numbers_at(item, keys, found)


def _numbers_outside(value: Any, keys: set[str], found: set[float]) -> None:
    """Every number except the ones under ``keys``.

    The other half of the same split: an ``aggregate`` result is computed
    throughout except for the group keys, which are values read from records.
    """
    if isinstance(value, Mapping):
        for name, item in value.items():
            if name not in keys:
                _numbers_outside(item, keys, found)
    elif isinstance(value, list):
        for item in value:
            _numbers_outside(item, keys, found)
    else:
        _all_numbers(value, found)


def _looks_like_a_row_number(written: str, value: float) -> bool:
    """Is this the number of a row rather than a figure in it?"""
    return "." not in written and "," not in written and abs(value) <= _ENUMERATION_LIMIT


@dataclass
class _Produced:
    """What one tool call put into the run: the figures it worked out, and the
    values it only read."""

    result_id: str
    tool: str
    args: Mapping[str, Any]
    result: ToolResult
    computed: set[float] = field(default_factory=set)
    read: set[float] = field(default_factory=set)


@dataclass
class _CallRecord:
    """What happened the last time this exact tool call was made."""

    code: str | None
    count: int
    result: ToolResult | None


@dataclass
class _RunState:
    """Everything that changes during one run.

    Kept in its own object so one agent can answer several questions, one
    after another, without state leaking between them.
    """

    question: str
    messages: list[dict]
    usage: Usage
    debug: DebugInfo
    started: float
    phase: str = "analyse"
    iteration: int = 0
    final_answer: dict | None = None
    notes: list[str] = field(default_factory=list)
    phase_changed: bool = True
    calls: dict[str, _CallRecord] = field(default_factory=dict)
    tool_errors: int = 0
    turns_all_failed: int = 0
    turns_without_data: int = 0
    missing_streak: int = 0
    delegation_rounds: int = 0
    delegation_blocked: bool = False
    bad_plans: int = 0
    force_tool_choice: Any = None
    stopped_reason: str = "final_answer"
    status: str = "success"
    evidence_retry: bool = False
    text_retry: bool = False
    finished: bool = False
    verified: bool = False
    response_override: str | None = None
    sub_results: list["JsonAgentResult"] = field(default_factory=list)

    def elapsed(self) -> float:
        return time.monotonic() - self.started


def _fingerprint(name: str, arguments: Any) -> str:
    """Tool name + normalised arguments, used to spot repeated calls.

    A call that already failed is not run again: the LLM is told what it
    got last time and asked to change the arguments or finish.  A call that
    already succeeded is served from the cache.
    """
    try:
        normalised = json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)
    except Exception:  # pragma: no cover - defensive
        normalised = str(arguments)
    return f"{name}|{normalised}"


# ---------------------------------------------------------------------------
# 3. The agent
# ---------------------------------------------------------------------------


class JsonAgent:
    """Answers questions about JSON data with an LLM and the tools in ``json_agent_tools.py``.

    The LLM is passed in and used as it is: the agent never creates a model and
    never sets temperature or any other sampling option.

    Args:
        llm: a LangChain chat model, an OpenAI-compatible client, or any
            callable that takes text and returns text.
        data: the data for a single dataset (dict or list).
        datasets: several datasets as ``{"name": data}``.  Use this instead of
            ``data`` when the question spans more than one source.
        verbose: ``False``, ``True`` (one block per turn) or ``2`` (everything).
        model: the deployment / model name, needed only for a raw
            OpenAI-style client.
        config: a :class:`JsonAgentConfig` with the limits.  Every limit has
            a default, so this is only needed to change one.
        limiter: a shared :class:`RateLimiter`.  Pass the service's limiter
            so every agent draws on one quota, since the quota belongs to
            the deployment rather than to an agent.
        name: shown in verbose output and logs.
        sub_question: set for a sub-agent.  Appends block B9, which carries
            the sub-agent's own task, to the normal system prompt.
        upstream_findings: what earlier tasks found, for a sub-agent.

    Example:
        >>> agent = JsonAgent(llm, data=clients, verbose=True)        # doctest: +SKIP
        >>> result = agent.run("How many clients are there?")          # doctest: +SKIP
        >>> result.response                                            # doctest: +SKIP
        'There are 3 clients.'
    """

    def __init__(
        self,
        llm: Any,
        data: Any = None,
        *,
        datasets: Mapping[str, Any] | None = None,
        verbose: bool | int = False,
        model: str | None = None,
        config: JsonAgentConfig | None = None,
        limiter: "RateLimiter | None" = None,
        name: str = "agent",
        sub_question: str | None = None,
        upstream_findings: str | None = None,
        dataset_name: str = "data",
        mode: str = "auto",
        extra_context: str | None = None,
    ):
        if data is None and not datasets:
            raise ValueError("pass data=... for one dataset or datasets={...} for several")
        self.config = config or JsonAgentConfig()
        self.name = name
        self.adapter = detect_adapter(llm, model)
        self.box = ToolBox(dict(datasets) if datasets else {dataset_name: data}, self.config)
        self.limiter = limiter or RateLimiter(
            self.config.requests_per_minute,
            self.config.tokens_per_minute,
            self.config.max_concurrent_llm_calls,
        )
        self.verbose = Verbose(verbose, name)
        self._verbose_level = verbose
        self.sub_question = sub_question
        self.upstream_findings = upstream_findings
        # auto: the LLM chooses one agent or several, from the dataset sizes.
        # single / multi: the caller has decided, and Python enforces it.
        self.mode = mode if mode in ("auto", "single", "multi") else "auto"
        self.extra_context = extra_context
        self.tool_definitions = build_tool_definitions(prompts.TOOL_DESCRIPTIONS)
        self._tool_definition_tokens = estimate_tokens(self.tool_definitions)
        self._system_prompt: str | None = None
        self._prompt_versions: dict[str, str] = {}
        self._schema_tokens = 0

    # -- system prompt -----------------------------------------------------

    def system_prompt(self) -> str:
        """Build the system prompt once and reuse it, byte for byte.

        Rebuilding it per turn would change the cached prefix and make the
        provider re-charge the whole prompt on every call.
        """
        if self._system_prompt is None:
            catalog = self.box.dataset_catalog()
            schema = self.box.schema_blocks()
            reference = None
            if not self.adapter.supports_tools:
                reference = prompts.tool_reference(self.tool_definitions)
            text, versions = prompts.build_system_prompt(
                dataset_catalog=catalog,
                schema_summary=schema,
                several_datasets=len(self.box.store.datasets) > 1,
                answer_style=self.config.answer_style,
                tool_reference=reference,
                sub_question=self.sub_question,
                upstream_findings=self.upstream_findings,
            )
            if self.mode == "single":
                text += "\n\nThe caller has fixed this run to ONE agent: choose work, never delegate."
            elif self.mode == "multi":
                text += (
                    "\n\nThe caller has fixed this run to SEVERAL agents: choose delegate with a plan, "
                    "one task per independent part of the question."
                )
            if self.extra_context:
                text += "\n\n## Note\n" + self.extra_context
            self._system_prompt = text
            self._prompt_versions = versions
            self._schema_tokens = estimate_tokens(catalog) + estimate_tokens(schema)
        return self._system_prompt

    # -- public API --------------------------------------------------------

    def run(self, question: str) -> JsonAgentResult:
        """Answer one question (synchronous).

        Safe to call from a thread pool, for example from a FastAPI endpoint
        that is not async.  Inside a running event loop it starts its own loop
        in a worker thread, so it never clashes with the caller's loop.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.arun(question))

        box: dict[str, Any] = {}

        def worker() -> None:
            try:
                box["result"] = asyncio.run(self.arun(question))
            except BaseException as exc:  # pragma: no cover - re-raised below
                box["error"] = exc

        thread = threading.Thread(target=worker, name=f"json-agent-{self.name}")
        thread.start()
        thread.join()
        if "error" in box:
            raise box["error"]
        return box["result"]

    async def arun(self, question: str) -> JsonAgentResult:
        """Answer one question (asynchronous)."""
        if not isinstance(question, str) or not question.strip():
            return JsonAgentResult(
                response="No question was given.",
                status="invalid_input",
                stopped_reason="invalid_input",
            )

        state = self._start(question)
        try:
            await asyncio.wait_for(self._loop(state), timeout=self.config.timeout_seconds)
        except asyncio.TimeoutError:
            state.status = "timeout"
            state.stopped_reason = "timeout"
            self.verbose.event(f"the {self.config.timeout_seconds:.0f}s limit was reached", "red")
            if state.final_answer is None:
                self._answer_from_evidence(state, "the time limit was reached")
        except LlmError as error:
            state.status = "llm_error"
            state.stopped_reason = "llm_error"
            state.response_override = (
                f"The run stopped because the LLM call failed: {error.message}. "
                "Everything fetched before that is in debug.steps."
            )
            state.debug.errors.append(
                DebugErrorEntry(iteration=state.iteration, type="llm", message=error.message, code=str(error.status or ""))
            )
            self.verbose.event(f"LLM error: {error.message}", "red")
        return self._build_result(state)

    # -- the loop ---------------------------------------------------------

    def _start(self, question: str) -> _RunState:
        """Set up a fresh run: messages, counters and the first phase."""
        system = self.system_prompt()
        state = _RunState(
            question=question,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": question}],
            usage=Usage(),
            debug=DebugInfo(
                llm={"adapter": self.adapter.kind, "model": self.adapter.model_name},
                prompt_versions=dict(self._prompt_versions),
                datasets=self.box.dataset_facts(),
            ),
            started=time.monotonic(),
        )
        state.usage.token_breakdown.method = f"estimated with {tokenizer_name()}"
        state.debug.phases.append(PhaseEntry(phase="analyse", chosen_by="start"))
        self.verbose.write(f"[bold]question:[/bold] {question}" if self.verbose._console else f"question: {question}")
        return state

    async def _loop(self, state: _RunState) -> None:
        """Run turns until there is an answer, or a limit says stop."""
        while state.iteration < self.config.max_iterations and not state.finished:
            state.iteration += 1
            state.usage.iterations = state.iteration

            if state.elapsed() > self.config.timeout_seconds * 0.9 and state.phase != "finish":
                self._override(state, "finish", "the time limit is close")

            if state.phase_changed:
                state.messages.extend(
                    prompts.build_messages(state.phase, {"phase_changed": True, "status": None, "notes": []})
                )
                state.phase_changed = False
                state.debug.prompt_versions.update(prompts.phase_versions(state.phase))
            payload = state.messages + prompts.build_messages(
                state.phase,
                {"phase_changed": False, "status": self._status_line(state), "notes": list(state.notes)},
            )
            state.notes.clear()

            purpose = "consolidate" if state.phase == "consolidate" else "agent"
            reply = await self._call_llm(state, payload, purpose=purpose, tool_choice=state.force_tool_choice)
            state.force_tool_choice = None

            thought = self._thought_of(reply)
            self.verbose.turn(state.iteration, state.phase, thought)
            step = StepEntry(iteration=state.iteration, phase=state.phase, llm_note=thought)
            state.debug.steps.append(step)

            if not reply.tool_calls:
                if await self._handle_plain_text(state, reply):
                    break
                continue

            state.messages.append(self._assistant_message(reply))
            results = await self._execute(state, reply.tool_calls, step)
            for call, result in results:
                state.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": compact_json(result.for_llm()),
                    }
                )

            if await self._advance(state, results):
                break

            await self._check_limits(state)

        if not state.finished and state.final_answer is None:
            await self._forced_finish(state, f"the limit of {self.config.max_iterations} steps was reached")
            state.stopped_reason = state.stopped_reason or "max_iterations"

    def _status_line(self, state: _RunState) -> str:
        """The facts the LLM needs in order to decide for itself.

        Step, context size, errors used and time spent, all counted by
        Python.  Facts only: the line never tells the model what to do.
        """
        return prompts.status_line(
            phase=state.phase,
            step=state.iteration,
            max_steps=self.config.max_iterations,
            context_tokens=self._context_tokens(state),
            context_budget=self.config.context_budget_tokens,
            trigger_tokens=self.config.compaction_trigger_tokens,
            tool_errors=state.tool_errors,
            max_tool_errors=self.config.max_tool_errors_total,
            seconds=state.elapsed(),
            timeout=self.config.timeout_seconds,
        )

    def _context_tokens(self, state: _RunState) -> int:
        """How big the conversation is right now, including the tool definitions."""
        total = self._tool_definition_tokens + estimate_tokens(state.messages)
        state.usage.context.peak_tokens = max(state.usage.context.peak_tokens, total)
        return total

    # -- one LLM call ------------------------------------------------------

    async def _call_llm(
        self,
        state: _RunState,
        messages: list[dict],
        purpose: str = "agent",
        tool_choice: Any = None,
        tools: list[dict] | None = None,
        response_format: Any = None,
    ) -> LlmReply:
        """Call the LLM once, with rate limiting and retries for temporary errors.

        Permanent errors (auth, bad request, content filter, context length)
        stop the run at once; 429 / 5xx / timeouts are retried with backoff and
        jitter, honouring ``Retry-After``.
        """
        tool_list = self.tool_definitions if tools is None else tools
        estimated = estimate_tokens(messages) + (estimate_tokens(tool_list) if tool_list else 0) + 600
        attempt = 0
        while True:
            reservation = await self.limiter.reserve(estimated)
            started = time.monotonic()
            try:
                reply = await self.adapter.acomplete(
                    messages, tool_list, tool_choice=tool_choice, response_format=response_format
                )
            except LlmError as error:
                self.limiter.settle(reservation, estimated)
                attempt += 1
                if not error.temporary or attempt > self.config.llm_retries:
                    raise
                delay = error.retry_after or min(2 ** attempt + random.random(), 20)
                self.verbose.event(f"LLM error ({error.message}); retry {attempt} in {delay:.1f}s", "red")
                state.debug.warnings.append(
                    {"code": "llm_retry", "attempt": attempt, "message": error.message, "wait_seconds": delay}
                )
                await asyncio.sleep(delay)
                continue
            except Exception as exc:  # pragma: no cover - adapter bug
                self.limiter.settle(reservation, estimated)
                raise classify_llm_error(exc) from exc

            took = (time.monotonic() - started) * 1000
            self.limiter.settle(reservation, reply.total_tokens or estimated)
            self.limiter.note_headers(reply.rate_limit)
            self._count_call(state, reply, purpose, took, messages, tool_list)
            return reply

    def _count_call(
        self,
        state: _RunState,
        reply: LlmReply,
        purpose: str,
        took_ms: float,
        messages: list[dict],
        tools: list[dict],
    ) -> None:
        """Add one LLM call to the usage numbers."""
        usage = state.usage
        usage.llm_calls.total += 1
        setattr(usage.llm_calls, purpose, getattr(usage.llm_calls, purpose, 0) + 1)
        usage.tokens.prompt += reply.prompt_tokens
        usage.tokens.completion += reply.completion_tokens
        usage.tokens.total += reply.total_tokens or (reply.prompt_tokens + reply.completion_tokens)
        usage.tokens.reasoning += reply.reasoning_tokens
        usage.tokens.cached_prompt += reply.cached_tokens
        usage.timing_ms["llm"] = usage.timing_ms.get("llm", 0.0) + took_ms
        usage.per_call.append(
            PerCall(
                n=len(usage.per_call) + 1,
                purpose=purpose,
                prompt=reply.prompt_tokens,
                completion=reply.completion_tokens,
                ms=took_ms,
                tool_calls=len(reply.tool_calls),
                cached_prompt=reply.cached_tokens,
            )
        )
        self._add_breakdown(state, messages, tools)
        if state.debug.phases:
            state.debug.phases[-1].llm_calls += 1
        self.verbose.call(purpose, reply, took_ms)

    def _add_breakdown(self, state: _RunState, messages: list[dict], tools: list[dict]) -> None:
        """Estimate where the prompt tokens of this call went.

        The totals in ``usage`` are the provider's own; only this split
        between prompt, tools, schema and history is estimated.
        """
        breakdown = state.usage.token_breakdown
        if tools:
            breakdown.tool_definitions += self._tool_definition_tokens
        for index, message in enumerate(messages):
            role = message.get("role")
            content = message.get("content") or ""
            size = estimate_tokens(content) if content else 0
            if role == "system":
                breakdown.system_prompt += max(0, size - self._schema_tokens)
                breakdown.schema_context += min(size, self._schema_tokens)
            elif role == "tool":
                breakdown.tool_results += size
            elif role == "assistant":
                breakdown.assistant_messages += size + estimate_tokens(message.get("tool_calls") or [])
            elif index == 1:
                breakdown.user_query += size
            elif str(content).startswith("Findings so far"):
                breakdown.compaction_summaries += size
            else:
                breakdown.system_prompt += size

    # -- reading the reply -------------------------------------------------

    @staticmethod
    def _thought_of(reply: LlmReply) -> str | None:
        """The one-line thought from ``next_step``, or the reply text."""
        for call in reply.tool_calls:
            if call.name == "next_step":
                thought = call.arguments.get("thought")
                if thought:
                    return str(thought)
        return (reply.text or "").strip()[:300] or None

    @staticmethod
    def _assistant_message(reply: LlmReply) -> dict:
        """The assistant turn in OpenAI chat format, ready to append."""
        return {
            "role": "assistant",
            "content": reply.text or "",
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": compact_json(call.arguments)},
                }
                for call in reply.tool_calls
            ],
        }

    # -- running the tool calls of one reply --------------------------------

    async def _execute(
        self, state: _RunState, calls: Sequence[ToolCallRequest], step: StepEntry
    ) -> list[tuple[ToolCallRequest, ToolResult]]:
        """Check and run every tool call of one reply, the valid ones together."""
        allowed = set(prompts.PHASES[state.phase].tools) | {"next_step"}
        has_final = any(call.name == "final_answer" for call in calls)
        has_work = any(call.name not in ("final_answer", "next_step") for call in calls)

        prepared: list[tuple[ToolCallRequest, ToolResult | None]] = []
        for call in calls:
            prepared.append((call, self._pre_check(state, call, allowed, has_final and has_work)))

        semaphore = asyncio.Semaphore(self.config.max_parallel_tool_calls)
        runnable = [(index, call) for index, (call, ready) in enumerate(prepared) if ready is None]

        async def run_one(call: ToolCallRequest) -> tuple[ToolResult, float]:
            async with semaphore:
                started = time.monotonic()
                result = await asyncio.to_thread(self.box.run, call.name, call.arguments)
                return result, (time.monotonic() - started) * 1000

        timings: dict[int, float] = {}
        if runnable:
            done = await asyncio.gather(*(run_one(call) for _, call in runnable))
            for (index, _), (result, took) in zip(runnable, done):
                prepared[index] = (prepared[index][0], result)
                timings[index] = took

        parallel = len(runnable) > 1
        if parallel:
            state.usage.parallel.turns_with_parallel_calls += 1
        state.usage.parallel.max_calls_in_one_turn = max(
            state.usage.parallel.max_calls_in_one_turn, len(calls)
        )

        results: list[tuple[ToolCallRequest, ToolResult]] = []
        produced_data = False
        failures = 0
        for index, (call, result) in enumerate(prepared):
            assert result is not None
            took = timings.get(index, 0.0)
            self._count_tool(state, call, result, took)
            self.verbose.tool(call, result, took, parallel and index in timings)
            step.tool_calls.append(
                {
                    "id": call.id,
                    "name": call.name,
                    "args": call.arguments,
                    "status": "ok" if result.ok else "error",
                    "result_id": result.result_id,
                    "result_preview": compact_json(result.for_llm().get("data"))[:200] if result.ok else (result.error.message if result.error else ""),
                    "ms": round(took, 1),
                }
            )
            if result.ok and call.name in DATA_TOOLS:
                produced_data = True
            if not result.ok and call.name in DATA_TOOLS:
                failures += 1
            results.append((call, result))

        if failures and failures == sum(1 for call, _ in results if call.name in DATA_TOOLS):
            state.turns_all_failed += 1
        else:
            state.turns_all_failed = 0
        state.turns_without_data = 0 if produced_data else state.turns_without_data + 1
        return results

    def _pre_check(
        self, state: _RunState, call: ToolCallRequest, allowed: set[str], final_with_others: bool
    ) -> ToolResult | None:
        """Decide before running: reject, block, serve from cache, or go ahead.

        Returns the result to use, or ``None`` when the call should really run.
        """
        # Arguments that were not valid JSON.
        if call.broken:
            return self._reject(
                state, call, "invalid_argument", call.broken,
                hint="send the arguments as a JSON object",
                counts_as_error=True,
            )

        # final_answer must be called alone: anything sent with it runs first,
        # and the model is asked to finish on the next turn (note N4).
        if call.name == "final_answer" and final_with_others:
            state.notes.append(prompts.note("N4"))
            return self._reject(
                state, call, "invalid_argument",
                "final_answer was sent together with other tool calls, so it was not accepted",
                hint="call final_answer alone, after the other results are in",
            )

        # The phase does not allow this tool (note N8).  The tool list sent to
        # the model never changes, so this is checked here, not by sending
        # fewer tools, which would break the prompt cache.
        if call.name not in allowed and call.name in prompts.TOOL_DESCRIPTIONS:
            detail = f"Tool {call.name} is not available in phase {state.phase}; allowed: {', '.join(sorted(allowed))}"
            state.notes.append(prompts.note("N8", detail=detail))
            state.usage.tool_calls.rejected_by_phase += 1
            return self._reject(state, call, "invalid_argument", detail, hint="use one of the allowed tools")

        if call.name not in DATA_TOOLS:
            return None

        # Repeats and duplicates.
        fingerprint = _fingerprint(call.name, call.arguments)
        seen = state.calls.get(fingerprint)
        if seen is None:
            return None
        if seen.code is not None:
            if seen.count >= self.config.max_same_error:
                state.usage.tool_calls.blocked_repeats += 1
                message = prompts.note("N1", code=seen.code)
                self.verbose.event(f"blocked a repeated failing call to {call.name}", "red")
                return self._reject(state, call, "invalid_argument", message, hint="change the arguments or finish")
            return None
        if seen.result is not None:
            state.usage.tool_calls.duplicates += 1
            cached = seen.result.model_copy(deep=True)
            cached.notes = (cached.notes or []) + ["cached result of an identical earlier call"]
            self.verbose.event(f"served {call.name} from cache (identical call)")
            return cached
        return None

    def _reject(
        self,
        state: _RunState,
        call: ToolCallRequest,
        code: str,
        message: str,
        hint: str | None = None,
        counts_as_error: bool = False,
    ) -> ToolResult:
        """Build a refusal result without running the tool."""
        result = ToolResult(ok=False, tool=call.name, error=ToolError(code=code, message=message, hint=hint))
        result.result_id = "-"
        if counts_as_error:
            state.tool_errors += 1
            state.debug.errors.append(
                DebugErrorEntry(
                    iteration=state.iteration, type="tool_format", tool=call.name,
                    args=call.arguments, code=code, message=message, hint=hint,
                )
            )
        return result

    def _count_tool(self, state: _RunState, call: ToolCallRequest, result: ToolResult, took_ms: float) -> None:
        """Update the tool counters and remember this call for the repeat check."""
        counts = state.usage.tool_calls
        counts.total += 1
        entry = counts.by_tool.setdefault(call.name, ToolUsage())
        entry.calls += 1
        entry.ms += took_ms
        state.usage.timing_ms["tools"] = state.usage.timing_ms.get("tools", 0.0) + took_ms

        if result.ok:
            counts.succeeded += 1
        else:
            counts.failed += 1
            entry.errors += 1

        if call.name not in DATA_TOOLS or result.result_id == "-":
            return

        fingerprint = _fingerprint(call.name, call.arguments)
        seen = state.calls.get(fingerprint)
        if result.ok:
            state.calls[fingerprint] = _CallRecord(None, (seen.count + 1) if seen else 1, result)
            return

        code = result.error.code if result.error else "unknown"
        state.calls[fingerprint] = _CallRecord(code, (seen.count + 1) if seen else 1, None)
        state.tool_errors += 1
        state.debug.errors.append(
            DebugErrorEntry(
                iteration=state.iteration,
                type="tool_internal" if code == "internal_error" else "tool_data",
                tool=call.name,
                args=call.arguments,
                code=code,
                message=result.error.message if result.error else "",
                hint=result.error.hint if result.error else None,
                repeat_count=state.calls[fingerprint].count,
                details=result.error.details if result.error else None,
            )
        )
        if result.issues:
            for issue in result.issues:
                state.debug.warnings.append(issue.model_dump(exclude_none=True))

    # -- phases.  The LLM picks; Python checks the move and enforces limits --

    FINAL_CHOICE = {"type": "function", "function": {"name": "final_answer"}}

    async def _advance(
        self,
        state: _RunState,
        results: Sequence[tuple[ToolCallRequest, ToolResult]],
    ) -> bool:
        """Read ``next_step`` / ``final_answer`` and move to the next phase.

        Returns ``True`` when the run is finished.
        """
        final_args: dict | None = None
        step_args: dict | None = None
        step_calls = 0
        for call, result in results:
            if not result.ok:
                continue
            if call.name == "final_answer":
                final_args = result.data
            elif call.name == "next_step":
                step_calls += 1
                step_args = result.data

        if step_calls > 1:
            state.debug.warnings.append({"code": "two_next_step_calls", "iteration": state.iteration})
            self.verbose.event("two next_step calls in one reply; the last one counts")

        if final_args is not None:
            return await self._accept_answer(state, final_args)

        thought = (step_args or {}).get("thought")
        if thought and state.debug.phases:
            state.debug.phases[-1].thought = str(thought)

        requested = (step_args or {}).get("next_phase")
        if requested is None:
            state.missing_streak += 1
            state.debug.missing_next_step += 1
            if state.missing_streak >= 2:
                state.notes.append(prompts.note("N7"))
            return False

        state.missing_streak = 0
        allowed = self._allowed_next(state)
        if requested not in allowed:
            detail = f"Phase {requested} is not available from {state.phase}; allowed: {', '.join(allowed)}"
            state.notes.append(prompts.note("N8", detail=detail))
            self.verbose.event(detail)
            return False

        await self._enter_phase(state, requested, step_args or {}, chosen_by="llm")
        return state.finished

    def _allowed_next(self, state: _RunState) -> tuple[str, ...]:
        """Where the run may go next, narrowed by the mode and the limits.

        ``mode="single"`` removes ``delegate`` entirely; so does running out
        of delegation rounds, or having a plan refused.
        """
        phase = state.phase
        allowed = prompts.PHASES[phase].next_phases
        if state.delegation_blocked or state.delegation_rounds >= self.config.max_delegation_rounds:
            allowed = tuple(name for name in allowed if name != "delegate")
        if phase == "analyse":
            if self.mode == "single":
                allowed = tuple(name for name in allowed if name != "delegate")
            elif self.mode == "multi":
                allowed = tuple(name for name in allowed if name != "work")
        return allowed

    async def _enter_phase(self, state: _RunState, phase: str, args: Mapping[str, Any], chosen_by: str = "llm") -> None:
        """Run what the new phase needs and set the agent up for the next turn."""
        if phase == "compact":
            state.debug.phases.append(PhaseEntry(phase="compact", chosen_by=chosen_by))
            await self._compact(state, [str(item) for item in (args.get("keep") or [])])
            state.debug.phases.append(PhaseEntry(phase=state.phase, chosen_by="python", thought="back after compaction"))
            return

        if phase == "delegate":
            state.debug.phases.append(PhaseEntry(phase="delegate", chosen_by=chosen_by))
            await self._delegate(state, list(args.get("plan") or []))
            return

        if phase == state.phase:
            return

        state.phase = phase
        state.phase_changed = True
        state.debug.phases.append(PhaseEntry(phase=phase, chosen_by=chosen_by))
        if phase == "finish":
            state.force_tool_choice = self.FINAL_CHOICE

    async def _accept_answer(self, state: _RunState, answer: dict) -> bool:
        """Check the answer against the data, then end the run."""
        ok, problems = self._verify(answer)
        if not ok and not state.evidence_retry:
            state.evidence_retry = True
            state.notes.append(prompts.note("N6", value="; ".join(problems)[:300]))
            state.force_tool_choice = self.FINAL_CHOICE
            self.verbose.event(f"the answer could not be checked: {problems[0]}", "red")
            state.debug.warnings.append({"code": "evidence_check_failed", "problems": problems})
            if state.phase != "finish":
                await self._enter_phase(state, "finish", {}, chosen_by="python")
            return False

        state.final_answer = answer
        state.verified = ok
        state.finished = True
        state.stopped_reason = "final_answer"
        if problems:
            state.debug.warnings.append({"code": "evidence_check_failed", "problems": problems})
        return True

    def _verify(self, answer: Mapping[str, Any]) -> tuple[bool, list[str]]:
        """Do the evidence paths exist, and did a tool really return these numbers?

        This is a cheap guard against an answer that looks right but contains a
        number nothing produced.
        """
        problems: list[str] = []
        for reference in answer.get("evidence") or []:
            if not isinstance(reference, Mapping):
                continue
            path = list(reference.get("path") or [])
            try:
                dataset = self.box.store.get(reference.get("dataset"))
                resolve_path(dataset.data, path)
            except ToolFailure as failure:
                problems.append(f"evidence path {path} does not exist ({failure.message})")

        numbers = self._evidence_numbers()
        for item in answer.get("key_values") or []:
            if not isinstance(item, Mapping):
                continue
            converted = to_number(item.get("value"))
            if converted.status != "ok":
                continue
            value = float(converted.value)
            if not _is_one_of(value, numbers):
                problems.append(
                    f"the value {item.get('value')} for {item.get('label')!r} was not returned by any tool"
                )
        return (not problems, problems)

    def _evidence_numbers(self) -> set[float]:
        """Every number any tool returned in this run (used by the check above)."""
        found: set[float] = set()
        for produced in self._number_sources():
            found |= produced.computed | produced.read
        return found

    def _number_sources(self) -> list[_Produced]:
        """Each successful data call, split into what it worked out and what it read.

        The split is per tool, because only the tool knows which part of its
        own result is arithmetic:

        * ``calculate`` works out one number; the variables were passed in.
        * ``aggregate`` works out everything except the group keys.
        * ``query_records`` and ``join_records`` work out their ``compute``
          aliases and read the rest.
        * the tools that only look things up work nothing out.
        """
        sources: list[_Produced] = []
        for result_id, entry in self.box.evidence.items():
            result = entry["result"]
            # Only what a data tool returned counts. The stored final_answer
            # must not be allowed to confirm its own numbers.
            if not result.ok or entry["tool"] not in DATA_TOOLS:
                continue
            args = entry.get("args") or {}
            produced = _Produced(result_id=result_id, tool=entry["tool"], args=args, result=result)
            data = result.data
            if produced.tool == "calculate":
                _all_numbers((data or {}).get("result") if isinstance(data, Mapping) else data, produced.computed)
                _all_numbers((data or {}).get("variables") if isinstance(data, Mapping) else None, produced.read)
            elif produced.tool == "aggregate":
                group_keys = {str(name) for name in (args.get("group_by") or [])}
                _numbers_outside(data, group_keys, produced.computed)
                _numbers_at(data, group_keys, produced.read)
            elif produced.tool in ("query_records", "join_records"):
                aliases = {str(name) for name in (args.get("compute") or {})}
                if aliases:
                    _numbers_at(data, aliases, produced.computed)
                _numbers_outside(data, aliases, produced.read)
            else:
                produced.read |= _numbers_in(compact_json(data))
            sources.append(produced)
        return sources

    # -- citations ----------------------------------------------------------

    def _citations(
        self, answer: Mapping[str, Any], question: str = "", sourced: set[float] | None = None
    ) -> list[Citation]:
        """The figures in the answer that were worked out rather than read.

        Both ``key_values`` and the answer text are read, because a computed
        figure often sits in a table the answer builds rather than in the
        key values beside it.  A figure that only ever came from a lookup is
        left out: everything absent from this list is the data as it stands.

        Numbers the question itself contained are skipped.  "the top 5" comes
        back in the answer as a 5 that no tool returned, and calling the
        user's own number AI-generated would be noise.

        ``sourced`` are figures a sub-agent already accounted for.  Its tool
        calls happened in a toolbox of its own, so without this the
        consolidator would report every one of its findings as having no
        source.
        """
        sources = self._number_sources()
        accounted = _numbers_in(question) | (sourced or set())
        groups: dict[str, dict[str, Any]] = {}

        def remember(key: str, produced: _Produced | None, label: str, written: str, value: float) -> None:
            group = groups.setdefault(
                key, {"produced": produced, "labels": [], "values": [], "seen": set()}
            )
            if any(_is_one_of(value, {other}) for other in group["seen"]):
                return  # the same figure, written twice
            group["seen"].add(value)
            group["values"].append(written)
            if label and label not in group["labels"]:
                group["labels"].append(label)

        for label, written in self._stated_numbers(answer):
            converted = to_number(written)
            if converted.status != "ok":
                continue
            value = float(converted.value)
            worked_out = next((item for item in sources if _is_one_of(value, item.computed)), None)
            if worked_out is not None:
                # A figure produced both by a lookup and by a calculation is
                # called calculated: saying that the other way round is the
                # mistake that costs the reader their trust.
                remember(worked_out.result_id, worked_out, label, written, value)
            elif (
                not any(_is_one_of(value, item.read) for item in sources)
                and not _is_one_of(value, accounted)
                and not (not label and _looks_like_a_row_number(written, value))
            ):
                remember("", None, label, written, value)

        citations: list[Citation] = []
        for group in groups.values():
            produced = group["produced"]
            citations.append(
                Citation(
                    label=self._citation_label(group["labels"], group["values"], produced),
                    values=group["values"],
                    note=self._citation_note(produced),
                )
            )
        return citations

    @staticmethod
    def _stated_numbers(answer: Mapping[str, Any]) -> list[tuple[str, str]]:
        """Every figure the answer states, as (label, the way it is written).

        The key values come first so their labels win over the bare numbers
        found in the text.
        """
        stated: list[tuple[str, str]] = []
        for item in answer.get("key_values") or []:
            if isinstance(item, Mapping) and item.get("value") is not None:
                stated.append((str(item.get("label") or ""), str(item["value"])))
        for written in _WRITTEN_NUMBER_RE.findall(str(answer.get("answer") or "")):
            stated.append(("", written))
        return stated

    @staticmethod
    def _citation_label(labels: list[str], values: list[str], produced: _Produced | None) -> str:
        """Name the figures: the answer's own label where it covers them.

        A grouped call produces more figures than the answer labels - a table
        of ten totals beside one labelled headline - and borrowing that one
        label for all ten would name the rows wrongly.  There the call itself
        is the honest description.
        """
        if labels and len(labels) >= len(values):
            return ", ".join(labels[:3])
        if produced is None:
            return "Figures with no source"
        if produced.tool == "calculate":
            return str(produced.args.get("expression") or "Calculation")
        if produced.tool == "aggregate":
            metrics = produced.args.get("metrics") or [{}]
            first = metrics[0] if isinstance(metrics[0], Mapping) else {}
            name = str(first.get("expr") or first.get("field") or first.get("alias") or first.get("op") or "Aggregate")
            group_by = produced.args.get("group_by") or []
            return f"{name} by {', '.join(str(key) for key in group_by[:2])}" if group_by else name
        aliases = list(produced.args.get("compute") or {})
        return ", ".join(str(name) for name in aliases[:3]) or produced.tool

    @staticmethod
    def _citation_note(produced: _Produced | None) -> str:
        """One line on how the figures were worked out."""
        if produced is None:
            return "AI-generated: not returned by any tool"

        if produced.tool == "calculate":
            how = str(produced.args.get("expression") or "")
            variables = produced.args.get("variables") or {}
            if isinstance(variables, Mapping) and variables:
                inputs = ", ".join(f"{name}={value}" for name, value in list(variables.items())[:4])
                how = f"{how} where {inputs}"
        elif produced.tool == "aggregate":
            parts = []
            for metric in produced.args.get("metrics") or []:
                if not isinstance(metric, Mapping):
                    continue
                subject = metric.get("expr") or metric.get("field")
                parts.append(f"{metric.get('op')} of {subject}" if subject else str(metric.get("op")))
            how = ", ".join(parts[:3]) or "aggregate"
            group_by = produced.args.get("group_by") or []
            if group_by:
                how += " grouped by " + ", ".join(str(name) for name in group_by[:3])
            used = getattr(produced.result.stats, "values_used", None) if produced.result.stats else None
            if used is not None:
                how += f", {used} values"
        else:
            compute = produced.args.get("compute") or {}
            how = ", ".join(f"{name} = {expression}" for name, expression in list(compute.items())[:3])
            how = how or produced.tool

        if len(how) > 160:
            how = how[:157] + "..."
        return f"AI-calculated: {how} ({produced.tool}, {produced.result_id})"

    # -- a plain text reply with no tool call -------------------------------

    async def _handle_plain_text(self, state: _RunState, reply: LlmReply) -> bool:
        """Deal with a model that answered in words instead of calling a tool."""
        text = (reply.text or "").strip()
        state.messages.append({"role": "assistant", "content": text})

        if state.usage.tool_calls.succeeded == 0 and state.iteration == 1:
            # Nothing was fetched yet, so this is an answer such as "the data
            # does not cover that". It is accepted as it is, with no retry.
            state.final_answer = {"answer": text or "The model returned an empty reply."}
            state.debug.answer_format = "plain_text"
            state.verified = False
            state.finished = True
            state.stopped_reason = "final_answer"
            return True

        if not state.text_retry:
            state.text_retry = True
            state.notes.append(prompts.note("N9"))
            state.force_tool_choice = self.FINAL_CHOICE
            state.debug.answer_format = "final_answer_after_retry"
            self.verbose.event("the reply had no tool call; asking again for final_answer")
            return False

        state.final_answer = {"answer": text or "The model returned an empty reply."}
        state.debug.answer_format = "plain_text"
        state.verified = False
        state.finished = True
        state.stopped_reason = "final_answer"
        return True

    # -- hard limits: the only place Python overrules the LLM ---------------

    async def _check_limits(self, state: _RunState) -> None:
        """Step in only where the run would otherwise break or never end."""
        if state.finished:
            return

        context = self._context_tokens(state)
        if context >= self.config.context_budget_tokens:
            self._record_override(state, "compact", f"context reached {context} tokens")
            await self._compact(state, [])
            return

        limit_reason = None
        if state.tool_errors >= self.config.max_tool_errors_total:
            limit_reason = f"{state.tool_errors} tool errors (limit {self.config.max_tool_errors_total})"
            state.stopped_reason = "error_limit"
        elif state.turns_all_failed >= 3:
            limit_reason = "three turns in a row where every tool call failed"
            state.stopped_reason = "error_limit"
        elif state.turns_without_data >= 3:
            limit_reason = "three turns in a row with no new data"
            state.stopped_reason = "no_progress"
        elif state.usage.tool_calls.duplicates > self.config.max_duplicate_calls:
            limit_reason = f"{state.usage.tool_calls.duplicates} identical calls"
            state.stopped_reason = "no_progress"

        if limit_reason and state.phase != "finish":
            self._record_override(state, "finish", limit_reason)
            state.phase = "finish"
            state.phase_changed = True
            state.force_tool_choice = self.FINAL_CHOICE
            state.status = "partial"
            state.messages.append({"role": "user", "content": prompts.forced_finish_prompt(limit_reason)})

    def _record_override(self, state: _RunState, phase: str, reason: str) -> None:
        """Note that Python, not the LLM, chose this phase.

        Recorded in ``result.debug.overrides`` so a run that was cut short
        can be told apart from one that finished on its own.
        """
        state.debug.overrides.append(
            {"iteration": state.iteration, "from": state.phase, "forced": phase, "reason": reason}
        )
        state.debug.phases.append(PhaseEntry(phase=phase, chosen_by="limit", thought=reason))
        self.verbose.event(f"forced {phase}: {reason}", "red")

    def _override(self, state: _RunState, phase: str, reason: str) -> None:
        """Force a phase without running it (used for the time limit)."""
        self._record_override(state, phase, reason)
        state.phase = phase
        state.phase_changed = True
        state.status = "partial"
        state.stopped_reason = "timeout" if "time" in reason else state.stopped_reason
        if phase == "finish":
            state.force_tool_choice = self.FINAL_CHOICE
            state.messages.append({"role": "user", "content": prompts.forced_finish_prompt(reason)})

    async def _forced_finish(self, state: _RunState, reason: str) -> None:
        """One last call with tools turned off except ``final_answer``.

        Restricting it with ``tool_choice`` rather than a shorter tool list
        keeps the prompt cache intact.
        """
        if state.final_answer is not None:
            return
        state.status = "partial"
        payload = state.messages + [{"role": "user", "content": prompts.forced_finish_prompt(reason)}]
        try:
            reply = await self._call_llm(state, payload, purpose="final", tool_choice=self.FINAL_CHOICE)
        except LlmError as error:
            state.debug.errors.append(
                DebugErrorEntry(iteration=state.iteration, type="llm", message=error.message)
            )
            self._answer_from_evidence(state, reason)
            return

        for call in reply.tool_calls:
            if call.name == "final_answer":
                result = self.box.run("final_answer", call.arguments)
                if result.ok:
                    state.final_answer = result.data
                    ok, problems = self._verify(result.data)
                    state.verified = ok
                    state.finished = True
                    return
        if (reply.text or "").strip():
            state.final_answer = {"answer": reply.text.strip()}
            state.debug.answer_format = "plain_text"
            state.finished = True
            return
        self._answer_from_evidence(state, reason)

    def _answer_from_evidence(self, state: _RunState, reason: str) -> None:
        """Build an answer from the stored results when no LLM call is possible.

        Nothing is invented: it reports what was found and why it stopped
        The evidence store is never shrunk, so this is always possible.
        """
        found = [
            f"{entry['result'].result_id} ({entry['tool']}): {compact_json(entry['result'].data)[:200]}"
            for entry in self.box.evidence.values()
            if entry["result"].ok and entry["tool"] in DATA_TOOLS
        ][-5:]
        text = f"I could not finish the answer: {reason}."
        if found:
            text += " What the tools returned so far:\n- " + "\n- ".join(found)
        state.final_answer = {
            "answer": text,
            "unavailable": [{"what": state.question, "reason": reason}],
        }
        state.status = "partial"
        state.verified = False
        state.finished = True

    # -- compaction ---------------------------------------------------------

    async def _compact(self, state: _RunState, keep: Sequence[str]) -> None:
        """Shrink the history with map-reduce, losing no numbers.

        Free clean-up first (drop exact duplicates and errors that were
        fixed later, no LLM needed).  If that is not enough, the older
        turns are split into chunks, one LLM call per chunk pulls out the
        facts, and the facts are merged.  The last two turns, the system
        prompt, the schema and the question are always kept as they are.
        """
        before = self._context_tokens(state)
        blocks = _split_blocks(state.messages)
        freed = _free_cleanup(blocks)
        if freed:
            state.messages = _join_blocks(state.messages, blocks)
            self.verbose.event(f"compaction: removed {freed} repeated or fixed-up block(s) for free")

        after_free = self._context_tokens(state)
        if after_free <= self.config.compaction_target_tokens:
            state.usage.context.compactions += 1
            state.usage.context.tokens_before_after.append([before, after_free])
            return

        keep_ids = {str(item).upper() for item in keep}
        protected, shrinkable = _choose_blocks(blocks, keep_ids, keep_last=2)
        if not shrinkable:
            state.usage.context.compactions += 1
            state.usage.context.tokens_before_after.append([before, after_free])
            return

        chunks = _chunk_blocks(shrinkable, self.config.map_chunk_tokens)
        facts: list[dict] = []
        dead_ends: list[str] = []
        kept_raw: list[dict] = []

        async def map_one(chunk_blocks: list[dict], text: str) -> None:
            parsed = await self._json_call(
                state,
                prompts.map_prompt(state.question, text),
                purpose="compaction",
                expected=("facts", "dead_ends"),
            )
            if parsed is None:
                # The model could not give usable JSON for this chunk, so keep
                # the chunk unshrunk.  Losing data is worse than a big context.
                for block in chunk_blocks:
                    kept_raw.extend(block["messages"])
                state.debug.errors.append(
                    DebugErrorEntry(
                        iteration=state.iteration,
                        type="compaction",
                        message="the map reply was not valid JSON twice; this part was kept unshrunk",
                    )
                )
                return
            facts.extend(item for item in (parsed.get("facts") or []) if isinstance(item, dict))
            dead_ends.extend(str(item) for item in (parsed.get("dead_ends") or []))

        await asyncio.gather(*(map_one(group, text) for group, text in chunks))

        facts = _dedupe_facts(facts)
        if estimate_tokens(facts) > self.config.map_chunk_tokens:
            reduced = await self._json_call(
                state,
                prompts.reduce_prompt(state.question, compact_json(facts)),
                purpose="compaction",
                expected=("facts",),
            )
            if reduced and reduced.get("facts"):
                facts = _dedupe_facts([item for item in reduced["facts"] if isinstance(item, dict)])

        facts = self._check_numbers(state, facts)

        summary = prompts.note(
            "N5",
            result_ids=", ".join(sorted({str(fact.get("source")) for fact in facts if fact.get("source")})) or "earlier results",
            findings="\n".join(
                f"- {fact.get('fact', '')}"
                + (f" = {fact.get('value')}" if fact.get("value") not in (None, "") else "")
                + (f" [{fact.get('source')}]" if fact.get("source") else "")
                for fact in facts
            )
            or "- (nothing could be extracted)",
        )
        if dead_ends:
            summary += "\nTried and led nowhere: " + "; ".join(dict.fromkeys(dead_ends))

        head = state.messages[:2]
        tail = [message for block in protected for message in block["messages"]]
        state.messages = head + kept_raw + [{"role": "user", "content": summary}] + tail

        after = self._context_tokens(state)
        state.usage.context.compactions += 1
        state.usage.context.tokens_before_after.append([before, after])
        self.verbose.event(f"compaction: {before} -> {after} tokens, {len(facts)} fact(s) kept")

    async def _json_call(
        self, state: _RunState, prompt: str, purpose: str, expected: Sequence[str]
    ) -> dict | None:
        """One LLM call that must answer with JSON; one retry, then give up."""
        messages = [{"role": "user", "content": prompt}]
        for attempt in range(2):
            try:
                reply = await self._call_llm(
                    state,
                    messages,
                    purpose=purpose,
                    tools=[],
                    response_format={"type": "json_object"},
                )
            except LlmError as error:
                state.debug.errors.append(
                    DebugErrorEntry(iteration=state.iteration, type="compaction", message=error.message)
                )
                return None
            parsed = extract_json_object(reply.text)
            if isinstance(parsed, dict) and any(key in parsed for key in expected):
                return parsed
            if attempt == 0:
                messages = messages + [
                    {"role": "assistant", "content": reply.text or ""},
                    {
                        "role": "user",
                        "content": "That was not valid JSON of the required shape. Reply with JSON only, "
                        f"containing the keys: {', '.join(expected)}.",
                    },
                ]
        return None

    def _check_numbers(self, state: _RunState, facts: list[dict]) -> list[dict]:
        """Every number in a fact must appear in its source result.

        A number that does not match is replaced by the raw snippet of the
        source, so compaction can never quietly change a value.
        """
        checked: list[dict] = []
        for fact in facts:
            source = str(fact.get("source") or "").upper()
            entry = self.box.evidence.get(source)
            text = f"{fact.get('fact', '')} {fact.get('value', '')}"
            numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
            if not numbers or entry is None:
                checked.append(fact)
                continue
            source_text = compact_json(entry["result"].data)
            source_numbers = _numbers_in(source_text)
            bad = []
            for raw in numbers:
                value = to_number(raw)
                if value.status != "ok":
                    continue
                if not _is_one_of(float(value.value), source_numbers):
                    bad.append(raw)
            if bad:
                checked.append(
                    {
                        "fact": f"(numbers could not be confirmed, raw result kept) {fact.get('fact', '')}",
                        "value": source_text[:300],
                        "source": source,
                    }
                )
                state.debug.warnings.append(
                    {"code": "compaction_number_mismatch", "source": source, "numbers": bad}
                )
            else:
                checked.append(fact)
        return checked

    # -- delegation: split the question across sub-agents -------------------

    async def _delegate(self, state: _RunState, plan: list[Any]) -> None:
        """Run the plan's tasks as sub-agents in waves, then consolidate."""
        tasks = [dict(task) for task in plan if isinstance(task, Mapping)]
        problem = self._check_plan(tasks)
        if problem:
            # One retry with the error shown, then stay in work.  A plan that
            # is wrong twice is not worth a third LLM call.
            state.bad_plans += 1
            state.debug.warnings.append({"code": "invalid_plan", "problem": problem, "attempt": state.bad_plans})
            self.verbose.event(f"plan refused: {problem}", "red")
            if state.bad_plans >= 2:
                state.notes.append(
                    f"The plan could not be used again ({problem}). Carry on in work with the tools yourself; "
                    "delegate is no longer available."
                )
                state.delegation_blocked = True
            else:
                state.notes.append(
                    f"The plan could not be used: {problem}. Send a corrected plan, or carry on in work."
                )
            return

        state.delegation_rounds += 1
        state.debug.plan = tasks
        waves = _waves(tasks)
        # Findings travel between agents as structured values, not free text,
        # so numbers move between them exactly rather than through prose.
        findings: dict[str, dict] = {}
        reports: list[dict] = []
        sub_results: list[JsonAgentResult] = []

        for wave in waves:
            runnable = []
            for task in wave:
                blocked = [
                    parent for parent in task.get("depends_on", [])
                    if findings.get(parent, {}).get("status") not in ("success", "partial")
                ]
                if blocked:
                    # A task whose input failed is skipped and the consolidator
                    # is told, so the answer can say what is missing.
                    reason = f"skipped because task(s) {', '.join(blocked)} did not succeed"
                    findings[task["id"]] = {"status": "skipped", "answer": reason}
                    reports.append({"id": task["id"], "status": "skipped", "answer": reason})
                    self.verbose.event(f"task {task['id']}: {reason}", "red")
                    continue
                runnable.append(task)

            if not runnable:
                continue
            self.verbose.event(f"running {len(runnable)} task(s) in parallel: {', '.join(t['id'] for t in runnable)}")
            outcomes = await asyncio.gather(
                *(self._run_task(state, task, findings) for task in runnable), return_exceptions=True
            )
            for task, outcome in zip(runnable, outcomes):
                if isinstance(outcome, BaseException):
                    findings[task["id"]] = {"status": "failed", "answer": str(outcome)}
                    reports.append({"id": task["id"], "status": "failed", "answer": str(outcome)})
                    continue
                sub_results.append(outcome)
                findings[task["id"]] = {
                    "status": outcome.status,
                    "answer": outcome.response,
                    "key_values": (outcome.answer or {}).get("key_values"),
                    "evidence": (outcome.answer or {}).get("evidence"),
                }
                reports.append({"id": task["id"], "sub_question": task["sub_question"], **findings[task["id"]]})

        # Report the tasks in plan order, not in the order they finished, so
        # the same question gives the same output every time.
        order = {task["id"]: index for index, task in enumerate(tasks)}
        reports.sort(key=lambda item: order.get(item["id"], 99))
        state.debug.tasks = reports
        state.sub_results = sub_results

        state.messages.append(
            {
                "role": "user",
                "content": prompts.consolidate_input(
                    state.question,
                    "\n".join(
                        f"[{report['id']}] {report.get('sub_question', '')}\n"
                        f"  status: {report.get('status')}\n"
                        f"  answer: {report.get('answer')}\n"
                        f"  key values: {compact_json(report.get('key_values') or [])}"
                        for report in reports
                    ),
                ),
            }
        )
        state.phase = "consolidate"
        state.phase_changed = True
        state.debug.phases.append(PhaseEntry(phase="consolidate", chosen_by="python"))

    def _check_plan(self, tasks: list[dict]) -> str | None:
        """Is the plan usable? (known datasets, unique ids, no circular waits)"""
        if not tasks:
            return "the plan is empty"
        if len(tasks) > self.config.max_datasets:
            return f"too many tasks ({len(tasks)})"
        known = set(self.box.store.names)
        ids: set[str] = set()
        for task in tasks:
            task_id = str(task.get("id") or "")
            if not task_id or task_id in ids:
                return f"task id {task_id!r} is missing or used twice"
            ids.add(task_id)
            if not task.get("sub_question"):
                return f"task {task_id} has no sub_question"
            unknown = [name for name in (task.get("datasets") or []) if name not in known]
            if unknown:
                return f"task {task_id} names unknown dataset(s): {', '.join(unknown)} (known: {', '.join(sorted(known))})"
            if not task.get("datasets"):
                return f"task {task_id} names no dataset"
        for task in tasks:
            for parent in task.get("depends_on", []) or []:
                if parent not in ids:
                    return f"task {task['id']} waits for unknown task {parent!r}"
        if _waves(tasks) is None:
            return "the tasks depend on each other in a circle"
        return None

    async def _run_task(self, state: _RunState, task: Mapping[str, Any], findings: Mapping[str, dict]) -> JsonAgentResult:
        """Run one sub-agent over the datasets of its task.

        Each sub-agent builds its own toolbox and its own context, and only
        its findings travel back; the consolidator never sees raw data.
        """
        upstream = "\n".join(
            f"[{parent}] {findings.get(parent, {}).get('answer', '')} "
            f"key values: {compact_json(findings.get(parent, {}).get('key_values') or [])}"
            for parent in task.get("depends_on", []) or []
        )
        subset = {name: self.box.store.datasets[name].data for name in task["datasets"]}
        sub_agent = JsonAgent(
            self.adapter,
            datasets=subset,
            verbose=self._verbose_level,
            config=self.config,
            limiter=self.limiter,
            name=f"task-{task['id']}",
            sub_question=str(task["sub_question"]),
            upstream_findings=upstream or None,
        )
        result = await sub_agent.arun(str(task["sub_question"]))
        self._merge_usage(state, result.usage)
        return result

    def _merge_usage(self, state: _RunState, other: Usage) -> None:
        """Add a sub-agent's numbers to this run's totals."""
        usage = state.usage
        usage.llm_calls.sub_agents += other.llm_calls.total
        usage.llm_calls.total += other.llm_calls.total
        usage.tokens.prompt += other.tokens.prompt
        usage.tokens.completion += other.tokens.completion
        usage.tokens.total += other.tokens.total
        usage.tokens.reasoning += other.tokens.reasoning
        usage.tokens.cached_prompt += other.tokens.cached_prompt
        usage.tool_calls.total += other.tool_calls.total
        usage.tool_calls.succeeded += other.tool_calls.succeeded
        usage.tool_calls.failed += other.tool_calls.failed
        for name, entry in other.tool_calls.by_tool.items():
            mine = usage.tool_calls.by_tool.setdefault(name, ToolUsage())
            mine.calls += entry.calls
            mine.errors += entry.errors
            mine.ms += entry.ms
        usage.timing_ms["llm"] = usage.timing_ms.get("llm", 0.0) + other.timing_ms.get("llm", 0.0)
        usage.timing_ms["tools"] = usage.timing_ms.get("tools", 0.0) + other.timing_ms.get("tools", 0.0)

    # -- the result ---------------------------------------------------------

    def _all_citations(self, state: _RunState, answer: Mapping[str, Any]) -> list[Citation]:
        """This agent's citations, plus the ones its sub-agents reported.

        A delegating run works most of its numbers out in the sub-agents, whose
        tool calls live in a toolbox of their own, so their citations have to
        be carried up the same way their usage is.
        """
        sourced: set[float] = set()
        for task in state.sub_results:
            sourced |= _numbers_in(str(task.response or ""))
            for label, written in self._stated_numbers(task.answer or {}):
                converted = to_number(written)
                if converted.status == "ok":
                    sourced.add(float(converted.value))
            for item in task.citations:
                for written in item.values:
                    converted = to_number(written)
                    if converted.status == "ok":
                        sourced.add(float(converted.value))

        citations = self._citations(answer, state.question, sourced) if answer else []
        seen = {(item.label, item.note, tuple(item.values)) for item in citations}
        for task in state.sub_results:
            for item in task.citations:
                key = (item.label, item.note, tuple(item.values))
                if key not in seen:
                    seen.add(key)
                    citations.append(item)
        return citations

    def _build_result(self, state: _RunState) -> JsonAgentResult:
        """Turn the run state into the object the caller gets."""
        answer = state.final_answer or {}
        response = state.response_override or str(answer.get("answer") or "").strip()
        if not response:
            response = "The run ended without an answer."
            state.status = "partial" if state.status == "success" else state.status

        usage = state.usage
        usage.timing_ms["total"] = state.elapsed() * 1000
        usage.rate_limit_waits = self.limiter.waits
        usage.rate_limit_wait_seconds = round(self.limiter.wait_seconds, 2)
        if self.config.price_per_1k_prompt_tokens is not None:
            usage.cost = round(
                usage.tokens.prompt / 1000 * self.config.price_per_1k_prompt_tokens
                + usage.tokens.completion / 1000 * (self.config.price_per_1k_completion_tokens or 0),
                6,
            )
        self.verbose.usage(usage)

        return JsonAgentResult(
            response=response,
            status=state.status,
            stopped_reason=state.stopped_reason,
            answer=answer or None,
            verified=state.verified,
            citations=self._all_citations(state, answer),
            usage=usage,
            debug=state.debug,
            messages=state.messages if self.config.return_messages else None,
            tasks=state.sub_results or None,
        )


# ---------------------------------------------------------------------------
# 4. Helpers for compaction
# ---------------------------------------------------------------------------


def _split_blocks(messages: list[dict]) -> list[dict]:
    """Group the history into blocks that must stay together.

    One assistant message and its tool results are one block, because the API
    refuses a tool call without its result.
    """
    blocks: list[dict] = []
    index = 2  # the system prompt and the question are never part of a block
    while index < len(messages):
        message = messages[index]
        if message.get("role") == "assistant":
            block = {"messages": [message], "ids": [], "calls": [], "ok": False}
            index += 1
            while index < len(messages) and messages[index].get("role") == "tool":
                block["messages"].append(messages[index])
                index += 1
            for call in message.get("tool_calls") or []:
                block["calls"].append((call["function"]["name"], call["function"]["arguments"]))
            for tool_message in block["messages"][1:]:
                try:
                    payload = json.loads(tool_message.get("content") or "{}")
                except Exception:
                    continue
                if payload.get("result_id"):
                    block["ids"].append(str(payload["result_id"]))
                if payload.get("ok"):
                    block["ok"] = True
            blocks.append(block)
        else:
            blocks.append({"messages": [message], "ids": [], "calls": [], "ok": True})
            index += 1
    return blocks


def _join_blocks(messages: list[dict], blocks: list[dict]) -> list[dict]:
    """Rebuild the message list from the blocks that are left."""
    return messages[:2] + [message for block in blocks for message in block["messages"]]


def _free_cleanup(blocks: list[dict]) -> int:
    """Remove exact repeats and errors that were fixed later, with no LLM.

    Tried before map-reduce, because it is free and often enough.
    """
    seen_calls: dict[tuple, int] = {}
    successful: set[tuple] = set()
    for block in blocks:
        if block["ok"]:
            for call in block["calls"]:
                successful.add(call)

    removed = 0
    keep: list[dict] = []
    for block in blocks:
        signature = tuple(block["calls"])
        if signature and signature in seen_calls:
            removed += 1
            continue
        if signature and not block["ok"] and all(call in successful for call in block["calls"]):
            removed += 1
            continue
        if signature:
            seen_calls[signature] = 1
        keep.append(block)
    blocks[:] = keep
    return removed


def _choose_blocks(blocks: list[dict], keep_ids: set[str], keep_last: int) -> tuple[list[dict], list[dict]]:
    """Split the blocks into the ones to keep as they are and the ones to shrink."""
    protected: list[dict] = []
    shrinkable: list[dict] = []
    tail_start = max(0, len(blocks) - keep_last)
    for index, block in enumerate(blocks):
        if index >= tail_start or any(result_id.upper() in keep_ids for result_id in block["ids"]):
            protected.append(block)
        else:
            shrinkable.append(block)
    return protected, shrinkable


def _chunk_blocks(blocks: list[dict], chunk_tokens: int) -> list[tuple[list[dict], str]]:
    """Cut the old blocks into chunks of about ``chunk_tokens`` for the map step."""
    chunks: list[tuple[list[dict], str]] = []
    current: list[dict] = []
    text_parts: list[str] = []
    size = 0
    for block in blocks:
        rendered = "\n".join(
            f"{message.get('role')}: {message.get('content') or compact_json(message.get('tool_calls') or [])}"
            for message in block["messages"]
        )
        block_size = estimate_tokens(rendered)
        if current and size + block_size > chunk_tokens:
            chunks.append((current, "\n".join(text_parts)))
            current, text_parts, size = [], [], 0
        current.append(block)
        text_parts.append(rendered)
        size += block_size
    if current:
        chunks.append((current, "\n".join(text_parts)))
    return chunks


def _dedupe_facts(facts: list[dict]) -> list[dict]:
    """Remove facts that say exactly the same thing."""
    seen: set[tuple] = set()
    out: list[dict] = []
    for fact in facts:
        marker = (str(fact.get("fact", "")).strip().lower(), str(fact.get("value", "")), str(fact.get("source", "")))
        if marker in seen:
            continue
        seen.add(marker)
        out.append(fact)
    return out


def _waves(tasks: list[dict]) -> list[list[dict]] | None:
    """Group the tasks into waves that can run at the same time.

    Returns ``None`` when the tasks wait for each other in a circle.
    """
    remaining = {str(task["id"]): task for task in tasks}
    done: set[str] = set()
    waves: list[list[dict]] = []
    while remaining:
        ready = [
            task for task_id, task in remaining.items()
            if all(str(parent) in done for parent in (task.get("depends_on") or []))
        ]
        if not ready:
            return None
        waves.append(ready)
        for task in ready:
            done.add(str(task["id"]))
            remaining.pop(str(task["id"]))
    return waves


# ---------------------------------------------------------------------------
# 5. The two functions most callers use
# ---------------------------------------------------------------------------


def create_json_agent(
    llm: Any,
    data: Any = None,
    *,
    datasets: Mapping[str, Any] | None = None,
    verbose: bool | int = False,
    model: str | None = None,
    config: JsonAgentConfig | None = None,
    **options: Any,
) -> JsonAgent:
    """Build an agent over ``data``.

    Args:
        llm: the model object: a LangChain chat model, an OpenAI-style client,
            or anything callable with text.
        data: one dataset (dict or list).
        datasets: several datasets as ``{"name": data}``.
        verbose: ``False``, ``True`` or ``2``.
        model: deployment / model name, needed only for a raw OpenAI client.
        config: limits; see :class:`JsonAgentConfig`.
        **options: anything else :class:`JsonAgent` accepts, for example
            ``limiter`` or ``dataset_name``.

    Example:
        >>> agent = create_json_agent(llm=llm, data=clients, verbose=True)   # doctest: +SKIP
        >>> agent.run("Which client has the highest equity value?")          # doctest: +SKIP
    """
    return JsonAgent(llm, data, datasets=datasets, verbose=verbose, model=model, config=config, **options)


def run_json_agent(llm: Any, data: Any, question: str, verbose: bool | int = False, **options: Any) -> JsonAgentResult:
    """Ask one question in one line.

    Example:
        >>> run_json_agent(llm, clients, "How many clients are there?")      # doctest: +SKIP
    """
    return create_json_agent(llm, data, verbose=verbose, **options).run(question)
