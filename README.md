# JSON Agent

Ask questions in plain English about JSON, Excel and CSV data.

An LLM plans the work and decides which tools to call; **Python does every
calculation**. The model never does arithmetic itself, so the figures in an
answer come from real operations on your data, not from the model's head.

No LLM library is bundled. You pass in your own client — LangChain, an
OpenAI-compatible client, or any callable that takes text — and the agent calls
it through the methods that object already has.

---

## Install

Two tiers. The agent core needs only `pydantic`:

```
pydantic>=2.13
tiktoken>=0.14      # optional, falls back to an estimate
rapidfuzz>=3.14     # optional, falls back to plain matching
rich>=13            # optional, for verbose output
```

The service layer (loading files) adds:

```
pandas>=2.2
openpyxl>=3.1       # .xlsx / .xlsm
xlrd>=2.0           # .xls
charset-normalizer>=3.0
orjson>=3.9
```

```bash
pip install -r research/json_agent_module/requirements.txt
```

---

## Quick start

### Files in, answer out

```python
from research.json_agent_module import JsonAgentService

service = JsonAgentService(llm=my_llm, model="gpt-5.4-mini", verbose=True)

result = service.ask(
    "Which client has the highest equity value at today's prices?",
    sources=["clients.json", "market.xlsx"],
)

print(result.response)
```

### Data you already have in memory

```python
from research.json_agent_module import create_json_agent

agent = create_json_agent(llm=my_llm, data=clients)
result = agent.run("What is the total equity value of C1001?")

print(result.response)
```

---

## The two entry points

| | `JsonAgentService` | `create_json_agent` |
|---|---|---|
| Takes | file paths, bytes, uploads, dicts, lists | data already in memory |
| Needs pandas | yes | no |
| Handles | reading files, cleaning tables, caching | nothing — you load the data |
| Use when | you have files | you have objects |

`JsonAgentService.ask()`:

```python
service.ask(
    question,              # what to answer
    sources=None,          # files, bytes, uploads, dicts or lists
    mode="auto",           # "auto" | "single" | "multi"
    datasets=None,         # already-loaded datasets to add
)
```

`mode` controls how many agents work on the question:

- **`auto`** — the LLM decides whether to split the work.
- **`single`** — always one agent.
- **`multi`** — always split across sub-agents.

There is an `await service.aask(...)` with the same arguments, for FastAPI.

---

## Bringing your own LLM

No LLM library is bundled. These are recognised automatically:

| What you pass | Recognised by |
|---|---|
| A LangChain chat model | `bind_tools` + `invoke` |
| An OpenAI-compatible client | `chat.completions.create` — also vLLM, Ollama, LM Studio, TGI, Azure and most gateways, via `base_url` |
| A text-only model | callable with one string, or an `invoke` / `predict` / `complete` / `generate` method |
| Your own function | the signature below |

Anything else **raises at construction** with a message listing these options,
rather than being driven as a text model and failing later.

### Which way in

| Your situation | What to pass |
|---|---|
| A plain OpenAI-compatible or LangChain client | the client itself — nothing to write |
| A provider we do not recognise: Anthropic, Bedrock, Gemini, an on-prem model | your own function |
| **You already have LLM code** — a service or router that picks the model, falls back, retries, carries per-tenant identity or tracing | your own function, calling that service |

The last row is the common one inside a company codebase, and the reason this
exists. That logic is yours and already proven; rebuilding it here would mean
a new adapter per provider and a second place for it to go wrong. Wrap it in a
few lines instead and the agent uses it exactly as it is.

> Pass the **function**, not the service object. A wrapper with `bind_tools` +
> `invoke` is taken for a LangChain model and handed plain dicts — and if it
> reads `.type` / `.content` off each message, every message arrives empty.
> No exception; just a model answering as though the prompt were blank.

### Your own function

The way to use a provider we do not recognise — Anthropic, Bedrock, Gemini, a
company gateway, or an in-house router with its own fallback logic:

```python
def my_llm(messages, tools, tool_choice=None, response_format=None) -> dict:
    ...                                  # your client, your auth, your retries
    return {
        "text": "...",
        "tool_calls": [{"id": "...", "name": "...", "arguments": {...}}],
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }

service = JsonAgentService(llm=my_llm, model="my-model")
```

`messages` and `tools` arrive in the OpenAI chat format. Return a plain dict —
nothing from this package needs importing, so your code never depends on a
version of ours. An `async def` works too and is awaited directly.

The message conversions ship with the agent, so the only part you write is the
call:

```python
from json_agent_module import to_anthropic, from_anthropic

def claude_llm(messages, tools, tool_choice=None, response_format=None):
    payload = to_anthropic(messages, tools, tool_choice)
    return from_anthropic(client.messages.create(model=MODEL, max_tokens=8000, **payload))
```

`to_langchain` / `from_langchain` do the same for anything built on LangChain.

### Example: an LLM service you already have

Your project calls models through one function — say `get_llm()`, returning
something that routes between models and providers, retries, and falls back.
Keep all of it; write the four lines that hand our messages over:

```python
from json_agent_module import JsonAgentConfig, to_langchain, from_langchain

router = get_llm()                       # your stack, untouched

async def my_llm(messages, tools, tool_choice=None, response_format=None):
    kwargs = {}
    if tools:
        kwargs["tools"] = tools
    if tool_choice:
        kwargs["tool_choice"] = tool_choice
    return from_langchain(await router.ainvoke(to_langchain(messages), **kwargs))

service = JsonAgentService(
    llm=my_llm,
    model="my-router",                   # a label for the usage report
    config=JsonAgentConfig(llm_retries=0),
)
```

Four things worth getting right:

| | Why |
|---|---|
| `async def` if your service is async | It is awaited directly, so whatever your stack keeps in context variables — the turn's identity, the chosen model, the call name — is still set. A sync wrapper runs in a thread and loses them. |
| `tools` / `tool_choice` as **call arguments**, not `bind_tools()` | Many wrappers keep only the tool list and drop `tool_choice`, which breaks the forced `final_answer` and makes every run hit `max_iterations`. |
| Convert the messages | Use `to_langchain` for anything that reads `.type` / `.content`; most gateways speak the OpenAI format already and need nothing. |
| `llm_retries=0` | Your service retries already; leave ours on and the two loops multiply. |

Then run `verify_llm(my_llm)` once, below, before spending a real run on it.

### The contract

Four rules. Break one and the failure is quiet, so they are worth reading.

| Rule | If you break it |
|---|---|
| **Honour `tool_choice`** | The agent forces `final_answer` to end a run. Ignore it and every run burns `max_iterations`. |
| **Return `{id, name, arguments}` per call** | `id` must be the one you send back as `tool_call_id`, or the loop cannot pair results with calls. |
| **Report usage** | Omit it and every token and cost figure in the result reads zero, with no error. |
| **Raise on failure** | Raise anything and we classify it, or raise `LlmError(temporary=True/False)` yourself. Never return an error message as the answer. |

### Check it before you run

```python
from json_agent_module import verify_llm

for problem in verify_llm(my_llm):
    print(problem)
```

One call that makes the model call a tool with a word planted in the system
prompt. It catches the silent failures: the prompt not arriving, tools or
`tool_choice` not arriving, tool calls not being read back, usage missing.
Empty output means the integration is sound.

It awaits an `async def` for you, but is itself synchronous — run it from a
script, not from inside a running event loop.

### What stays yours

Auth, `base_url`, proxy, TLS, region and per-tenant identity; which model and
its `max_tokens`; retry and fallback; prompt caching (the system prompt and
tool list are byte-stable by design, so they cache well — only you know your
provider's syntax for it); and tracing, since your function is the hook.

---

## The nine tools

Seven do work on the data:

| Tool | What it does |
|---|---|
| `get_schema` | Show the structure of a dataset, or of one part of it. |
| `search` | Find where something is and return its record in the same call. |
| `get_values` | Fetch the values at one or many paths. |
| `query_records` | Filter, calculate, sort and pick fields over records. |
| `aggregate` | count / sum / avg / min / max / median / distinct, with group-by. |
| `join_records` | Combine records of two datasets or sections by a key. |
| `calculate` | Exact arithmetic on numbers the model already has. |

Two are control tools, used to steer the loop rather than touch data:

| Tool | What it does |
|---|---|
| `final_answer` | Give the answer, with its key values and evidence. |
| `next_step` | Say which phase to move to next. |

`join_records` is how a question spanning two files gets answered without
loading either of them into the prompt.

---

## How one run works

Each turn, the LLM replies with a one-line thought, some tool calls (or the
final answer), and — through `next_step` — the phase it wants next. Python runs
the tools, checks the phase move is allowed, and appends the results.

The phases:

```
analyse      ->  decide how to work
work         ->  fetch and calculate
compact      ->  shrink the history without losing numbers
delegate     ->  split the question across sub-agents
consolidate  ->  combine their findings
finish       ->  write the answer
```

**Python never suggests a phase.** It only steps in at a hard limit — context
full, steps or time exhausted, error budget spent — and every such override is
recorded in `result.debug.overrides`.

---

## Reading the result

`run()` and `ask()` both return a `JsonAgentResult`:

| Field | What it holds |
|---|---|
| `response` | The answer in words, ready to show a user. |
| `status` | `success`, `partial`, `llm_error`, `invalid_input` or `timeout`. |
| `stopped_reason` | Why the loop ended. |
| `answer` | The structured `final_answer`: key values, evidence, and anything unavailable. |
| `verified` | Python checked every evidence path exists and every number came from a tool result. |
| `citations` | The figures a tool worked out, and the ones no tool returned. |
| `usage` | Calls, tokens, timings, cost. |
| `debug` | Errors, steps, phases, overrides. |
| `messages` | Full chat history — only when `return_messages` is on. |
| `tasks` | Sub-agent results, when the question was split. |
| `load_report` | What happened to each source: format, records, columns, warnings. |

A note on the two that are easy to misread:

- **`verified=False`** does not mean the answer is wrong. It means the answer
  is still shown but could not be backed up against the data.
- **`citations`** lists only figures that were *calculated*. Values read
  straight from the data are deliberately absent — that absence is the signal
  they come from the data as it stands.

---

## Configuration

Every limit lives on one object. Pass your own when the model or deployment
differs from the defaults:

```python
from research.json_agent_module import JsonAgentConfig, JsonAgentService

config = JsonAgentConfig(max_iterations=25, timeout_seconds=900)
service = JsonAgentService(llm=my_llm, model="gpt-5.4-mini", config=config)
```

Unknown field names are **rejected, not ignored** — a typo raises an error
rather than silently doing nothing. Most fields also carry a minimum, so a
nonsense value fails at construction.

### Agent loop

| Setting | Default | Purpose |
|---|---|---|
| `max_iterations` | `15` | Maximum LLM turns in the loop. Raise for hard, multi-file questions; lower to cap spend. |
| `max_parallel_tool_calls` | `8` | Tool calls run at the same time from one reply. |
| `max_tool_result_tokens` | `6000` | Results bigger than this are **paged, never silently cut**. Raise if the agent keeps paging through large results. |
| `timeout_seconds` | `300.0` | Wall clock for the whole run. Raise for big workbooks or multi-file work. |
| `answer_style` | `"detailed"` | `"brief"` for a short summary, `"detailed"` for a fuller explanation. |

### Context and compaction

| Setting | Default | Purpose |
|---|---|---|
| `context_budget_tokens` | `50_000` | The working context ceiling the agent keeps to. |
| `compaction_trigger_tokens` | `40_000` | History above this size starts map-reduce compaction. |
| `compaction_target_tokens` | `20_000` | The size compaction tries to shrink down to. |
| `map_chunk_tokens` | `8_000` | Size of one chunk in the map step. |

Keep the order `target < trigger < budget`, and scale all four together to the
context window you actually have.

### Errors and repeated calls

| Setting | Default | Purpose |
|---|---|---|
| `max_same_error` | `2` | How often the same failing call is allowed before it is blocked. |
| `max_tool_errors_total` | `6` | Total tool errors before the agent is forced to answer with what it has. |
| `max_duplicate_calls` | `3` | Identical successful calls served from cache before the answer is forced. |
| `llm_retries` | `2` | Retries for **temporary** LLM errors only — not for bad input. |

These are what stop a confused model looping on the same broken call until the
timeout runs out.

### Several agents on one question

| Setting | Default | Purpose |
|---|---|---|
| `max_delegation_rounds` | `2` | How often `consolidate` may go back and delegate again. |
| `max_datasets` | `50` | Datasets per request, so a huge batch fails clearly rather than slowly. |

### Rate limits

| Setting | Default | Purpose |
|---|---|---|
| `max_concurrent_llm_calls` | `10` | LLM calls in flight at once. |
| `requests_per_minute` | `180` | Request ceiling per minute. |
| `tokens_per_minute` | `180_000` | Token ceiling per minute. |

The defaults are about 90% of one Azure `gpt-5.4-mini` deployment quota
(197 requests and 197,000 tokens per minute). **Set these from your own
deployment's quota** — the token limit is normally the one you hit first. One
rate limiter is shared by every agent in a service, so splitting a question
across sub-agents does not multiply your request rate.

### Schema and search sizes

| Setting | Default | Purpose |
|---|---|---|
| `schema_token_budget` | `3000` | Size of the schema summary placed in the system prompt. |
| `schema_sample_size` | `500` | Items of a big list sampled while building the schema. |
| `schema_max_keys` | `50` | Keys shown for one large object; the rest are counted, not listed. |
| `search_record_tokens` | `600` | Size cap for a single record returned by `search`. |
| `search_index_limit` | `400_000` | Entries kept in one dataset's search index. |

Raise `schema_token_budget` and `schema_max_keys` for wide tables where the
model needs to see more columns up front.

### Loading files

| Setting | Default | Purpose |
|---|---|---|
| `max_file_mb` | `200.0` | A bigger file is refused *before* it is read. |

### Cost

| Setting | Default | Purpose |
|---|---|---|
| `price_per_1k_prompt_tokens` | `None` | Price per 1,000 prompt tokens. |
| `price_per_1k_completion_tokens` | `None` | Price per 1,000 completion tokens. |

Set both to have `result.usage.cost` filled in. Left unset, `cost` stays `None`
— the token counts are still recorded either way.

### Debugging

| Setting | Default | Purpose |
|---|---|---|
| `return_messages` | `False` | Also return the whole message history on the result. |

---

## Supported inputs

`.json`, `.jsonl`, `.ndjson`, `.csv`, `.tsv`, `.txt`, `.xlsx`, `.xlsm`, `.xls`
— plus DataFrames, and plain dicts and lists.

Anything else gets a clear "unsupported format" error listing what *is*
supported, rather than a parser traceback.

While loading, the service:

- cleans table-like data — headers, empty rows, leading zeros, dates, merged
  cells, formulas;
- survives bad files. A wrong extension, a corrupt file or an empty one never
  stops the others; that source just gets an `error` in its report;
- caches by content hash, so a second question about the same files re-reads
  nothing.

Everything stays in memory. Nothing is written to disk or to a database.

---

## Examples

### A spreadsheet

```python
service = JsonAgentService(llm=my_llm, model="gpt-5.4-mini")

result = service.ask(
    "Which category did we spend the most on last quarter?",
    sources=["Finance_Procurement.xlsx"],
)
print(result.response)
```

### Several files at once

```python
result = service.ask(
    "Rank the four business lines by profit.",
    sources=[
        "sales.xlsx",
        "procurement.xlsx",
        "services.xlsx",
        "wholesale.xlsx",
    ],
    mode="multi",          # one sub-agent per file, then consolidate
)
```

### Mixing files with in-memory data

```python
result = service.ask(
    "What is our total exposure in INR?",
    sources=[
        "positions.csv",
        {"fx": {"USDINR": 93.45, "EURINR": 101.20}},
    ],
)
```

### One sheet per dataset

Useful when a workbook has several sheets and you want them kept apart:

```python
service = JsonAgentService(
    llm=my_llm,
    model="gpt-5.4-mini",
    excel_sheets_as_datasets=True,
)
```

### Async, for FastAPI

```python
@app.post("/ask")
async def ask(question: str):
    result = await service.aask(question, sources=["data.xlsx"])
    return {"answer": result.response, "verified": result.verified}
```

### Checking what a run cost

```python
result = service.ask("Give me an overview.", sources=["sales.xlsx"])

print(result.status)                      # success / partial / timeout / ...
print(result.usage.iterations)            # loop turns taken
print(result.usage.llm_calls.total)       # calls to the model
print(result.usage.tool_calls.total)      # tool calls made
print(result.usage.tokens.total)          # tokens in + out
print(result.usage.cost)                  # only if prices are configured
```

### Seeing what went wrong

```python
if result.status != "success":
    print(result.stopped_reason)
    for error in result.debug.errors:
        print(error.iteration, error.tool, error.code, error.message)

for report in result.load_report or []:
    if report.get("error"):
        print("failed to load:", report["dataset_name"], report["error"])
```

### Watching it work

```python
service = JsonAgentService(llm=my_llm, model="gpt-5.4-mini", verbose=True)
```

`verbose=True` prints each step; `verbose=2` adds the tool arguments and
results.

---

## The files

| File | What it is | Needs |
|---|---|---|
| `json_agent_data.py` | Values, paths, schema, datasets — the data layer. Also holds `JsonAgentConfig`. | pydantic |
| `json_agent_tools.py` | The nine tools, and the toolbox that runs them. | pydantic |
| `json_agent_llm.py` | LLM adapters, message shapes, rate limiting, run measurements. | — |
| `json_agent_core.py` | The loop: phases, compaction, delegation, result. | pydantic |
| `json_agent_prompts.py` | Every word that is sent to the model. | — |
| `json_agent_service.py` | Files to datasets, and running several agents. | pandas |

The first five are the agent core and work on data already in memory. The
service is optional and sits on top.

`json_agent_llm.py` imports no LLM library at all — the caller's client is the
only one involved, so nothing here can conflict with the version you have
installed.
