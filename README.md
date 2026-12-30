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
    instructions=None,     # your own instructions for this question
)
```

`mode` controls how many agents work on the question:

- **`auto`** — the LLM decides whether to split the work.
- **`single`** — always one agent.
- **`multi`** — always split across sub-agents.

There is an `await service.aask(...)` with the same arguments, for FastAPI.

### Your own instructions

Business definitions, house conventions, tone: pass them as plain text. Set
them once on the service and add more per question. Both go into the system
prompt, and to any sub-agents:

```python
service = JsonAgentService(
    llm=claude_client, model="claude-sonnet-4-6",
    instructions=(
        "The reader is a relationship manager. Write INR amounts in lakhs and crores.\n"
        "'Profit' means total_pnl_including_income unless the question says otherwise."
    ),
)
result = service.ask(question, sources={"client": client_json},
                     instructions="Answer for client CL-002 only.")
```

They cannot relax the rules on numbers: every figure still has to come from a
tool, and `verified` still checks it. `JsonAgent` and `create_json_agent` take
the same `instructions=`.

Use them for what the data does not say: which fields make up a total, what a
business word means for your book. In testing on client portfolios, a P&L
breakdown the model kept getting wrong added up exactly once the formula was
given here (`"total_pnl = realized_pnl + unrealized_pnl + dividend_income +
cash_interest_income - management_fees_paid; transaction fees are inside cost
basis"`).

---

## Bringing your own LLM

No LLM library is bundled. These are recognised automatically:

| What you pass | Recognised by |
|---|---|
| A LangChain chat model | `bind_tools` + `invoke` |
| An OpenAI-compatible client | `chat.completions.create` — also vLLM, Ollama, LM Studio, TGI, Azure and most gateways, via `base_url` |
| An Anthropic client | `messages.create` — `Anthropic` or `AsyncAnthropic`, direct or through a gateway; pass `model=` |
| A text-only model | callable with one string, or an `invoke` / `predict` / `complete` / `generate` method |
| Your own function | the signature below |

Anything else **raises at construction** — of the agent and of `JsonAgentService`
— with a message listing these options, rather than being driven as a text
model and failing later.

An Anthropic client is sent `max_tokens=8192`. To change it, pass the adapter
instead of the client:

```python
from json_agent_module import AnthropicClientAdapter

llm = AnthropicClientAdapter(claude_client, "claude-sonnet-4-6", max_tokens=16000)
service = JsonAgentService(llm=llm)
```

**Give the client its own timeout, below `timeout_seconds`.** A synchronous
client's call runs in a worker thread that the agent's time limit cannot stop.
`run()` / `ask()` no longer wait for such a call - the answer comes back on
time and the call ends in the background - but until it does it holds a
worker thread, and a script waits for it before it exits. With a short timeout
the SDK retries the call instead:

```python
claude_client = Anthropic(api_key=key, base_url=gateway_url, timeout=120, max_retries=1)
```

### Which way in

| Your situation | What to pass |
|---|---|
| A plain OpenAI-compatible, Anthropic or LangChain client | the client itself — nothing to write |
| A provider we do not recognise: Bedrock, Gemini, an on-prem model | your own function |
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

The way to use a provider we do not recognise — Bedrock, Gemini, a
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
call — for example, when your Anthropic calls go through code of your own:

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
| `aggregate` | count / sum / avg / min / max / median / distinct, with group-by; shares (%) and ratios per group. |
| `join_records` | Combine records of two datasets or sections by a key. |
| `calculate` | Exact arithmetic on numbers the model already has. |

Two are control tools, used to steer the loop rather than touch data:

| Tool | What it does |
|---|---|
| `final_answer` | Give the answer, with its key values and evidence. |
| `next_step` | Say which phase to move to next. |

`join_records` is how a question spanning two files gets answered without
loading either of them into the prompt.

Some behaviours worth knowing:

- `query_records` / `join_records` take `depth` (default 1) for how far nested
  values in each row are expanded; `get_values` takes `max_chars` to read a long
  text whole.
- `save_as` keeps **only the rows you asked for** when `limit` or `offset` is
  set — a saved top 5 holds 5 rows — and every matching row otherwise. Rows are
  saved whole (no stubs, no shortened text), and a dataset you passed in can
  never be replaced by one.
- `aggregate` groups page with `offset`; `value_counts` ends with a
  `"... +N more values"` entry whose count makes the counts add up.
- `group_by`, `distinct` and `value_counts` treat `"Equity"`, `"equity"` and
  `"Equity "` as one value — the same rule filters and joins use — and say so.
- Percentages come out of `aggregate` in the same call, with no separate tool:
  `percent_of_total` on a `count` / `sum` metric adds `<alias>_pct` (each group's
  share of the total over **all** groups, so a top-N still shows shares of the
  real whole) and `totals`; on `value_counts` it adds `pct` to each value. A
  metric's own `where` counts only the records that meet a condition, and
  `compute` does arithmetic over the metric aliases per group — a return on
  cost (`pnl / cost * 100`), or the share of records in loss.
- "The last N days" is worked out by Python: a filter
  `{"field": "date", "op": "last_days", "value": 30}` takes the 30 days ending
  today, or ending on the field's latest date when the data stops earlier (both
  ends included), and the result's notes say which dates were used.
- A long list in an answer is written by Python, not by the model: for more
  than 20 records the model passes `final_answer.listing` (the `query_records`
  results that hold the rows, and the fields to show) and puts `{{listing}}`
  where the table goes. The rows come from the data as fetched - exact, at
  once, up to `max_listing_rows`, with the total when there are more.
- A field name sent right after a list — `["dto", "portfolioIds"]` when `dto`
  is a list — is read as `["dto", "*", "portfolioIds"]`, and the schema's
  `[*]` written into a path as `"*"`, with a note saying so. This is tried only
  when the path would otherwise fail, so a path that works reads as before.
- Amounts are read the way finance data writes them: `"12,34,567"` (Indian
  grouping), `"INR 1,00,000"`, `"Rs. 5,000/-"`, `"(500)"`. A total over values
  naming different currencies comes with a warning. `round()` rounds half up,
  as Excel does.

---

## Nested data and depth

The agent is built for data you would never paste into a prompt — nested API
responses included. The model never receives a dataset whole: it reads the
schema, then fetches only the parts the question needs, at the depth it needs.
**Depth is a view, never a limit on the data**: a value five levels down is one
`get_values` call on its path away, and every calculation runs over all of the
data, not over what one result showed.

What can hold something back, and what to do about it:

| What | Default | What happens | Where to change it |
|---|---|---|---|
| nested parts in one tool result | per call | shown as a stub `{"_type": "object", "_keys": 7}` | the model asks again with a deeper `depth` or path |
| long text in a tool result | `max_text_chars=400` | cut with a visible `... (+N chars)` | config, or `get_values` `max_chars` per call |
| one tool result | `max_tool_result_tokens=6000` | rows past the budget are left out, with a note naming what to ask for next | config |
| keys of one object in the system prompt | `schema_max_keys=50` | the rest are counted; `get_schema` lists them | config |
| list items the schema describes in detail | `schema_sample_size=500` | later items' fields are still listed, flagged as rare | config |
| levels in the system-prompt schema | `schema_max_depth=6` | deeper levels via `get_schema` | config |

API responses also carry what no question needs: fields that are always null,
links, audit trails, paging metadata. Two settings remove them **once, before
the run**, so they cost nothing in the schema or in any result; your own
objects are not changed:

```python
config = JsonAgentConfig(
    drop_null_fields=True,                          # keys whose value is null (or NaN)
    exclude_fields=["_links", "meta", "data.*.audit"],  # a name anywhere, or a dotted path
)
service = JsonAgentService(llm=claude_client, model="claude-sonnet-4-6", config=config)

result = service.ask(
    "Which of this client's holdings lost the most since purchase?",
    sources={"client": client_json, "portfolio": portfolio_json},   # name each response
)
```

Only object keys are removed, never list items, so positions keep their
meaning. A null that carries meaning (say `closing_date: null` for an open
account) is better left in: keep `drop_null_fields` off and let the model see it.

**Rows keep their parents' ids.** A record reached through nested lists - a
holding under `clients[*].portfolios[*]` - carries the id fields of the records
above it (`client_id`, `portfolio_id`; any field named `*_id` or `*Id`). They can
be used in `where` and `group_by`, and they are in every row a query returns and
in every `search` match, so a client-wise breakup is one `aggregate` call and a
figure is never matched to its client by position.

Pass in-memory JSON as `{name: data}`. A bare list of dicts is read as **one**
dataset (a list of records), which is right for records and wrong for several
separate responses.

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
| `status` | `success`, `partial`, `llm_error`, `invalid_input` or `timeout`. A run cut short (`partial`, `llm_error`) still has an answer in `response`: the model's own when one more call was possible, otherwise the results the tools returned. |
| `stopped_reason` | Why the loop ended: `final_answer`, `timeout`, `max_iterations`, `llm_error`, `error_limit`, `no_progress`. |
| `answer` | The structured `final_answer`: key values, evidence, and anything unavailable. |
| `verified` | Python checked every evidence path exists, and that every figure the answer states — in `key_values` **and in the text** — came from a tool result. |
| `citations` | The figures a tool worked out, and the ones no tool returned. |
| `usage` | Calls, tokens, timings, cost. |
| `debug` | Errors, steps, phases, overrides. |
| `messages` | Full chat history — only when `return_messages` is on. |
| `tasks` | Sub-agent results, when the question was split. |
| `load_report` | What happened to each source: format, records, columns, warnings. |

A note on the two that are easy to misread:

- **`verified=False`** does not mean the answer is wrong. It means at least one
  figure could not be backed up against the data; `citations` names it. A figure
  may be rounded to the decimals it is written with (`19.1%` for 19.1234), and
  formatted values (`"INR 10,36,920"`) are read; in the text, a size may stand
  for a negative result ("fell by 5.2%"). Row numbers, years, the days of
  written-out dates and the numbers in the question are not checked. In a run
  that delegated, what the sub-agents' tools returned counts as returned. The
  counts a tool reports beside its data (rows matched, values used) count as
  returned; a number seen only in the schema summary does not — ranges there
  describe a field, and on big lists come from a sample.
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
| `max_tool_result_tokens` | `6000` | A bigger result is cut to fit, with a note naming what was left out and how to get it (`offset` for the next page, or the paths to ask for again). |
| `timeout_seconds` | `300.0` | Wall clock for the whole run. Raise for big workbooks or multi-file work. |
| `finish_reserve_seconds` | `None` | Seconds at the end of the run that only the final answer may use (default 20% of `timeout_seconds`, at least 20 and at most 60, never over half). Work stops before it, so a run cut short by time, the step limit or a failing LLM still ends with an answer the model wrote from what it found. |
| `answer_style` | `"detailed"` | `"brief"` for a short summary, `"detailed"` for a fuller explanation. |
| `max_listing_rows` | `100` | Most rows of a list Python writes into an answer (see below); with more, the answer says how many there are and how to narrow the request. |
| `max_output_tokens` | `30000` | Longest reply the model may write, sent to clients whose API needs a limit (Anthropic). A detailed answer that lists many records needs the room; the model stops when it is done, so a high limit costs nothing. OpenAI-compatible clients get no limit (the model's own applies). An `AnthropicClientAdapter` you build yourself keeps its own `max_tokens`. Long answers take time to write - give the client a timeout of a few minutes (`Anthropic(..., timeout=300)`). |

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
across sub-agents does not multiply your request rate. It is safe across
threads and event loops, and a call cut off by the time limit always gives
its slot back.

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

### What the agent sees of nested data

| Setting | Default | Purpose |
|---|---|---|
| `schema_max_depth` | `6` | Levels of nesting in the schema summary of the system prompt. |
| `max_text_chars` | `400` | Longest text shown whole in a tool result; longer text ends in `... (+N chars)`. |
| `drop_null_fields` | `False` | Remove keys whose value is null (or NaN) before the run. |
| `exclude_fields` | `[]` | Keys removed before the run: `"meta"` anywhere, or `"data.*.audit"` only there. |

See [Nested data and depth](#nested-data-and-depth) for how these fit together.

### Loading files

| Setting | Default | Purpose |
|---|---|---|
| `max_file_mb` | `200.0` | A bigger file is refused *before* it is read. |

`JsonAgentService(..., cache_size=16)` keeps that many loaded files in memory,
least recently used out first; `0` turns the cache off.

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
— plus DataFrames, uploads (anything with `read()`, such as FastAPI's
`upload.file`), and plain dicts and lists. A DataFrame or an upload can be
passed on its own, in a list, or as `{name: source}`.

Anything else gets a clear "unsupported format" error listing what *is*
supported, rather than a parser traceback.

While loading, the service:

- cleans table-like data — headers, empty rows, leading zeros, dates, merged
  cells — and says what it changed: rows with more cells than the header (often
  an amount like `1,200` written without quotes in a CSV), the names of empty
  columns it dropped, and formula cells saved without a value (a workbook
  written by a program and never recalculated in Excel), which read as empty;
- passes those notes to the model as well, so an answer can mention them;
- survives bad files. A wrong extension, a corrupt file or an empty one never
  stops the others; that source just gets an `error` in its report;
- caches each file (by path, size and modification time; bytes by their hash),
  so a second question about the same files re-reads nothing and rebuilds no
  schema or search index.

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


@app.post("/ask-file")
async def ask_file(question: str, upload: UploadFile):
    # The name carries the file type; upload.file is read in a worker thread.
    result = await service.aask(question, sources={upload.filename: upload.file})
    return {"answer": result.response, "verified": result.verified}
```

`aask` reads and prepares the files in a worker thread, so the event loop keeps
serving other requests while a big workbook loads.

### Checking what a run cost

```python
result = service.ask("Give me an overview.", sources=["sales.xlsx"])

print(result.status)                      # success / partial / timeout / ...
print(result.usage.iterations)            # steps: loop turns of the main agent
print(result.usage.llm_calls.total)       # real calls to the model, sub-agents included
print(result.usage.tool_calls.total)      # tools run in Python (no LLM, no tokens)
print(result.usage.tool_calls.control)    # next_step / final_answer: the model's decisions
print(result.usage.tokens.total)          # tokens in + out, as the provider reported them
print(result.usage.cost)                  # only if prices are configured
print(result.debug.now_utc)               # the time every LLM call was told
```

`usage.per_call` lists every LLM call, a sub-agent's as `task-<id>: <purpose>`,
so it has exactly `llm_calls.total` entries. Its `tool_calls` is how many tools
the model *asked for* in that reply; they then run in Python and are not LLM
calls.

Every LLM call of a question - sub-agents and compaction included - is told the
same UTC date and time: the moment `ask()` / `aask()` received the question,
taken before any file is loaded. `run()` / `arun()` take it on arrival too, or
accept it as `now=`. It is added at the end of the system prompt, so questions
like "this month" or "the last 30 days" are read against today.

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

`tests/test_json_agent_fixes.py` holds regression tests for the fixes described
in NOTES.md section 13; run it with `python tests/test_json_agent_fixes.py` (no
network, no LLM).

`json_agent_llm.py` imports no LLM library at all — the caller's client is the
only one involved, so nothing here can conflict with the version you have
installed.
