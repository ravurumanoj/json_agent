# Implementation notes: `json_agent_module`

What this module is, how it is put together, which decisions were taken and
why, and how each one was checked.

The module answers questions about JSON data by giving an LLM a set of tools
instead of the data itself. The LLM never sees the whole dataset and never
does arithmetic: it searches, fetches slices, and asks Python to compute. Every
number in an answer is traced back to the tool result that produced it, and an
answer that cannot be traced is reported as unverified rather than shown as
fact.

This file is the companion to the design document, [plan.md](../json_agent/plan.md),
which says what to build. This one records what was actually built, the
decisions the design left open, everything added on top, and where each
requirement lives in the code.

You do not need the design document to read this file. Where a requirement is
named, it is also described. The short ids in the `Ref` columns (`T2`, `L3d`,
`PA5`, …) are pointers into that document for anyone who has it; ignore them
otherwise.

---

## 1. What was built

```
research/json_agent_module/
  json_agent_data.py     1,812 lines  config, errors, numbers, paths, schema,
                                      search index, datasets
  json_agent_tools.py    1,871 lines  rows, tool arguments, the nine tools,
                                      ToolBox
  json_agent_prompts.py    730 lines  every prompt, block, phase and note
  json_agent_llm.py        935 lines  LLM adapters, rate limiter, run
                                      measurements, verbose output
  json_agent_core.py     1,729 lines  the loop: phases, compaction,
                                      delegation, result
  json_agent_service.py    944 lines  files -> datasets, several agents
  __init__.py               53 lines  package exports
  requirements.txt                    the dependency list
  NOTES.md                            this file
  tests/
    test_json_agent.py     924 lines  49 tests, no LLM and no network
    question_set.py        233 lines  10 questions against a real LLM
```

The five core files (everything except `json_agent_service.py`) are the whole
agent and import **only pydantic**. `tiktoken`, `rapidfuzz` and `rich` are used
when installed and have a built-in fallback, so the agent runs without them.

**No LLM library is imported anywhere.** The caller passes in their own model
object and the agent calls it through the methods that object already has, so
the caller's installed version is the only one involved. Verified by
`grep -E "^(import|from) (openai|langchain|anthropic|google)"` over all six
files, which returns nothing.

`json_agent_service.py` is optional and adds pandas, openpyxl, xlrd,
charset-normalizer and orjson. It only does file loading; the agent itself does
not need it.

The files import in one direction only, so there is no cycle:

```
json_agent_data  <-  json_agent_tools  <-  json_agent_core  ->  json_agent_llm  ->  json_agent_data
                                               |
                                               +->  json_agent_prompts
```

Both import styles work, so the five core files can also be copied into another
project on their own:

```python
from research.json_agent_module import create_json_agent      # as a package
from json_agent_core import create_json_agent                 # core files copied anywhere
```

### Use it

```python
from research.json_agent_module import create_json_agent

agent  = create_json_agent(llm=llm, data=clients, verbose=True)            # one dataset
agent  = create_json_agent(llm=llm, datasets={"clients": c, "market": m})  # several
result = agent.run("What is the total equity value of C1001?")             # or: await agent.arun(...)

result.response          # "C1001's equity holdings are worth INR 1,036,920."
result.verified          # True: every evidence path exists and every number came from a tool
result.usage.tokens      # exact totals from the provider
result.debug.steps       # every tool call, its arguments and its result
```

```python
from research.json_agent_module.json_agent_service import JsonAgentService

service = JsonAgentService(llm=client, model="gpt-5.4-mini", verbose=True)
result  = service.ask("Total net sales per country?", sources=["sales.xlsx", "clients.json"])
result.load_report       # what each file turned into, with every warning
```

---

## 2. Decisions the design left open

The design document ended with eight questions it deliberately did not answer.
These are the answers, and the reasoning behind each.

| # | Question | Decision | Why |
|---|---|---|---|
| D1 | Install `tiktoken`, `pandas`, `xlrd`? | **Installed** (tiktoken 0.14.0, pandas 3.1.0, xlrd 2.0.2) | Needed for token estimates and for Excel; all three have a fallback or are service-only |
| D2 | Install `langchain-openai`? | **No** | It would downgrade `openai` 3.14.1 to 2.54.0, and no LLM library is imported here anyway |
| D3 | Folder name | **`research/json_agent_module/`** | Chosen by the project owner |
| D4 | Default limits | **As specified**, all overridable through `JsonAgentConfig` | Two internal floors were lowered (`compaction_target_tokens` and `map_chunk_tokens` may go down to 100) so that compaction can be tested against a small context |
| D5 | When should the work be split across several agents? | **1-4 datasets -> one agent; 5 or more, or schemas that do not fit together -> split** | Written into the analyse-phase prompt as rules. The LLM applies them to sizes Python has already added up, so the decision never depends on the model doing arithmetic |
| D6 | An Excel file with several sheets | **One dataset per file, sheets as keys** by default; `excel_sheets_as_datasets=True` gives one dataset per sheet | Keeping a workbook together is what a question usually needs. The flag covers the opposite case, such as a file of 40 unrelated sheets |
| D7 | What does `"12%"` convert to? | **12**, with a note saying so in the result | Converting it to 0.12 silently changes a number the user can see in their own file |
| D8 | The provider reports "context length exceeded" | **Stop at once**, `status = "llm_error"` | The agent's own 50k budget and its compaction trigger should prevent this long beforehand, so reaching it means something is wrong. An emergency retry would hide the fault instead of surfacing it |

---

## 3. Added on top of the design, and why

Each of these came out of running the agent against a real model. None of them
changes a rule the design sets; several enforce one that was being broken.

| # | Addition | Why it was needed |
|---|---|---|
| 1 | **`final_answer` is allowed in the `analyse` phase** | The phase table listed only the data tools for `analyse`, but another rule says `final_answer` in a reply means the next phase is `finish`, and `finish` *is* reachable from `analyse`. With it blocked, every simple question cost an extra LLM turn and the model's correct answer was refused |
| 2 | **`next_step` is allowed in every phase** | The core prompt block tells the model to call `next_step` in *every* reply. Refusing it in the `finish` phase would contradict the instruction just given |
| 3 | **`get_values` also accepts one request written at the top level** | `{"path": [...]}` instead of `{"requests": [{"path": [...]}]}` was the single most common mistake gpt-5.4-mini made — three times in the first live run. Both mean the same thing, and accepting either saves a turn and a slot in the error budget |
| 4 | **Expressions accept dotted field names** (`quote.price * units`) | Fields inside records are written in dot form everywhere else, but Python's parser reads `a.b` as an attribute access and the evaluator refused it. The live model wrote exactly that |
| 5 | **`aggregate` fails loudly on a `group_by` field no record has** | The model grouped by `_parent` when the real field is `_parent_key`, got one silent group of nulls, and gave up. It now gets a `field_missing` error listing the field names that do exist |
| 6 | **Fuzzy search ignores candidates shorter than 3 characters** | Short search *terms* were already dropped; short *values* are just as noisy. Searching for "city" matched the value `"IT"` at score 90 |
| 7 | **Schema sampling** (`schema_sample_size`, default 500) | The design does not say how to build a schema for a 100,000-row list. Counts stay exact; field details come from the first 500 items, and the rendered schema says `(details from a sample)` so the model knows |
| 8 | **A `mode` argument on the agent** (`auto` / `single` / `multi`) | The service was specified as having this, but it has to be enforced in the agent's phase check, so it lives there and the service passes it through |
| 9 | **Delegation lives in `json_agent_core.py`, not `json_agent_service.py`** | The design describes delegation under the service, but the mechanism — check the plan, run waves, consolidate — is pure phase logic and needs only datasets, which the agent already has. Keeping it in the core means the core is complete on its own |
| 10 | **`JsonAgentConfig` lives in `json_agent_data.py`** | Everything needs the limits, so defining the config higher up would make the imports circular. It is re-exported from `json_agent_core.py` and from the package root, so callers still find it where they expect |
| 11 | **A `threading.Lock` in `ToolBox` and `DataStore`** | The tool calls of one reply run in parallel threads; handing out result ids (`R1`, `R2`, …) and writing to the evidence store must not interleave |
| 12 | **Phase prompts stay in the history, the status line does not** | Both were specified as "added at the end". Keeping fifteen status lines with stale numbers in the context confuses the model, so the status line and the notes are rebuilt each turn and only the phase prompt is kept. The stable start of the prompt is untouched either way, so caching still works — measured at 10,496 of 16,702 prompt tokens cached |
| 13 | **A `tests/` folder** | Tests were asked for, but the module is specified as a fixed set of files. The tests sit in a sub-folder so those files stay the deliverable |
| 14 | **`__init__.py`** | Needed to import the folder as a package. It only re-exports, and it loads `json_agent_service.py` lazily, so pandas stays optional |

---

## 4. Deviations from the design

| Design says | Code does | Reason |
|---|---|---|
| Read CSV with `pandas.read_csv` | CSV is read with the built-in `csv` module; pandas is still used for `.xls` and for DataFrame input | Another requirement says every cell must be read **as text first** and converted per column afterwards, so that an id like `00123` survives. That is the opposite of what `read_csv` does by default, and fighting its type inference costs more code than reading the rows directly. Both paths end in the same cleaner, so Excel and CSV behave identically |
| Use orjson for JSON parsing | orjson is used only for files over 5 MB | The built-in parser is the only one that can report **duplicate keys**, which the loader is required to do. Big files take the fast path, and the report says the duplicate check was skipped rather than staying silent |
| `data={"clients": ..., "market": ...}` means several datasets | Several datasets are passed as `datasets={...}`; `data=` is always one dataset | A dict of dicts is genuinely ambiguous: a market file has exactly that shape (`indices`, `fx`, `quotes`) and would silently become three datasets. Guessing wrong changes every evidence path in the answer, so the caller says which one they mean. `JsonAgentService` always passes names explicitly |
| Tool definitions should cost about 2,800 tokens | They cost 4,211 | Each description carries "when to use / when not to / one example", which the prompt design requires. They sit in the cached part of the prompt, so the cost is paid once per run rather than per turn |

---

## 5. Verification: every requirement, where it lives, how it was checked

Names in the **Checked by** column are functions in `tests/test_json_agent.py`
unless marked *live*, which means it was exercised against a real
`gpt-5.4-mini` deployment.

The **Ref** column is the requirement id in the design document, for anyone
tracing back to it. The **Requirement** column stands on its own.

### Agent core

| Ref | Requirement | Where | Checked by |
|---|---|---|---|
| F1-F4 | the module is these files, in these layers | `json_agent_data.py` + `json_agent_tools.py`, `json_agent_prompts.py`, `json_agent_llm.py` + `json_agent_core.py`, `json_agent_service.py` | module imports, 49 tests |
| M1 | accept a LangChain chat model | `llm.LangChainAdapter` | `test_adapter_detection` |
| M2 | accept an OpenAI-compatible client | `llm.OpenAIClientAdapter` | *live* (all runs) |
| M3 | accept a text-only LLM, which answers in JSON instead of calling tools | `llm.TextLlmAdapter`, prompt block B8 | `test_text_only_llm_protocol` |
| M4 | detect which of the three was passed in, in that order | `llm.detect_adapter` | `test_adapter_detection` |
| M5 | one internal message format for all three | OpenAI chat dicts throughout | every loop test |
| M6 | read back text, tool calls, usage and finish reason | `_read` of each adapter | `test_usage_and_debug_are_filled_in` |
| M7 | async throughout, with sync calls run in a thread | `LlmAdapter.acomplete`, `JsonAgent.run` | all tests (via the sync wrapper) |
| M8 | tell temporary errors from permanent ones | `classify_llm_error` | `test_permanent_llm_error_stops_the_run`, `test_temporary_llm_error_is_retried` |
| A1 | a native tool-calling loop | `JsonAgent._loop` | *live* |
| A2 | run the independent calls of one reply in parallel | `_execute` + semaphore | `test_happy_path_with_parallel_calls` |
| A3 | run dependent calls sequentially across turns | the loop itself; taught in prompt block B2 | *live* (every multi-step run) |
| A4 | batch tools, so one call can carry several requests | `get_values(requests=[...])`, `search(terms=[...])` | `test_get_values_paging_and_missing` |
| A5 | `final_answer` must be called alone | `_pre_check` + note N4 | `test_final_answer_must_be_alone` |
| A6 | handle a plain-text reply that calls no tool | `_handle_plain_text` | `test_plain_text_reply_is_retried_then_wrapped`, `test_first_reply_without_tools_is_accepted` |
| A7 | carry a one-line thought in every reply | `next_step.thought` -> `debug.steps[].llm_note` | `test_usage_and_debug_are_filled_in` |
| A8 | the LLM chooses the next phase, not Python | `_advance` | `test_phase_move_that_is_not_allowed_is_refused` |
| S1-S8 | summarise any JSON shape readably, without recursion | `build_schema`, `render_schema` | `test_schema_describes_uneven_records`, `test_schema_survives_very_deep_data`, `test_schema_sampling_reports_real_counts` |
| T0 | paths are lists; `*` means all, `-1` means last, fields use dot form | `resolve_path`, `get_field` | `test_paths_wildcards_and_errors` |
| T1 | `get_schema` | `ToolBox.tool_get_schema` | `test_get_schema_and_search` |
| T2 (a-g) | `search` returns the match, its record and its path pattern | `tool_search`, `SearchIndex` | `test_get_schema_and_search` |
| T3 | `get_values` | `tool_get_values` | `test_get_values_paging_and_missing` |
| T4 | `query_records` | `tool_query_records` | `test_query_records_filter_compute_sort` |
| T5 | `aggregate` | `tool_aggregate` | `test_aggregate_counts_and_reports_skipped_values` |
| T6 | `join_records` | `tool_join_records` | `test_join_records_across_datasets` |
| T7 | `calculate` | `tool_calculate` | `test_calculate_and_saved_results` |
| T8 | `final_answer` | `FinalAnswerArgs` + `_accept_answer` | every loop test |
| T9 | `save_as`, keeping a result as a new dataset | `DataStore.save` | `test_calculate_and_saved_results` |
| T10 | a safe expression evaluator — arithmetic only, never `eval` | `SafeExpression` | `test_expression_allows_only_arithmetic`, `test_expression_guards` |
| T11 | `next_step`, the control tool that carries the phase decision | `NextStepArgs` + `_advance` | `test_usage_and_debug_are_filled_in` |
| T12 | every tool returns the same result shape | `ToolResult.for_llm` | `test_every_tool_returns_the_same_shape` |
| V1-V3 | one number conversion, exact precision, sensible result type | `to_number`, `number_out` | `test_to_number_handles_every_shape`, `test_decimal_precision_and_result_type` |
| V4 | type-safe comparisons | `compare_values` | `test_comparisons_are_type_safe` |
| V5, V7 | report counts and skipped values, at most 5 examples each | `ToolStats`, `ToolIssue` | `test_aggregate_counts_and_reports_skipped_values` |
| V6 | never return 0 when nothing was usable — fail instead | `tool_aggregate` | `test_aggregate_refuses_to_invent_a_zero` |
| E1 | an LLM error stops the run | `arun` error handling | `test_permanent_llm_error_stops_the_run` |
| E2 | check arguments before running anything | `ToolBox.run` validation | `test_every_tool_returns_the_same_shape` |
| E3 | data errors come back with a usable hint | `ToolFailure` + `_keys_hint` | `test_paths_wildcards_and_errors` |
| E4 | a bug in our own code is reported, not raised | `ToolBox.run` catch-all | `test_every_tool_returns_the_same_shape` |
| E5 | repeat limits, a cache for identical calls, a forced finish | `_pre_check`, `_check_limits` | `test_repeated_failing_call_is_blocked_then_finished`, `test_identical_successful_call_comes_from_cache` |
| C1-C4 | keep every result in full; keep an evidence store that is never shrunk | full results in the history, `ToolBox.evidence` | `test_big_results_are_paged_never_cut_silently` |
| C5-C11 | shrink the history with map-reduce when it gets too big | `_compact` and its helpers | `test_compaction_keeps_numbers_and_shrinks_the_history` |
| C9 | check every compacted number against its source | `_check_numbers` | `test_compaction_replaces_numbers_it_cannot_confirm` |
| C12 | survive a map or reduce reply that is not valid JSON | `_json_call` + keeping the chunk raw | `test_compaction_keeps_a_chunk_it_cannot_read` |
| PA1-PA9 | phases chosen by the LLM, checked by Python | `prompts.PHASES`, `_advance`, `build_messages` | phase tests + *live* |
| PA4.2 | a bad delegation plan is retried once, then delegation is closed | `_delegate`, `_allowed_next` | `test_a_bad_plan_is_refused` |
| PH1-PH4 | one short prompt per phase | `prompts.PH1`-`PH4` | *live* |
| B1-B10 | the system prompt is assembled from blocks | `prompts.build_system_prompt` | `test_usage_and_debug_are_filled_in` (versions) |
| N1, N4-N9 | the one-line notes Python appends after a turn | `prompts.NOTES` + call sites | `test_made_up_numbers_are_caught`, `test_final_answer_must_be_alone`, `test_tool_not_allowed_in_the_finish_phase` |
| PR1-PR4, PR7, PR8 | the prompts outside the main loop | `json_agent_prompts.py` | compaction and delegation tests |
| O1 | exact token totals, estimated breakdown | `Usage.tokens`, `token_breakdown.method` | `test_usage_and_debug_are_filled_in` |
| O2 | `verified`: every evidence path exists, every number came from a tool | `_verify` | `test_made_up_numbers_are_caught`, `test_evidence_path_must_exist` |
| O3 | optionally return the whole message history | `config.return_messages` | `JsonAgentResult.messages` |
| O4 | the service totals up what every agent used | `_merge_usage`, `load_report` | `test_delegation_runs_tasks_in_waves` |
| O5 | verbose levels; level 2 adds full results and per-call tokens | `llm.Verbose` | *live* (output in section 6) |

### Service

| Ref | Requirement | Where | Checked by |
|---|---|---|---|
| L1 | accept a path, bytes, an upload, a dict, a DataFrame or a name mapping | `_read_source` | `test_service_keeps_going_when_one_file_fails` |
| L2 | read JSON, JSONL, CSV and Excel; a clear error for anything else | `load_source` | `test_load_json_problems`, `test_wrong_extension_and_unsupported_format` |
| L3a-L3l | clean table data: headers, title rows, empty rows, leading zeros, types, dates, NaN, numpy types, formulas, merged cells, hidden sheets, empty sheets | `_grid_to_records`, `_excel_grids` | `test_load_csv_with_messy_headers_and_encodings`, `test_load_excel_with_merged_cells_and_formulas` |
| L4 | survive a wrong extension, a corrupt or empty file, an oversized file, duplicate keys, NaN, odd encodings, the same file twice, two files with one name | `_detect_format`, `_read_source`, `JsonAgentService.load` | `test_wrong_extension_and_unsupported_format`, `test_load_json_problems` |
| L5 | report exactly what each source turned into | `SourceReport` | *live* (section 6) |
| L6 | cache loaded files in memory by content | `JsonAgentService._cache` | `_cache_key` |
| MF1 | the LLM chooses one agent or several | the `analyse` phase + `mode` | `test_mode_single_refuses_to_delegate` |
| MF2 | optionally treat each section of a file as its own dataset | `excel_sheets_as_datasets` | `load_source` argument |
| MF3 | run the tasks in dependency waves | `_delegate`, `_waves` | `test_delegation_runs_tasks_in_waves` |
| MF4 | pass findings between agents as structure, not prose | the `_delegate` findings dict | same test |
| MF5 | a failed task skips whatever depended on it, and says so | `_delegate` | same test |
| MF6 | each agent gets its own context; the consolidator never sees raw data | each sub-agent builds its own `ToolBox` | same test |
| MF7 | cap the number of datasets per request | `config.max_datasets` | `JsonAgentService.load` |
| MF8 | rate limits per minute, concurrency, adaptive from response headers | `RateLimiter` | `test_rate_limiter_waits_when_the_minute_is_full` |
| MF9 | handle no sources, some failing, all failing, FastAPI use, a shared service, and a stable output order | `_prepare`, `ask` / `aask` | `test_service_without_sources`, `test_service_keeps_going_when_one_file_fails` |
| Q1-Q3 | unit, loop and loader tests | `tests/test_json_agent.py` | 49/49 pass |
| Q4 | a question set that can compare prompt versions | `tests/question_set.py` | 10/10 correct |

---

## 6. What was actually run

**Unit and loop tests** — `python research/json_agent_module/tests/test_json_agent.py`
-> **49/49 passed**, no network.

**Question set against a real deployment** — `python research/json_agent_module/tests/question_set.py`
-> **10/10 correct**, 40 LLM calls, 238k tokens of which 199k were served from
cache, 81 seconds for the whole set.

| Question | LLM calls | Answer |
|---|---|---|
| total equity value of C1001 | 3 | INR 1,036,920 |
| whole portfolio of C1001 | 3 | INR 1,559,890 |
| client with the highest portfolio | 3 | Priya Iyer, INR 2,231,600 |
| holdings per client | 5 | 7 / 6 / 5 |
| Infosys position at market quotes | 4 | INR 336,000 |
| "how much is Reliance worth for Aarav" | 5 | INR 352,800 |
| who beat their benchmark | 4 | all three, by 1.6 / 3.6 / 0.6 points |
| distinct asset classes | 3 | Equity, Debt, Gold, Cash |
| how many clients live in Mumbai | 5 | says the data has no city field, and lists the fields it does have |
| risk profile of every client | 5 | Moderate / Aggressive / Conservative |

**Service over real Excel files** — 2,306 rows from two workbooks plus
`clients.json`, question "total net amount of sales per country":

```
Singapore 84,036,463.83 | India 81,488,011.40 | USA 79,269,801.27
Germany   74,660,515.27 | UK    66,416,776.22
```

Checked independently with `pandas.groupby`: **identical to the cent**. The
agent also reported the 28 rows with no country or no amount without being
asked, which is the "report what you skipped" rule working.

### What the live runs proved

* **Prompt caching works as designed.** 10,496 of 16,702 prompt tokens came
  back cached on the second call of a run, because the system prompt and the
  nine tool definitions are byte-identical every time.
* **The LLM never does the arithmetic.** Every number in every answer came out
  of `aggregate` or `calculate`, and `verified` was `True` on all of them.
* **A wrong number is caught.** When a scripted model claimed a total that no
  tool had produced, the evidence check rejected it, and the retry answered "I
  cannot confirm that from the data."

---

## 7. Not implemented, on purpose

| Item | Why |
|---|---|
| `.yaml`, `.xml`, `.parquet`, `.ods` readers | Not needed. Such a file gets a clear "unsupported format" error listing the formats that are supported |
| Any database, SQL or disk storage | Everything stays in memory, by design |
| A router that picks the mode before the run | Removed from the design: the LLM decides in its first reply instead |
| A separate "response writer" LLM call | `final_answer` is already structured and the answer-style block sets the length, so a rewriting call would cost time and tokens without adding information |
| Notes N2 and N3 | Removed from the design once the status line began carrying the same numbers every turn |
| A separate planner prompt | Merged into the analyse-phase prompt: planning happens in the `analyse` reply |

---

## 8. Split and clean-up (2026-10-29)

`tools.py` (3,448 lines) and `agent.py` (2,467 lines) had grown too long to
read, so each was cut in two along a seam that already existed in the code.
Nothing moved between the two halves of a pair, and no behaviour changed: the
same 49 tests pass before and after.

| Was | Is now | The seam |
|---|---|---|
| `tools.py` | `json_agent_data.py` | everything that only understands *data*: config, error and result shapes, token counting, number conversion, comparisons, safe expressions, paths, schema, search index, value shaping, `Dataset` / `DataStore` |
| | `json_agent_tools.py` | everything that is an *operation*: rows and the where / compute / sort engine, the tool argument models, search ranking, the tool registry and `ToolBox` with the nine tools |
| `agent.py` | `json_agent_llm.py` | everything between the loop and the provider: what a run measures (`Usage`, `DebugInfo`), the three adapters, `RateLimiter`, `Verbose` |
| | `json_agent_core.py` | the loop itself: `JsonAgentResult`, `_RunState`, `JsonAgent` (phases, tool calls, verification, compaction, delegation) and the two factory functions |
| `prompts.py` | `json_agent_prompts.py` | renamed only |
| `service.py` | `json_agent_service.py` | renamed only |

Three helpers now cross a file boundary, so they lost their leading
underscore: `_is_keyed_collection` -> `is_keyed_collection`, `_parse_date` ->
`parse_date`, `_short_tokens` -> `short_tokens`.

### Dead code removed

| What | Why it was dead |
|---|---|
| `_RunState.verify_problems` | written twice, read nowhere; the same problems already go to `debug.warnings` |
| `LlmReply.model` | every adapter filled it in, nothing ever read it; `debug.llm` reports the adapter's own `model_name` |
| the `call_id` argument of `_parse_arguments` | never used in the body |
| `"start": index` in the compaction blocks | never read by any of the block helpers |
| `Dataset.temporary` | set by `save_as`, read nowhere |
| the `names=` argument of `build_tool_definitions` | every caller builds all nine tools |
| `prompts.BLOCKS`, `prompts.PHASE_ORDER` | registries nothing looked up |
| `PhaseSpec.name` and `PhaseSpec.description` | the name duplicated the `PHASES` key and the description was never read; both are comments now |
| a duplicated JSON extractor | the text-only adapter and compaction had the same fenced-JSON parser twice; it is now `extract_json_object` |
| a duplicated number check | `_verify` and `_check_numbers` had the same regex and the same tolerance twice; they are now `_numbers_in` and `_is_one_of` |
| a dict comprehension that only copied a dict, and an `isinstance(..., (dict, list)) and not isinstance(..., Mapping)` that could only ever mean `list` | in `json_agent_service.py` |

### Two limits that existed but were never applied

* `_delegation_blocked` lived on the **agent**, not on the run state, so a
  refused plan stayed refused for every later question asked of the same
  agent. It is now `_RunState.delegation_blocked`, which is what the rest of
  the run state promises.
* `config.max_delegation_rounds` and `_RunState.delegation_rounds` were both
  written and never compared. `_allowed_next` now drops `delegate` once the
  limit is reached, which is what the setting says it does.

---

## 9. Prompt revision 2.0 (2026-10-30)

`PROMPT_VERSION` is now `2.0`; the blocks B1, B2, B3, B7, B8, B9, the phase
prompts PH1, PH2, PH3 and the compaction prompts PR3, PR4 are at `2.0`. Two
rules drove the rewrite.

**No prompt names a field, key or value of any particular dataset.** Version 1.0
taught the model the shape of the demo data: `C1001`, `holdings`, `symbol`,
`asset_class` / `Equity`, `units * current_price`, `sector`, `1559890`. On a
different dataset that is not neutral wording — a model that has read
`{"field": "asset_class", ...}` ten times will reach for a field like it, and
the run spends a turn and a slot in the error budget finding out it does not
exist. Every such example is now a `<slot>` the model fills from the schema,
and B1 says once that angle brackets are never sent literally.

The same applies to the text the tool definitions carry, which is easy to
forget because it does not look like a prompt: `Field(description=...)`, the
docstrings pydantic copies into the JSON schema (`SortSpec` was leaking
`market_value`), and the `hint=` of the errors the model reads.

**Say each thing once, in the place it is read.** B2 listed which tool does
what and so did B3; B2 now keeps the workflow and B3 keeps the routing. "Never
do the arithmetic yourself" appeared in six places with six wordings; it is one
rule in B1 now, plus the short per-tool `DO NOT` and the per-phase reminder
where the temptation actually is.

The one addition is a five-line legend in B7 for reading the schema: `{*}`,
`[*]`, `in 7/10`, `values:`, `range`, `... N more`. Python emits those markers
and nothing explained them. Teaching the *notation* is what replaces teaching
by example data.

| | 1.0 | 2.0 |
|---|---|---|
| system prompt | 885 | 975 |
| tool definitions | 4,211 | 4,220 |
| **cached prefix** | **5,096** | **5,193** (+1.9%) |

The prefix is byte-identical on every call of a run, so the cost is paid once
per run, not per turn.

Prompt changes are not covered by the 49 tests, which check the loop rather
than the wording. `tests/question_set.py` is what compares two prompt versions
on accuracy, and it needs a live model.

---

## 10. Prompt revision 2.2 — the shape of the final answer (2026-10-30)

`PROMPT_VERSION` is now `2.2`. B5 is at `3.0`, B8, B9 and PH3 at `2.1`, and
there is a new block **B10 Formatting**. The run is unchanged; only what the
answer looks like is.

**The answer text is the whole product.** `result.response` is the `answer`
string and nothing else — `key_values`, `evidence` and `assumptions` are
returned next to it but never rendered, so a number that lives only in
`key_values` is a number the reader never sees. B5 now says that outright.

**B5: the short version first, then the detail.** The old `detailed` style read
as one long block, which buried the answer. It is now: answer in the first one
or two sentences with the headline figure inside them, then the explanation,
then the figures (as a table where one fits), then the scope bullets. The length
follows the question — a single figure gets no table.

**B10: the Markdown that actually renders.** The answer is shown through the
safe Markdown→DOM converter in `app/static/app.js`, and dropped raw into
`report.md` by `run_question_bank.py`. The converter supports headings, GFM
pipe tables, bullet and numbered lists, `code`, bold and italic — and nothing
else. So B10 allows paragraphs, bullets, bold/italic/code and pipe tables, and
forbids code fences, block quotes, links, images, HTML and nested bullets,
which would reach the user as raw characters. Headings are forbidden too, for a
different reason: `report.md` already puts each answer under an `###`, and a
chat answer that needs section titles is too long.

B10 is mostly about tables, because that is the decision the model gets wrong
in both directions: it writes a table for two numbers, or a wall of prose for a
ten-row ranking. It gives the cases where a table pays (ranking, breakdown,
comparison, the same measures over several records), the cases where it does
not (one figure, a yes / no, an explanation of *why*), the column rule (only
what the question needs plus rank / share / gap; two to five columns; never
every field the schema has), unit in the header, `n/a` for a skipped value,
~10 rows, and the exact pipe syntax — one row per line, same cell count, blank
line around it — since a malformed table is shown as raw text rather than
failing loudly.

Comparisons get their own rule: things compared in the rows, measures in the
columns; with exactly two, a column each plus a `Difference` or `Change (%)`
column — and that difference comes from `calculate`, like every other number.
The verifier is untouched and only checks `key_values`, so a table does not
weaken it; B1's "never work a number out yourself" still covers every cell.

**Where it does not apply.** A sub-agent writes for the consolidator, not for a
person, so B9 now ends by telling it to return plain values with no tables and
no formatting — formatting a sub-answer costs tokens and is thrown away. B8
(text-only LLMs) gains one line: the answer is a JSON string, so its line breaks
are written `\n`. PH3 points out that consolidation, where several tasks
answered the same thing for different datasets, is where a table usually wins.

B10 sits after B5 and before B6, inside the static part of the prompt, so the
cached prefix is unaffected. It adds ~650 prompt tokens, cached from the
second call of a run onwards.

---

## 11. Citations: which figures were worked out (2026-10-30)

`JsonAgentResult.citations` lists the figures in an answer that a tool worked
out, and the ones no tool returned at all. Values read straight from the data
are **not** listed: their absence is the signal.

```python
Citation(label="units * price by class",
         values=["654400", "19620"],
         note="AI-calculated: sum of units * price grouped by class, 3 values (aggregate, R3)")
```

**Python authors these, not the model.** A self-reported provenance list is
itself model output and can be wrong, which would defeat the point. Everything
needed was already stored: `ToolBox.evidence[result_id]` keeps `{"tool",
"args", "result"}` for every call, and `_verify` already matched the answer's
numbers against them. `_evidence_numbers()` collapsed all of that into a
`set[float]`; it is now built from `_number_sources()`, which keeps the call
each number came from.

**The split is per tool**, because only the tool knows which part of its own
result is arithmetic:

| Tool | Worked out | Read |
| --- | --- | --- |
| `calculate` | the `result` | the `variables` that were passed in |
| `aggregate` | everything | except the group keys |
| `query_records`, `join_records` | the `compute` aliases | every other field |
| `get_values`, `search`, `get_schema` | nothing | all of it |

**One citation per tool call**, so a grouped `aggregate` behind a ten-row table
is one entry with ten values rather than ten entries, and the same calculation
behind two stated figures is not reported twice. Where a call produced more
figures than the answer labelled, the call describes itself instead: borrowing
one row's label for ten rows would name them wrongly.

**Both `key_values` and the answer text are scanned.** Only scanning
`key_values` would miss the computed numbers inside a table, which is most of
them now that B10 makes tables common.

Two things that are deliberately not flagged. Numbers the question itself
contained — "the top 5" comes back as a 5 no tool returned, and calling the
user's own number AI-generated is noise. And numbers a sub-agent accounted for:
its calls live in a toolbox of its own, so `_all_citations` passes the figures
the tasks reported down as already sourced, then carries their citations up the
way `_merge_usage` carries their usage. Without that the consolidator reports
every delegated finding as having no source — which is what the first run of
`test_citations_are_carried_up_from_sub_agents` did.

This catches something `_verify` cannot: `_verify` only checks `key_values`, so
a number invented in the prose passes it. Such a figure comes back here as
`AI-generated: not returned by any tool`.

**Two filters that running real questions forced.** ANN-05 ("top 5 customers
NOW") returns a ranking table, and the first version of the number scan read
`CP-00532` as the number `-00532` and the rank column as five invented
figures. So `_WRITTEN_NUMBER_RE` now has boundaries, which keeps the digits of
an identifier out, and a bare whole number of 20 or less that appears only in
the text and matches nothing is taken for a row number rather than a figure
(`_ENUMERATION_LIMIT`). A number in `key_values` is checked whatever its size:
there the model is asserting a figure, not numbering a row.

No prompt change, no extra LLM call, no tokens. Six tests cover it, including
the delegation one and the ANN-05 regression; `run_question_bank.py` writes
`citations` into each record.

---

## 12. Working on this module

**The prompt text is part of the behaviour.** Four kinds of string reach the
model, and changing any of them can change an answer:

1. the prompts in `json_agent_prompts.py`;
2. the docstring of any pydantic argument model in `json_agent_tools.py` —
   pydantic copies it into the JSON schema sent as the tool definition;
3. every `Field(description=...)` on those same models;
4. the `hint=` text of a `ToolFailure`, which the model reads and acts on.

Ordinary comments and the docstrings of everything else are documentation and
can be edited freely.

To prove an edit changed no model-facing text, dump the surface before and
after and compare:

```python
import json, json_agent_prompts as P, json_agent_tools as T
json.dumps([T.build_tool_definitions(P.TOOL_DESCRIPTIONS),
            T.build_tool_definitions(None),          # the docstring fallback
            P.build_system_prompt("<CATALOG>", "<SCHEMA>", several_datasets=True)],
           sort_keys=True)
```

**Run the tests** with `python research/json_agent_module/tests/test_json_agent.py`.
They need no network. After a prompt change, run `tests/question_set.py` as
well: it needs a live model, and it is the only thing that measures whether the
wording got better or worse.

---

## 13. Fixes for finance use (2026-12-29)

The module is going behind a relationship-manager assistant that answers from
finance data, much of it nested JSON from APIs. A review found places where an
answer could be confidently wrong, a server could stall, or data was changed
without a word. Each was reproduced first, then fixed; every row below has a
test in `tests/test_json_agent_fixes.py` that fails on the code before the fix
(checked against the previous commit: 0/25 pass there, 25/25 now).

### Wrong figures

| Was | Now | Where |
|---|---|---|
| `"1,00,000"` and `"12,34,567"` (Indian grouping) were invalid, so a total silently left out every amount of a lakh or more (144,999 reported for 1,479,566) | read as numbers, like `"1,234,567"` | `to_number`, `_INDIAN_THOUSANDS_RE` |
| `"INR 1,036,920"`, `"Rs. 5,000/-"` were invalid | read, with the currency kept on the conversion; `"EUR123"` stays an id (a space must separate code and number) | `to_number` |
| a total over `"₹…"` and `"USD …"` values was added up without a word | the aggregate says the values name different currencies | `FilterReport.currencies`, `tool_aggregate` |
| `save_as` with `limit=5` saved every matching row: a later sum over "top5" covered all 1,000 (499,500 instead of 4,985) | an explicit `limit` / `offset` saves exactly that window; rows are saved whole, not as stubs; a given dataset cannot be overwritten | `ToolBox._save_rows`, `DataStore.save` |
| `group_by` split `Equity` / `equity` / `Equity ` into three groups while filters treated them as one | one identity rule for groups, distinct and value_counts, with a note when spellings were merged; objects compared whole, not by their first 60 characters | `_group_identity` |
| `round()` was banker's rounding (12.345 -> 12.34) | half up, as Excel (12.35) | `SafeExpression._call` |

### Verification that meant what it says

| Was | Now |
|---|---|
| an answer with no `key_values` was `verified=True` whatever its text said | figures in the answer text count too; years, days of written dates, row numbers and the question's own numbers are not figures; no extra LLM call for the text check |
| a key value written `"INR 987,654"` was skipped by the check | every figure inside a formatted value is checked |
| a delegated answer always failed the check (the sub-agents' tools are in their own toolboxes) and cost a retry whose note told the model its correct numbers were unsourced | the sub-agents' evidence is carried up and counts (`JsonAgentResult._evidence`, `_RunState.sub_evidence`) |
| rounding a figure to the decimals shown (`19.1%` for 19.1234) failed the check | allowed, at the precision the figure is written with |

### Availability

| Was | Now |
|---|---|
| a run cut off by the time limit during an LLM call never gave its limiter slot back; after `max_concurrent_llm_calls` such runs no call of the service could start | `_call_llm` settles on cancellation; `settle` is idempotent |
| the limiter used asyncio primitives tied to one event loop while `ask()` from a thread pool runs a loop per thread | one thread lock and an in-flight counter; no loop-bound state |
| a raw Anthropic client was rejected (the user's `test.py` failed after loading its file) | `AnthropicClientAdapter`, recognised by `messages.create`; the service checks the LLM at construction |
| a parent time-out during delegation threw away the sub-tasks that had finished; each sub-agent had the full time limit | sub-agents get the time left minus a consolidation reserve; finished tasks are kept in the run state and in the fallback answer |
| NaN in JSONL or in-memory data (pandas `to_dict`) crashed the schema with `decimal.InvalidOperation`; a JSON file over 5M characters with NaN was rejected by orjson | NaN is "missing" everywhere; orjson failures fall back to the built-in parser |
| an upload or a DataFrame passed directly, or in a list, was iterated (lines / column names) | recognised as one source wherever it appears; an async `UploadFile` gets a clear error |
| every question re-counted tokens and rebuilt the schema of every dataset (3.5 s per question on 31 MB); `aask` did its loading on the event loop | `Dataset` objects are cached with the file; whole-dataset token counts above 400k characters are estimated; loading and prompt building run in worker threads |
| the load cache grew without bound and ignored the name the same file was asked for under | LRU (`cache_size`, default 16), keyed with the name |

### Data changed without a word

| Was | Now |
|---|---|
| a CSV written with `", "` lost the leading zeros of ids (`00123` -> 123) and split quoted fields | `skipinitialspace`, and the id check runs on trimmed text |
| headers `A, A, A_2` produced two columns named `A_2`, one overwriting the other | made-up names never take a name another column has |
| cells past the header (often an unquoted `1,200`) vanished and shifted the row silently | reported with their row numbers |
| formula cells never calculated by Excel read as empty with no warning, though a comment promised one | counted from the sheet XML and reported; dropped empty columns are named |
| none of these warnings reached the model | a short "Loading notes" block goes into the system prompt |

### Reading nested data

| Was | Now |
|---|---|
| keys past `schema_max_keys` were unreachable: the hint said "use get_schema", which used the same truncated schema | `get_schema` reads `Dataset.full_schema` (up to 1,000 keys per object) |
| a field present only in records past the sample was missing from the schema | the keys of later records are read and such fields listed, flagged as rare |
| text over 400 characters could never be read whole | `max_text_chars` in the config, `max_chars` on `get_values` |
| `query_records` rows were always depth 1 | `depth` parameter |
| `_fit` reported "31 of 31" after dropping 9 requested paths, and "126 of 126" for 300 groups that could not be paged | true totals, the left-out paths listed, `offset` on `aggregate`, at least one item always shown, schema text cut by lines |
| no way to keep always-null fields or API envelopes out of the run | `drop_null_fields`, `exclude_fields`, applied once per dataset by `prepare_data` without touching the caller's objects |
| sorting by a date before 1970 raised `OSError` on Windows | epoch arithmetic instead of `datetime.timestamp()` |

Model-facing text changed in four places: the descriptions of `get_values`
and `query_records`, the new `depth` / `max_chars` / `offset` arguments, and
the `save_as` description - each to say what the tool now does.  The prompt
blocks are unchanged.

---

## 14. Live test on real client data (2026-12-29)

The agent was run through the Claude gateway on a 1.76 MB nested portfolio
file - 3 clients x 4 portfolios, each with holdings, transactions, allocations,
performance and risk statistics - with 15 relationship-manager questions. Every
answer was compared, figure by figure and name by name, with values computed
straight from the file. Each row below was found that way, fixed, and run again.

| Found | Fix | Where |
|---|---|---|
| Nested rows had no owner: a client-wise breakup took one call per client, and the model matched array positions by hand - it swapped two clients' figures, and once ran out of time rebuilding the mapping | rows carry the id fields of the records above them (`client_id`, `portfolio_id`) - in `where`, `group_by`, and in every row returned or saved, `select` or not | `collect_rows`, `_parent_ids`, `_record` |
| Names paired with the wrong figures: the schema listed a field's values sorted, so `CL-001 \| CL-002 \| CL-003` sat beside `Aarav Mehta \| Kabir Iyer \| Nisha Rao`, and a portfolio was credited to the wrong client | values are listed in data order, so two fields of the same records line up; B3: a name goes with a figure only from the same row or a matched id | `build_schema`, B3 |
| Separate `get_values` lists lined up by position swapped two portfolios' rows | `get_values` notes when several requests read fields of the same records and points to `query_records` | `tool_get_values` |
| A `search` match said whose it was only by position (`clients[1]`); a run of the S1 question credited a sold position to the wrong client | search matches name the id fields of the records above them (`client_id`, `portfolio_id`) | `_identity_of` |
| `current_price` matched "curr", so every total warned of mixed currencies | unit fields matched as whole words | `_looks_like_unit_field` |
| A figure in the answer text that no tool returned was reported but never corrected | it gets the run's one retry; tools stay open so the model can check it with `calculate` (forcing `final_answer` there had it swap a right 38.44% for a guessed 37.4%) | `_accept_answer` |
| "49 of 126 holdings", read from a tool's `page.total` / `stats`, was flagged as unsourced | counts a tool reports beside its data count as returned | `_number_sources` |
| Schema-summary numbers had been accepted as read; the model then described records it never fetched | not accepted: a figure comes from a tool call in this run (schema ranges describe a field, and on big lists come from a sample) | `_verify`, `_unsourced_in_text` |
| "₹65M", "₹5.17M" were never checked (the suffix hid them); "₹33.51 lakh" was always flagged | figures with a scale word - K, lakh, crore, M / Mn, Bn - are checked at that size, rounding included | `_SCALES`, `_written_value` |
| "shares" counted a REIT | B2: a word that names a kind of record is a filter | B2 |
| Business words against developer field names: `search(["profit"])` finds nothing, `["profit", "pnl"]` finds `unrealized_pnl` | B2 rule 2: translate the question into the schema's names, and search with the field-name forms too | B2, `search` |
| `terms` sent as a string, `assumptions` as objects | accepted | `SearchArgs`, `FinalAnswerArgs` |

**Your own instructions.** `JsonAgentService(instructions=...)` applies to every
question; `ask(..., instructions=...)` / `aask` add to it for one. `JsonAgent`
and `create_json_agent` take the same argument. They go after the static
prompt under their own heading, reach the sub-agents, and cannot relax the
rules on numbers. They are the place for definitions the data does not state -
which fields make up a total, what "profit" means for this book.

**Prompt versions.** `PROMPT_VERSION` 2.3; B2 2.2, B3 2.1.

**Tried and taken out.** "A breakdown must add up to its total row" was put in
B2 and then in B10; in neither place did the model check the sum, so it was
removed rather than left as text that does nothing. The case it was for - a
P&L table that listed a fee the total already holds inside cost basis, or left
out two of its parts - is a data definition the file does not state. Passed as
`instructions` ("total_pnl = realized + unrealized + dividends + interest -
management fees; transaction fees are inside cost basis"), the table added up
exactly in both runs, in 3-4 calls.

**Result.** In the last run all 15 questions were answered and 14 verified, and
every headline figure and every client / portfolio attribution matched the
file. The client-wise breakup that at the start took 10 calls and 301 s, with
two clients' figures swapped, took 8 calls and 142 s, exact.

**What the checks still cannot catch.**
- A right figure next to the wrong name or claim: names are not checked. The
  parent ids, the data-ordered schema and B3 make it rarer, not impossible.
- Counts of 20 or less in the text ("4 of 12"): small numbers sit in most tool
  results anyway, so matching cannot tell a wrong one. B2 rule 8 asks for them
  from a tool.
- Words for arithmetic ("more than double", "nearly five times").
- The order of rows the model sorted itself (two rows of a twelve-row ranking
  came out swapped in the last run).
- Which fields make up a total, when the data does not say: give it in
  `instructions`.

**The LLM client's own timeout.** One gateway call hung for 300 s and the run
ended `partial`. A synchronous client runs in a worker thread that the
agent's time limit cannot stop, so set the client's timeout below
`timeout_seconds` (`Anthropic(..., timeout=120, max_retries=1)`); with it, the
same question answered in 23 s.

**Rate limits are per deployment.** The defaults (180 requests and 180,000
tokens a minute) are 90% of a gpt-5.4-mini quota. On Claude, the S1 question
widened to sold positions spent 75 s of its 300 s waiting on that limiter
(16 calls, 402k tokens, every call resending the conversation) and ended
`partial`. Set `requests_per_minute` / `tokens_per_minute` from the Claude
deployment's own quota, and give heavy questions a longer `timeout_seconds`.

---

## 15. Lists without a `"*"`, and percentages in `aggregate` (2026-12-30)

### A field name right after a list

**Seen:** `get_values` with `["dto", "portfolioIds"]` failed with "dto is a list,
so the next path element must be a number", regularly. The model fixed it on the
next turn, but every time that cost a turn.

**Root cause:** API responses often wrap their records in a list of one
(`"dto": [{...}]`). The schema shows `dto: list[1] of object` and its children as
`dto[*].portfolioIds`, and the model reads the list of one as a plain object and
drops the `[*]` (or copies `"[*]"` itself into the path).

**Fix:** `resolve_path` reads such an element the way it was meant -
`["dto", "*", "portfolioIds"]`, and `"[*]"` / `"{*}"` as `"*"` (as `get_schema`
already did) - and says so in `notes`. `_forgiving_step` runs **only when every
branch of the step has already failed**, so a path that resolves today
resolves exactly as before. A key no item has, or an index past the end, fails
with the same message as before. The note goes back from `get_values`,
`query_records`, `aggregate` and `join_records`. `search` (`under_path`) and the
answer check (`_verify` evidence paths) accept such a path silently: it names
data that exists.

**Checked:** 192 tool calls on the 1.76 MB portfolio file, run through the
previous commit and this one: 154 of 156 ordinary calls identical byte for byte
(the other 2 differ only in the reworded note below); all 36 calls with a
missing `"*"` failed before and succeed now, and each returns exactly the values
of the same path with the `"*"` written in.

### Percentages

**Seen:** there was no way to get a share of a total. B10 asks for a
`<share> (%)` column in a breakdown, and B2 rule 4 for a rate from group totals,
so a breakdown of N groups took `aggregate`, then a total, then N `calculate`
calls - 2-3 extra LLM turns. With `limit` the model could not even work out a
share, because it never saw the groups left out.

**Decision:** no separate tool. Shares and ratios need the group totals, and
`aggregate` already has them: a percentage tool would always run after it, so
it would add a turn every time, plus one more tool definition for the model to
choose between. `calculate` stays for one-off arithmetic on figures already in
hand (a change between two periods); `query_records.compute` for a rate per
record.

**What `aggregate` gained** (all optional; a call without them returns exactly
what it did):

| Argument | Gives | Where |
|---|---|---|
| `percent_of_total` on a `count` / `sum` metric, with `group_by` | `<alias>_pct` per group, 2 decimals half up, of the total over **every** group (before sort / limit / offset), and `totals: {alias: whole}` | `_add_shares` |
| `percent_of_total` on `value_counts` | `pct` on each value, of all values counted | `_add_shares` |
| `where` on a metric | that metric over only the records that pass it; default alias ends in `_where`, so a filtered count never overwrites the group's `count` | `tool_aggregate`, `_metric_alias` |
| `compute` | arithmetic over the metric aliases per group (or over the single result), before sorting, so it can be sorted on | `_compute_over_metrics` |

Notes instead of failures: `percent_of_total` without `group_by` (a single
result is 100% of itself - the note points to a metric `where` + `compute`), on
an op whose groups do not add up (avg, min, ...), a total of 0, and groups of
both signs (a share can then be below 0% or above 100%). A `compute` that
divides by zero, or meets a metric with no value, gives `None` for that group
and an entry in `issues`; a name that is not in the result fails the call with
the names that are. A metric `where` that no record passes is an empty result
(`None`), not "no usable numbers".

The shares and computed values are counted as worked out by the answer check,
like every aggregate figure; the citation note says "as % of total",
"(filtered)" and the `compute` expressions.

**Model-facing text:** the `aggregate` description (a percentages sentence and
a second SHAPE), the three new arguments, the `calculate` description (a share
per group comes from `aggregate`), B2 rule 4 (one sentence), B3 (one bullet),
and the "one group per record" note, which said "derive one with `compute`"
and now says `query_records` `compute` and `save_as`, since `aggregate` now has
a `compute` of its own that cannot make a group field. About 500 more tokens
in the fixed part of every request (tool definitions 4,611 -> 5,021, system
prompt 3,045 -> 3,134), which prompt caching serves after the first call.

**Prompt versions.** `PROMPT_VERSION` 2.4; B2 2.3, B3 2.2.

**Tests:** five more in `tests/test_json_agent_fixes.py` (39/39 pass).
`tests/question_set.py` - the live check of prompt wording - is not in this
copy of the module, so the new wording has not yet been measured on a live
model: run `test.py` with a share question ("allocation by asset class in %",
"return % per client") and a dataset that wraps its records in a list.

---

## 16. The current time, and what counts as an LLM call (2026-12-30)

### The time the question was received

Every LLM call is now told the UTC date and time, so "this month", "the last
30 days" or "year to date" can be read against today instead of being guessed.

- **One time per question**, taken the moment it is received: on the first
  line of `ask()` / `aask()`, before files are loaded and the schema is built;
  on arrival in `run()` / `arun()` when the agent is used directly, which also
  take `now=`.
- **The same time for every call** of that question: the main loop, the forced
  final answer, compaction (a one-line system message - it had none) and every
  sub-agent, which the parent hands its own time.
- **Block B11** (version 1.0) at the very end of the system prompt, about 105
  tokens. It is not in `build_system_prompt`, whose text is unchanged, but is
  added per run in `_start`. Being last and fixed for the run, it leaves the
  cached prefix in front of it intact. It also says what to do when the period
  asked for is past the end of the data: say where the data stops and answer for
  the latest period it has.
- `debug.now_utc` records the time that was sent.

### LLM calls, tokens and tool calls

A check with a scripted LLM that counts its own calls showed `llm_calls` and the
token totals were already exact: only `_call_llm` counts, and only after a reply,
so no tool run was ever counted as an LLM call or given tokens. (The sync
fallbacks in the adapters are one provider call each.) What did not add up:

| Was | Now |
|---|---|
| `tool_calls.total` / `by_tool` counted `next_step` and `final_answer` - the model's own decisions, which nothing runs for: 8 "tool calls" for 5 tools run, 8 for 2 in a delegated run | only tools Python ran (or refused, or served from the cache of an identical call); the decisions are in `tool_calls.control` |
| a delegated run's `per_call` listed only the parent's calls (2 lines against a total of 6) | sub-agent calls are listed, as `task-<id>: <purpose>`, numbered on; `per_call` always has `llm_calls.total` entries |
| the `delegate` phase showed 0 LLM calls while its sub-agents made 4 | counted in that phase, so the phases add up to the total |
| the verbose summary said "tool calls" | `steps N \| LLM calls N \| tool calls run in Python N` |

Nothing in the run logic read the control calls from `tool_calls` (the plain-
text check reads `succeeded` only on step 1, before any tool has run).

**Claude and caching.** The Claude adapter sends no `cache_control`, so Claude
caches nothing and `tokens.cached_prompt` stays 0 there: the whole prompt is
paid on every call. The OpenAI / Azure path caches the prefix by itself.

**Prompt versions.** `PROMPT_VERSION` 2.5; B11 1.0.

**Tests:** two more (41/41). One slows file loading by 2.1 s and checks the
time sent is still the second the question was asked; it fails if the time is
taken after loading.

---

## 17. A run cut short still ends with an answer, on time (2026-12-30)

**Asked:** when a run breaks off - time, an error - it should still reach the
final phase and give an answer, without running past the time limit.

**What happened before**, measured with a scripted LLM:

| Cut short by | Answer | Time |
|---|---|---|
| an LLM call that hangs mid-run | none from the model: the last 5 tool results as raw JSON | on time (async client) |
| the gateway failing mid-run (temporary errors, retries used up) | **none**: "The run stopped because the LLM call failed", whatever had been fetched | - |
| the step limit | the model's ✓, but `stopped_reason` said `final_answer` | - |
| a hung **synchronous** client (as in `test.py`) | raw JSON | **25 s for an 8 s limit**: `asyncio.run` joined the abandoned worker thread |

The 90% check only ran between steps and kept no time for the final call, so
the final call itself could be the one the limit cut.

**Now:**

- **A reserve for the answer.** `finish_reserve_seconds` (default 20% of
  `timeout_seconds`, at most 60, never over half) is kept at the end. Work runs
  until `timeout_seconds - reserve`, cut there by `wait_for` if a step is still
  running; before each step, `_time_for_another_step` stops starting new ones
  that would not finish in time, judged by the average step so far. For
  `timeout_seconds=600` work still ends at 540 s, as the 90% check did; for the
  default 300 at 240 s instead of 270.
- **One place that finishes.** `arun` -> `_finish_late`, for every way the loop
  can end without an answer (time, steps, LLM error): one forced `final_answer`
  call with all the time left, bounded by `wait_for`; if it cannot be made or
  does not arrive, `_answer_from_evidence` as before. Before the call, tool
  calls cut off mid-run get a `not_run` result (`_close_open_tool_calls` - a
  provider rejects a history with an unanswered tool call), and sub-task
  findings that had not reached the history yet are added
  (`_report_finished_tasks`).
- **LLM errors.** A temporary error (429 / 5xx / timeout, retries used up)
  gets the final call; a permanent one (auth, bad request, context too long)
  would fail the same way, so the answer is built from the results. Either
  way `response` is an answer, not just the error; `status` stays `llm_error`.
- **`stopped_reason`** is `max_iterations` when the steps ran out; it stayed
  `final_answer` before (`"final_answer" or "max_iterations"` is always the
  first).
- **`run()` returns on time** with a synchronous client: `_run_to_end` runs the
  loop like `asyncio.run` but closes it without joining worker threads. The
  abandoned call ends in the background.
- **Sub-agents** get the working time left minus a margin (5%, at most 2 s),
  so their findings are in the history before the working time ends; before,
  the time left minus the reserve - the same up to that margin.
- **The status line** shows the working time (`time 120s/540s`), not the whole
  limit, so the model wraps up before the reserve. That number is the only
  model-facing change; the prompts are unchanged.
- `_override`, used only by the old 90% check, is gone.

**Tests:** six more (47/47): hang mid-run (async and sync - both answer within
the limit), the final call itself hanging (stops at the limit, answer from the
results), a temporary and a permanent LLM error, the step limit, tool calls cut
off mid-run.

**Live check** (Claude Sonnet 4.6 through the gateway, the portfolio file), with
expected figures worked out from the file in plain Python:

| Question | Expected | Result |
|---|---|---|
| allocation by asset class, % | 63.10 / 24.27 / 7.00 / 5.63 | exact, one `aggregate` with `percent_of_total` |
| unrealized return % per client | -4.70 / +4.50 / -3.98 | exact; 8 calls - it did not use `compute` per group |
| % of holdings in loss (data wrapped as `dto: [...]`) | 49 of 126 = 38.89% | exact, with a metric `where`; per class exact too |
| transactions in "the last 30 days" | data ends 2026-10-29: Sep 30 - Oct 29, 165 txns | knew today, found nothing, fell back - but to Oct 1 - 29 (29 days, 57 txns) |
| the test.py question with a 45 s limit | a written answer within 45 s | 45.4 s, but the final answer did not fit: raw results |

Two follow-ups from it:

- **The reserve has a floor of 20 s.** Claude took 10-18 s for any reply of
  700-1,000 tokens; 20% of 45 s is 9 s, so the final answer never fitted. Now
  `min(60, max(20, 20%))`, at most half the limit - unchanged from 100 s up.
  With it: **40.7 s**, the model's own answer. Under 45 s left, the final call
  also asks for a short answer.
- **Dates (B11 1.1).** Python now writes the last-30-days window into the
  prompt ("2026-12-01 to 2026-12-30") with the rule "count both ends". The
  window relative to today was right after that (it was Nov 30 before, 31
  days); the fallback to the end of the data was still Oct 1 - 29, which the
  model even called "29 days". A prompt rule does not make the model do date
  arithmetic: the reliable fix is a tool-side window (for example a `where`
  operator for "the last N days of this field"), not done yet.

---

## 18. Detailed answers by default (2026-12-30)

**Asked:** the answers are accurate, but (1) a transaction history for a period
came back as totals per portfolio, not the transactions; (2) a client or
portfolio summary used two to four tools and skipped sections that hold data;
(3) answers should be detailed by default, with analysis, describing what was
fetched and nothing more; (4) a bigger output limit, about 30k tokens.

**Reproduced first, on the old prompts** (live, Claude Sonnet 4.6):

| Question | Old prompts |
|---|---|
| history of PF-01-01, Oct 2026 (5 txns) | listed all 5 |
| all transactions, Oct 2026 (57) | listed all 57 |
| CL-002 history, Q3 2026 (80) | **no rows at all**: summaries by type and by portfolio - issue 1 |
| summary of client CL-002 | **6 sections** (profile, valuation, performance, risk, allocation) - no holdings, attribution, closed positions - issue 2 |
| details of PF-02-01 | thorough already: 12 sections |

The cause of issue 1 was B10's "about 10 rows is the limit" - the model followed
it once a list was long; of issue 2, B2 rule 7 "fetch only what you need".

**Prompt changes** (additions; nothing that worked was taken out):

- B2 rule 7 (2.5): still "never a whole dataset", plus two kinds of question
  that need more than a figure: a LIST to see (fetch the records with
  `query_records`, page until all are in or the first 100, a total goes beside
  the list, never instead of it) and a SUMMARY / details of a record (read every
  section of it that holds facts, in one reply, before writing).
- B3 (2.3): one line - the records themselves -> `query_records`, paged.
- B5 detailed (3.2): explain without "briefly" - drivers, comparison with
  targets / benchmarks / earlier periods where fetched, what stands out; a new
  item 5 "show what was asked to be seen" (the rows, also when there are many;
  a summary gives a part per section read); "describe clearly everything you
  fetched that bears on the question, and nothing you did not fetch".
- B10 (1.2): a ranking or breakdown keeps about 10 rows; a list asked for is
  shown as rows, all up to 100 - with more, the first 100, the total count and
  how to narrow; up to seven columns for a list of records.
- `query_records` description: "USE for ... 'list / show / history of ...'".
- System prompt 3,532 -> about 4,050 tokens; tool definitions unchanged.

**Output limit.** `JsonAgentConfig.max_output_tokens` (default 30,000) sets the
Anthropic adapter's `max_tokens` (it was 8,192) when the agent or the service
builds the adapter from a raw client; an adapter you build keeps its own. The
Anthropic SDK refuses `max_tokens` over about 21k on a non-streaming call made
with its default timeout ("Streaming is required ..."); the adapter passes the
client's own timeout, which skips that guard and changes nothing else.
OpenAI-compatible clients get no limit, so the model's own applies. `test.py`'s
client timeouts went from 120 s to 300 s: a long answer takes 1-3 minutes to
write (a 7,500-token answer took 94 s).

**Found by the live runs and fixed** (each has a test that fails without it):

| Found | Fix |
|---|---|
| **A long final answer was cut to 400 characters** ("... (+11,402 chars)"), its key values turned into stubs. The answer was read from the copy of the `final_answer` result fitted for the LLM (`max_tool_result_tokens`); answers never went over it while replies were capped at 8,192 tokens | `_full_data`: `next_step` / `final_answer` are read from the stored full result |
| a list with a cell missing in some rows (a contribution row without its gross-amount dash) put every value after it under the wrong column - in the old and the new prompts alike | `_table_problems` checks every pipe table of the answer; a broken one gets the one retry (note N10), with only `final_answer` allowed when nothing else was wrong |
| "Trailing 12M TWR" was read as 12 million and failed the check, costing a re-write of a 6,000-token answer (~100 s) | a number of one or two digits with "M" and no currency in front is a period in months (`_PERIOD_RE`); "₹12M", "USD 6M", "65M" are still checked |
| a key value written with the Unicode minus ("−6.72%") was read as +6.72 and failed against -6.715804 | `_UNICODE_MINUS_RE`: U+2212 / an en dash right before a digit is a minus; ids, dates and ranges ("PF-01-01", "1–29") are untouched |

**Cost of detail.** A summary now reads ten sections instead of six: about
2.5x the tokens and 1.7x the time (CL-002: 162 s, 198k tokens, against 95 s,
139k). A figure the model works out in its head is still sent back once by the
answer check; on a long answer that re-write is the biggest single cost.

**Running out of time on a very long answer** (all transactions of Q3 2026, 240
rows): the model wrote an 18,439-token answer in 207 s, it was sent back for a
broken table, the history - now over the 50k budget because of that answer - was
compacted first (three map calls of 90-120 s), and the run hit 600 s and gave raw
tool results, throwing the written answer away. Three changes:

- an answer sent back for a re-write is kept (`rejected_answer`): a run that ends
  before the re-write delivers it, unverified, instead of raw results;
- no forced compaction while a re-write is pending (`rewrite_pending`);
- no re-write is asked for when it would not fit in the working time left
  (judged by how long writing the answer took; `no_time_to_rewrite` warning).

Run again: all 240 rows, verified, 446 s.

**Final live round** (expected figures worked out from the file):

| Question | Old prompts | Now |
|---|---|---|
| history of PF-01-01, Oct 2026 | 5 rows | 5 rows, every figure exact, 35 s |
| CL-001 transactions, Oct 2026 (19) | 19 rows, one row short a cell | 19 rows, aligned, verified, 57 s |
| all transactions, Oct 2026 (57) | 57 rows | 57 rows, net -3,06,249.42 exact |
| CL-002 history, Q3 2026 (80) | **no rows**, summaries only | all 80 rows, verified, 208 s |
| all transactions, Q3 2026 (240) | - | all 240 rows, verified, 446 s (asked for the first 100: the model listed every row) |
| summary of client CL-002 | 6 sections, 95 s | 9-10 sections, verified, 162-184 s |
| details of PF-02-01 | 12 sections | 12 sections |
| allocation % / holdings in loss | exact | exact |

**Tests:** 54/54 at this point.

---

## 19. The run log (2026-12-30)

Checked on live runs printed the way `test.py` prints them (`verbose=2` and its
DEBUG block): a single agent, a delegated run, and one cut by the clock.

| Seen in the log | Now |
|---|---|
| each step's `[llm ...]` line printed above its `step N` header - it was written inside the LLM call, before the header - so it read as part of the step before | the loop prints the header first, then the call (`_call_llm(announce=False)`); calls outside the loop (final, compaction) print as they happen |
| `[llm agent]` and `[llm text]` printed as `prompt ...` and the bare text: rich took the labels for style tags and dropped them; any `[...]` in data was at risk too | rich markup only for the two headers that use it (`Verbose.write(markup=)`, `Verbose.question` escapes the question) |
| `next_step` printed its thought three times (thought line, arguments, result) and `final_answer` printed the whole answer as escaped JSON twice before `test.py` printed it again | one line each: `-> next phase: work (2 task(s))`, `-> final_answer: 2,338 characters, 4 key value(s)`; a refused one prints the reason |
| sub-agents running in parallel printed `question:` and `step 1` again with nothing to tell them from the parent, and each printed its own summary line as if the run had ended | every sub-agent line starts with its task (`task-t1 | ...`); summaries read `finished: ...` |
| LLM call lines had no number to find them by in the debug list | `[llm call 3 | agent]`; a sub-agent's calls in the list read `task-t1: agent #2` (its own call 2) |
| `steps 4` over three listed steps: a step whose LLM call the clock cut was counted | `usage.iterations` counts steps that got a reply |
| result ids skipped numbers (`R2, R4, R6`): decisions were numbered with the tool results | tool results `R1, R2, ...`, decisions `D1, D2, ...` |
| `timing_ms={'llm': 38223.143699986394, ...}` | rounded to 0.1 ms |

The DEBUG block of `test.py` itself was right: per-call list, phases, tool
counts and the time sent to the LLM agreed with each other on every run. Its
labels were made plainer earlier (`steps`, `python_tool_runs`, `llm_decisions`,
`tools_requested`).

**Tests:** four more (58/58), on captured output: the order of headers and
calls, labels and brackets kept, decisions on one line, sub-agent prefixes and
the call list, ids without gaps, a cut step not counted.

---

## 20. Dates and long lists worked out by Python (2026-12-30)

Two things the prompts could not fix, because they asked the model to do what
it does badly.

### "The last N days": the `last_days` filter

The model was told today's date and a rule to count both ends, and still
answered "the last 30 days" of data ending 2026-10-29 with Oct 1 - 29 (29 days,
57 transactions) instead of Sep 30 - Oct 29 (165): 108 quarter-end
transactions sat on Sep 30.

`{"field": "<date field>", "op": "last_days", "value": N}` in any `where` of
`query_records`, `aggregate` (a metric's own `where` too) or `join_records`.
`resolve_relative_dates` turns it, once per call, into `>= start` and
`< the day after end`, so a timestamp on the last day counts:

- the window ends today (`ToolBox.today`, the UTC date the question arrived,
  the same day the model is told), or on the field's latest date when the data
  stops earlier; both ends included;
- a note says which dates were used, and that the data ends before today when
  it does;
- a field with no ISO dates, or a value that is not a whole number of days,
  fails with what to do.

It never reaches the per-row comparison (`compare_values` refuses it).
B11 (1.2) now says to use it instead of counting dates.

### Long lists: `final_answer.listing`

A listing of 240 transactions took the model 205 s to write (18,439 tokens),
and a re-write as long again; rows could come out a cell short. Cutting the
table after the model wrote it would have saved nothing. Now, for more than 20
records, the model passes

    "listing": {"result_ids": ["R2", "R3", "R4"], "fields": ["date", "event_type", "cash_amount"], "headers": [...]}

and writes `{{listing}}` where the table goes; `_render_listing` writes the rows
from the stored `query_records` results (the full copies, not the ones fitted for
the LLM):

- pages of one query in `offset` order (parallel pages get their ids in the
  order they finish), separate queries in the order given, repeated rows once;
- the total: one query paged counts once, separate queries add up;
- at most `max_listing_rows` (default 100) rows, then "Showing 100 of 240
  records. Narrow the request - one client, one month or one type - to see the
  rest."; the counts it writes count as sourced for the answer check;
- cells: numbers with thousands separators, `—` for nothing, `|` escaped;
- no `{{listing}}` in the text: the table goes at the end;
- an id that is not a `query_records` result, or a field no row has: the one
  retry, with note N11 saying which; with only that wrong, only `final_answer`
  is allowed.

The model still writes the summary and the analysis; up to 20 rows it writes
the table itself, as before.

**The prompt alone was not enough.** Live, with only the prompt and the
argument, the model never passed `listing`: for 80 rows it wrote them all
itself (as before), and for 240 it followed "do not write the rows" and sent
summaries only - no rows at all. So the answer check now names the list: when
the run fetched more than 20 records with `query_records` (pages of one query
counted together) and the answer's tables hold fewer than 20 rows and it has no
`listing`, the one retry carries note N12 - "You fetched 240 records (R3, R4;
fields: date, event_type, ...), but the answer shows almost none of them. If the
question asks to see these records, pass `listing` with those R ids ...; if the
answer does not need them, send it again unchanged." (`_unshown_records`,
warning `records_not_shown`). An answer that shows its rows, or a short list,
is left alone.

**Counting the records of a listing.** Live, the model listed three pages: one
from the dataset and two from a saved copy, each with slightly different
fields - and the note said "Showing 100 of 720" for 240 transactions. Now:

- a record is known by its id fields (`transaction_id`, `clientId`, `id`) and
  the listed fields, not by every field of its row (`_is_id_name`);
- pages are grouped by the records they read - dataset, path and `where`
  (`_record_source`) - so pages of one list count once whatever their offset or
  fields; groups whose records overlap (a saved copy) count once, at the larger
  total; groups over separate records (one query per portfolio) add up.

**A re-write is steered to `listing` (note N13).** For 80 rows the model wrote
the table itself; a figure it worked out in its head then cost a re-write, and
it copied all 80 rows out again (83 s). When a re-write is asked for anyway and
the answer writes more than 20 rows of a fetched list itself, the note says to
pass `listing` instead - the re-write is then the summary alone. It adds no
call: it only changes one that is happening.

**Live, `last_days`:** "how many transactions in the last 30 days" - the model
used the filter: 165 transactions, -2,01,734.88, 2026-09-30 to 2026-10-29, and
said the data ends before today. Exactly the expected figures; the two runs
before (prompt rule only) answered Oct 1 - 29, 57 transactions.

**Model-facing text:** the `listing` argument, a sentence and an example in the
`final_answer` description, `last_days` in the `where` operators, B2 rule 7
(2.6), B10 (1.3), B11 (1.2), note N11. Tool definitions 5,021 -> 5,359 tokens
against the start of the day.

**Tests:** eleven more (65/65).
