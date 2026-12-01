# Why the three-language run grew by 5m 53s

The Grok CLI completed in 891.96 s on the previous Tule build and 1,244.66 s with resident attention. Both runs passed the independent compiler and output validator. Across the two traces, average time per single-row forward fell by 5.2%, from 69.89 to 66.27 ms. The number of single-row forwards grew from 8,156 to 13,292. Per-run totals and input hashes

| Wall-time component | Earlier run | Later run | Change |
|---|---:|---:|---:|
| Single-row model forwards | 570.03 s | 880.84 s | +310.81 s |
| Multiple-row model forwards | 275.34 s | 288.75 s | +13.42 s |
| Remaining task wall time | 46.59 s | 75.06 s | +28.47 s |
| Whole CLI task | 891.96 s | 1,244.66 s | +352.70 s |

Forward times sum the exclusive host timers from the native server. Remaining wall time includes everything outside those timers. Overlapping worker HTTP latencies would double-count waits. The elapsed interval from the first language worker request to the last worker response grew from 315.47 s to 735.40 s and includes any overlapping parent activity. Time outside that interval shrank by 67.23 s.

## The first divergence

The only difference in the 13,675-token parent request was the last digit of the date Grok injected into the user message. The system message, tool definitions, working directory, task, seed (1234), temperature (0.6) and top-p (0.95) matched. We replayed the unchanged title request followed by each archived parent opening on the opposite binary. Both replays reported zero cached tokens for the opening.

| Rendered opening | Previous build | Resident build |
|---|---:|---:|
| November 25 | 1,630 tokens (archived) | 1,630 tokens (replay) |
| November 26 | 1,970 tokens (replay) | 1,970 tokens (archived) |

For each date, every streamed choice delta, tool name, argument and finish reason matched across builds after excluding generated tool-call IDs. The November 25 opening checked the toolchains. The November 26 opening also listed the working directory and announced a plan for subagents to write and verify each language. Across dates the generated streams shared the first 112 choice events. These tests isolate the cause of the first divergence. Later requests also contain different terminal output, generated files and worker replies, so the trace cannot assign an exact number of downstream seconds to the date alone. Opening and response hashes · Both crossover streams, commands and server traces

## Which turns grew

| Model caller | Earlier requests | Later requests | Earlier output tokens | Later output tokens | Change |
|---|---:|---:|---:|---:|---:|
| C++ worker | 3 | 9 | 823 | 3,788 | +2,965 |
| Rust worker | 3 | 5 | 685 | 1,858 | +1,173 |
| C worker | 3 | 5 | 1,050 | 2,101 | +1,051 |
| Parent | 10 | 9 | 5,450 | 5,398 | −52 |
| Titles | 4 | 4 | 148 | 147 | −1 |

Counts include responses with reported usage. Request 3 in each run produced the delegation instructions, visible in request 4. In the earlier run, all three workers were told to write their files and leave compilation and execution to the parent. In the later run, all three received build and verification instructions. The parent also performed verification. C++ needed a repair in both runs. The later C++ worker received two distinct compiler errors while constructing its rule array and made six more model calls than its earlier counterpart. Earlier requests · Later requests

The later run also peaked at 8.71 GiB server RSS versus 7.48 GiB previously. At task end Tule reported 8.31 GiB of retained prefix-cache data versus 7.05 GiB. The cache-growth and RSS observations are consistent with longer turns. They are different measurements taken at different times. Peak driver VRAM went from 22.47 to 22.44 GiB. [Full benchmark and memory definitions](../README.md)

## Comparing future runs

Use the archived opening for an engine comparison. The full CLI score measures tool choices, generated programs and their repairs as well as inference. A changed tool result can alter later model requests even after an identical opening. For these traces, running `python3 analyze.py EARLIER_RUN LATER_RUN --require-identical-opening` emits the caller and timing breakdown and exits with status 1 when the first parent request differs. [Trace analyzer](analyze.py)
