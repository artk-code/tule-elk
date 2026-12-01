# Secondary cache replay

This five-request fixture replays the captured 13,697-token parent and two overlapping 10,358/10,360-token worker prompts. It revisits worker A and the parent. Each cold-process run uses identical request bodies, greedy seed 42, four generated tokens, a 32,768-token context and a 1,024-token prefill batch. The trace-only allocator trim runs after the workload. Peak and wall measurements below end at the drained checkpoint. Linux and driver measurements overlap on this APU.

| Mode | Wall s | Peak RSS GiB | Peak anonymous GiB | Peak Linux GiB | Peak driver GiB | All payload and output hashes matched |
| --- | --- | --- | --- | --- | --- | --- |
| control | 60.71 | 5.181 | 5.112 | 15.067 | 19.582 | True |
| cap1024 | 102.00 | 6.870 | 6.801 | 16.876 | 19.072 | True |
| trace-control | 60.61 | 5.168 | 5.100 | 15.059 | 19.645 | True |
| trace1024 | 101.27 | 6.898 | 6.830 | 16.824 | 19.072 | True |
| trace2048 | 60.49 | 5.179 | 5.111 | 15.110 | 19.582 | True |
| trace12288 | 60.50 | 5.180 | 5.112 | 15.114 | 19.582 | True |

## Idle charges at drain

| Mode | Entries | Protected primary host GiB | Secondary host GiB | Device KV GiB | Host-cap removals |
| --- | --- | --- | --- | --- | --- |
| control | 3 | 2.894 | 1.783 | 2.341 | 0 |
| cap1024 | 1 | 2.894 | 0.000 | 0.812 | 6 |
| trace-control | 3 | 2.894 | 1.783 | 2.341 | 0 |
| trace1024 | 1 | 2.894 | 0.000 | 0.812 | 6 |
| trace2048 | 3 | 2.894 | 1.783 | 2.341 | 0 |
| trace12288 | 3 | 2.894 | 1.783 | 2.341 | 0 |

## Raw prompt replay

| Mode | Request | Prompt tokens | Reused tokens | Wall s |
| --- | --- | --- | --- | --- |
| control | parent | 13697 | 0 | 36.22 |
| control | sibling_A | 10358 | 2253 | 23.08 |
| control | sibling_B | 10360 | 10151 | 23.32 |
| control | return_A | 10358 | 10357 | 0.84 |
| control | return_parent | 13697 | 13696 | 0.26 |
| cap1024 | parent | 13697 | 0 | 35.99 |
| cap1024 | sibling_A | 10358 | 2253 | 25.04 |
| cap1024 | sibling_B | 10360 | 2253 | 43.95 |
| cap1024 | return_A | 10358 | 2253 | 21.77 |
| cap1024 | return_parent | 13697 | 13696 | 0.25 |
| trace-control | parent | 13697 | 0 | 36.22 |
| trace-control | sibling_A | 10358 | 2253 | 23.02 |
| trace-control | sibling_B | 10360 | 10151 | 23.26 |
| trace-control | return_A | 10358 | 10357 | 0.82 |
| trace-control | return_parent | 13697 | 13696 | 0.26 |
| trace1024 | parent | 13697 | 0 | 36.05 |
| trace1024 | sibling_A | 10358 | 2253 | 24.76 |
| trace1024 | sibling_B | 10360 | 2253 | 43.56 |
| trace1024 | return_A | 10358 | 2253 | 21.38 |
| trace1024 | return_parent | 13697 | 13696 | 0.25 |
| trace2048 | parent | 13697 | 0 | 36.36 |
| trace2048 | sibling_A | 10358 | 2253 | 22.73 |
| trace2048 | sibling_B | 10360 | 10151 | 22.98 |
| trace2048 | return_A | 10358 | 10357 | 0.83 |
| trace2048 | return_parent | 13697 | 13696 | 0.27 |
| trace12288 | parent | 13697 | 0 | 36.19 |
| trace12288 | sibling_A | 10358 | 2253 | 22.91 |
| trace12288 | sibling_B | 10360 | 10151 | 23.15 |
| trace12288 | return_A | 10358 | 10357 | 0.82 |
| trace12288 | return_parent | 13697 | 13696 | 0.27 |

## Cache events

| Mode | Action/reason/victim origin | Count |
| --- | --- | --- |
| trace-control | replace:strict_prefix:published_prompt | 5 |
| trace1024 | replace:strict_prefix:published_prompt | 2 |
| trace1024 | drop_history:host_cap:published_prompt | 3 |
| trace1024 | drop_history:host_cap:request_complete | 3 |
| trace2048 | replace:strict_prefix:published_prompt | 5 |
| trace12288 | replace:strict_prefix:published_prompt | 5 |

## Lookup ownership

| Mode | Request | Prompt | Longest idle LCP | Longest checked-out LCP | Selected source length | Reused tokens |
| --- | --- | --- | --- | --- | --- | --- |
| trace-control | 1 | 13697 | 0 | 0 | None | 0 |
| trace-control | 2 | 10358 | 2253 | 0 | 13700 | 2253 |
| trace-control | 3 | 10360 | 10151 | 10151 | 10357 | 10151 |
| trace-control | 4 | 10358 | 10358 | 0 | 10361 | 10357 |
| trace-control | 5 | 13697 | 13697 | 0 | 13700 | 13696 |
| trace1024 | 1 | 13697 | 0 | 0 | None | 0 |
| trace1024 | 2 | 10358 | 2253 | 0 | 13700 | 2253 |
| trace1024 | 3 | 10360 | 2253 | 10151 | 13700 | 2253 |
| trace1024 | 4 | 10358 | 2253 | 0 | 13700 | 2253 |
| trace1024 | 5 | 13697 | 13697 | 0 | 13700 | 13696 |
| trace2048 | 1 | 13697 | 0 | 0 | None | 0 |
| trace2048 | 2 | 10358 | 2253 | 0 | 13700 | 2253 |
| trace2048 | 3 | 10360 | 10151 | 10151 | 10357 | 10151 |
| trace2048 | 4 | 10358 | 10358 | 0 | 10361 | 10357 |
| trace2048 | 5 | 13697 | 13697 | 0 | 13700 | 13696 |
| trace12288 | 1 | 13697 | 0 | 0 | None | 0 |
| trace12288 | 2 | 10358 | 2253 | 0 | 13700 | 2253 |
| trace12288 | 3 | 10360 | 10151 | 10151 | 10357 | 10151 |
| trace12288 | 4 | 10358 | 10358 | 0 | 10361 | 10357 |
| trace12288 | 5 | 13697 | 13697 | 0 | 13700 | 13696 |

## Allocator release after requests

| Mode | Checkpoint | RSS GiB | Anonymous GiB | arena GiB | mmap GiB | in_use GiB | free GiB | top GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| trace-control | drained | 5.168 | 5.100 | 5.049 | 0.049 | 4.798 | 0.251 | 0.000 |
| trace-control | after_diagnostic_trim | 4.992 | 4.924 | 5.049 | 0.049 | 4.798 | 0.251 | 0.000 |
| trace1024 | drained | 6.872 | 6.804 | 6.752 | 0.049 | 3.008 | 3.745 | 0.007 |
| trace1024 | after_diagnostic_trim | 3.217 | 3.149 | 6.745 | 0.049 | 3.008 | 3.738 | 0.000 |
| trace2048 | drained | 5.179 | 5.112 | 5.060 | 0.049 | 4.798 | 0.262 | 0.000 |
| trace2048 | after_diagnostic_trim | 5.001 | 4.934 | 5.060 | 0.049 | 4.798 | 0.262 | 0.000 |
| trace12288 | drained | 5.181 | 5.113 | 5.062 | 0.049 | 4.798 | 0.264 | 0.000 |
| trace12288 | after_diagnostic_trim | 4.994 | 4.927 | 5.062 | 0.049 | 4.798 | 0.264 | 0.000 |

## Reproduction

The release executable uses commit `ec6b604`. The trace executable adds commit `83d0644`. SHA-256 values are in `binary.sha256` and `trace.sha256`. Scripts `queue-trace.sh` and `queue-12.sh` acquire the shared hardware lock through `replay.py`. `result.json` contains the exact input/output hashes for every exchange. `cache-ledger.json` contains every classified eviction or replacement in request order.

## Observed victim and replay paths

- Request 2 lost published_prompt at 10,357 tokens. The longest history (13,700 tokens) was protected. 1,853,920,468 host bytes and 0 device bytes were charged to secondaries just before eviction. The victim occupied idle index 1.
- Request 2 lost request_complete at 10,361 tokens. The longest history (13,700 tokens) was protected. 1,856,156,064 host bytes and 754,810,880 device bytes were charged to secondaries just before eviction. The victim occupied idle index 1.
- Request 3 lost published_prompt at 10,359 tokens. The longest history (13,700 tokens) was protected. 1,854,313,692 host bytes and 0 device bytes were charged to secondaries just before eviction. The victim occupied idle index 1.
- Request 3 lost request_complete at 10,363 tokens. The longest history (13,700 tokens) was protected. 1,856,156,064 host bytes and 754,810,880 device bytes were charged to secondaries just before eviction. The victim occupied idle index 1.
- Request 4 lost published_prompt at 10,357 tokens. The longest history (13,700 tokens) was protected. 1,853,920,468 host bytes and 0 device bytes were charged to secondaries just before eviction. The victim occupied idle index 1.
- Request 4 lost request_complete at 10,361 tokens. The longest history (13,700 tokens) was protected. 1,856,156,064 host bytes and 754,810,880 device bytes were charged to secondaries just before eviction. The victim occupied idle index 1.

Request 3 replayed 7,898 extra tokens under 1 GiB. The longest checked-out prefix matched 10,151 tokens under that limit. The best idle entry matched 2,253 and furnished 2,253.
Request 4 replayed 8,104 extra tokens under 1 GiB. The longest checked-out prefix matched 0 tokens under that limit. The best idle entry matched 2,253 and furnished 2,253.

No named slots were present, and every cache in this fixture stayed below the 16-entry limit. Fully matching prompts reserve one final input token for fresh logits, so a 10,358-token identical return reuses 10,357. The primary is measured separately from the secondary cap. This narrow replay reaches only about 1.78 GiB of unique retained secondary host state. The independent combined secondary limit in this build remains 4 GiB, including device mirrors, even with the host-only limit set to 12 GiB. The limit does not preallocate memory.

At every retained transition in the 2 GiB trace, unique secondary host storage peaked at 1,914,357,976 bytes. For this exact sequence, an integer MiB cap of 1826 MiB covers the high-water mark. Including secondary device mirrors raised the highest combined charge to 3.312 GiB. Worker A's initial 10,357-token snapshot alone added 1.727 GiB above the parent.

Archived scripts, checksums, request hashes and cache ledgers
