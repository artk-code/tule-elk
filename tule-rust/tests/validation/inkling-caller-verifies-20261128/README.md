# Parent verification at a worker's write boundary

The `caller-verifies` workflow applies to Grok's three-language, single-file workers. At a worker's next chat request after a file operation, the caller snapshots its assigned file and invokes the existing sandboxed compiler and exact-output validator. A passing revision gets a normal terminal assistant response identifying the path and SHA-256, with zero model tokens. A failed revision gets compiler diagnostics or the first differing output line in its tool result and retains access to its repair tools. The parent keeps responsibility for the complete deliverable, including any additional source-style criteria. The per-file validator checks compilation and output.

The caller selects the assigned file from the worker instruction, matches the result to its preceding tool-call ID, and checks the on-disk bytes against the write payload for a typed write. It validates an isolated copy and rereads the working file before issuing the receipt. Per-file locks allow independent siblings to run concurrently. Validation receipts are scoped to a single run and keyed by file and source digest. Retrying an identical revision reuses its receipt. Parent requests and ambiguous assignments continue through the engine.

The existing workspace launcher accepts `--workflow caller-verifies` with both Tule and Ollama. For Tule, run the following from the benchmark workspace with the GPU available and a fresh output directory. Workspace launcher revisions

```sh
python3 roadmap-runs/run_live_tule.py scheduling-runs/post-main/tuleelk OUTPUT --workflow caller-verifies
```

The equivalent caller integration supplies its work directory and the existing validator when setting up the fixture transport.

```python
from grok_three_fixture import capture_upstream
from verified_workers import VerifiedWorkers

capture_upstream(proxy, output, workers=VerifiedWorkers(work, output, validator.validate))
```

The historical C write closed immediately. The 99-entry handwritten rewrite failed on line 71, where it printed Fizz instead of 71. The corrected revision closed, and retrying the original revision reused its check. Each result was obtained with the actual compiler and the existing validator. Revision replay

## Live result

The completed Tule run took 558.08 s (9m 18s), generated 10,149 reported tokens, peaked at 35.05 GiB driver VRAM and 18.65 GiB whole-machine Linux RAM, and scored 19,561 GiB·s. All three saved sources matched their verified SHA-256 values at the independent final audit and all printed the exact 100-line answer. The three worker returns had normal stop events, used zero model tokens, and took 0.126–0.476 s each. The coordinator subsequently inspected the source hashes and repeated compilation on its own. Two setup pilots were stopped before qualification while fixing sentence-ending punctuation after an assigned path and wiring the parent instruction. The qualified run used the published caller policy from a fresh workspace. Timings, hashes and receipts

The previous Tule rewrite run took 28m 17s. Another successful Tule run took 7m 32s and the fastest of the two recorded successful stock Ollama comparisons took 6m 12s. The qualified run's wall × VRAM was 2.41× that stock score. Prompts and worker trajectories differed. The zero-token post-write returns measure what this policy removed directly. Earlier live measurements

## Coordinator receipt reuse

Once the parent receives every required worker handoff, the caller checks each artifact against its run-local receipt and sends the current sources to a separate, schema-constrained review. The reviewer can finish or return a correction for a named source. A failed verification requires a repair. The caller translates a correction into an ordinary edit against the exact reviewed text, then checks the resulting revision. It checks freshness again before delivering the decision. If a source changed during review, the caller requests a fresh read. New user instructions, missing receipts or unexpected workspace files leave the ordinary workflow available.

On the recorded parent handoff, the previous coordinator took six turns over 107.37 seconds and generated 1,555 tokens. It generated expected output, compiled each language again and removed scratch files. Replaying the same handoff and three source revisions through the updated caller with a cold Tule server took 13.63 seconds and 94 output tokens. The three worker validators ran once each. The coordinator issued zero compiler or shell calls and its streamed response finished normally. This measures the post-handoff stage only. Replay results

The shared policy depends on an explicit list of required deliverables, caller-issued handoffs and a callback that provides current verification evidence. For another workflow, the identity of a check must cover its dependencies, settings, verifier and toolchain as well as artifact contents. These single-file checks use a fixed toolchain and validator for one run. The structured review is buffered until its decision is available. The independent benchmark audit still verifies the final saved revisions.
