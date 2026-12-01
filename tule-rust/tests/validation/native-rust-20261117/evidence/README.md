# Validation evidence

`api/cache-*` and `harness/full-window-grok` are the final cache-enabled client checks. `api/cache-off.json` verifies the CLI disable switch. `ordinary-sdk-*` records default base64 embedding decoding; strict SDK checks request float embeddings because of SDK post-decoder typing. Serializer fixtures are explicitly model-free unit output.

The `diagnostics/original-one-call-test` folder preserves an earlier failed assertion: the client expected immediate text and did not save the follow-up call fields. The independent reference asked for another file call. The corrected client loop passed; see REPORT.md for the precise limits of that diagnosis. Reference timing fields are not a controlled benchmark.

Earlier core/default-budget build manifests identify separate development phases. `final-build-manifest.json` identifies the current source/binary, cache-enabled protocol checks and cache-off check. Model weights and binaries are not in this bundle.
