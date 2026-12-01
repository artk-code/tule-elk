# Optional outbound AWS SigV4

Build with `cargo build --release --locked --features aws-sigv4`. The ordinary local inference path
does not require AWS credentials or these optional dependencies.

`tuleelk::sigv4::sign_request(method, url, headers, body, region, service).await`
returns the final HTTP headers. Send the exact method, URL and body bytes passed
to the signer. Serialize JSON once, then sign and transmit that byte buffer.
The result includes authentication material: do not log or print it. Errors
deliberately contain no credentials, request bodies, or signing headers.

The signer requires HTTPS, an absolute URL without userinfo or fragments, valid
HTTP headers, and lowercase region/service identifiers. A supplied Host header
must equal the URL authority. Remove any existing Authorization, X-Amz-Date and
X-Amz-Security-Token headers before signing. The caller must choose the endpoint
and signing service deliberately; this module does not validate arbitrary
endpoint ownership or permit redirects to change a signed request.

Credentials come from the AWS SDK default provider chain. The convenience
function retains one configured provider and resolves credentials on each
attempt. `AwsSigner::with_provider` allows an application to inject its own
provider/cache or select a profile. Credential expiry and refresh remain provider
responsibilities. Do not turn temporary credentials into a permanent static
snapshot. Set `AWS_PROFILE` before startup when choosing a named default-chain
profile. No credential files are read by unit tests; test credentials are the
public AWS signing fixtures.

Sign every retry immediately before sending it, with current credentials/time.
The JSON request body of an SSE operation is still a fixed byte buffer; streaming
the response does not require unsigned payloads or request chunk signatures.
This module uses signed payload bytes rather than `UNSIGNED-PAYLOAD`.

## Explicit outbound command

```sh
target/release/tuleelk aws-request \
  --url https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/chat/completions \
  --aws-region us-east-1 --aws-service bedrock \
  --body-file request.json
```

The CLI defaults to `POST`; use `--method` for another HTTP method. It normalizes
the URL once, reads at most 16 MiB of body bytes, signs the normalized URL and
those bytes, and sends the same request. Response chunks are copied to stdout.
HTTP failures return a nonzero exit status after the response body is emitted.

The transport disables redirects and automatic retries. A new explicit attempt
obtains fresh signing instructions. Transport errors remove the URL before they
are printed, and signing headers are never printed by the command. The caller
still chooses the target endpoint and service; the command is not a Bedrock
schema converter or an automatic fallback for local inference.

This module implements outbound authentication only. It does not validate IAM
permissions for clients connecting to Tule Elk, add local bearer authentication,
or make an inbound endpoint AWS IAM-compatible. AWS-managed IAM authorization
must be provided by an appropriate authenticated ingress if that is required.

## Bedrock endpoints

| Surface | Endpoint/path | Signing service |
| --- | --- | --- |
| Runtime OpenAI chat | `https://bedrock-runtime.REGION.amazonaws.com/openai/v1/chat/completions` | `bedrock` |
| Mantle OpenAI chat | `https://bedrock-mantle.REGION.api.aws/v1/chat/completions`, or `/openai/v1/chat/completions` according to the model card | `bedrock-mantle` |
| Native Converse/ConverseStream | Bedrock runtime SDK operations; different request/stream schema | SDK handles signing |

The signer is not a schema adapter. Native Bedrock Converse and OpenAI chat
requests cannot be interchanged by changing a URL. Runtime does not expose
OpenAI `GET /models`; discover models through Bedrock operations. API support and
route prefixes vary by model and endpoint.

## Build and verification

The optional direct dependencies are pinned to `aws-config 1.8.18`,
`aws-credential-types 1.2.14`, and `aws-sigv4 1.4.5`, whose declared minimum Rust
version is 1.91.1. Commit the lockfile and resolve transitive updates using Cargo's
`incompatible-rust-versions = "fallback"` policy for the project's Rust 1.93
baseline. Newer AWS crate releases may require a newer compiler.

Run `cargo test --all-targets --features aws-sigv4`. Unit tests use fixed
public example credentials and a fixed timestamp. They cover the official
get-vanilla expected signature, canonical query ordering with duplicate values,
body-byte changes, encoded path distinctions, region, session-token binding, and
input rejection. No AWS access is needed. Unit tests do not prove live IAM
permissions, SSO session refresh or Bedrock endpoint/model availability; those
need separately configured integration tests.

The ordinary inference/API smoke tests remain local. No test result here should
be described as a successful real AWS invocation unless a separate live test was
explicitly configured and recorded.

## Sources

- [AWS Rust signing API](https://docs.rs/aws-sigv4/latest/aws_sigv4/http_request/index.html)
- [Rust credential providers](https://docs.aws.amazon.com/sdk-for-rust/latest/dg/credproviders.html)
- [Bedrock Chat Completions routes](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-chat-completions.html)
- [Bedrock endpoint signing services](https://github.com/openai/openai-python/blob/main/bedrock.md)
- [Native Converse schema](https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html)
- [IAM authorization at API Gateway](https://docs.aws.amazon.com/apigateway/latest/developerguide/http-api-access-control-iam.html)
- [Official fixture context](https://raw.githubusercontent.com/smithy-lang/smithy-rs/main/aws/rust-runtime/aws-sigv4/aws-signing-test-suite/v4/get-vanilla/context.json)
- [Official fixture signature](https://raw.githubusercontent.com/smithy-lang/smithy-rs/main/aws/rust-runtime/aws-sigv4/aws-signing-test-suite/v4/get-vanilla/header-signature.txt)
