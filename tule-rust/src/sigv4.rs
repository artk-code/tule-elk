//! Optional outbound AWS request signing. This does not authorize inbound clients.

use aws_credential_types::{
    provider::{ProvideCredentials, SharedCredentialsProvider},
    Credentials,
};
use aws_sigv4::{
    http_request::{sign, SignableBody, SignableRequest, SigningSettings},
    sign::v4,
};
use http::{HeaderName, HeaderValue, Method, Request, Uri};
use std::{fmt, time::SystemTime};
use tokio::sync::OnceCell;

/// Error text deliberately excludes credential and signed-header details.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SigningError(&'static str);

impl fmt::Display for SigningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for SigningError {}

/// Reusable default-chain provider. Resolve credentials anew for every attempt.
/// Do not replace this with a permanent snapshot of one temporary credential.
pub struct AwsSigner {
    provider: SharedCredentialsProvider,
}

impl AwsSigner {
    pub async fn from_default_chain() -> Result<Self, SigningError> {
        let config = aws_config::defaults(aws_config::BehaviorVersion::latest())
            .load()
            .await;
        let provider = config
            .credentials_provider()
            .ok_or(SigningError("AWS credential provider unavailable"))?;
        Ok(Self { provider })
    }

    /// Inject a provider for profile selection or an application-owned cache.
    pub fn with_provider(provider: SharedCredentialsProvider) -> Self {
        Self { provider }
    }

    pub async fn sign_request(
        &self,
        method: &str,
        url: &str,
        headers: &[(String, String)],
        body: &[u8],
        region: &str,
        service: &str,
    ) -> Result<Vec<(String, String)>, SigningError> {
        validate_target(method, url, headers, region, service)?;
        let credentials = self
            .provider
            .provide_credentials()
            .await
            .map_err(|_| SigningError("AWS credentials unavailable or expired"))?;
        sign_with_credentials(
            method,
            url,
            headers,
            body,
            region,
            service,
            &credentials,
            SystemTime::now(),
        )
    }
}

static DEFAULT_SIGNER: OnceCell<AwsSigner> = OnceCell::const_new();

/// Return final request headers, including sensitive Authorization/session data.
/// Send the same URL, method and body bytes; never log this return value.
pub async fn sign_request(
    method: &str,
    url: &str,
    headers: &[(String, String)],
    body: &[u8],
    region: &str,
    service: &str,
) -> Result<Vec<(String, String)>, SigningError> {
    // Reject malformed inputs before initializing any credential machinery.
    validate_target(method, url, headers, region, service)?;
    DEFAULT_SIGNER
        .get_or_try_init(AwsSigner::from_default_chain)
        .await?
        .sign_request(method, url, headers, body, region, service)
        .await
}

fn validate_target(
    method: &str,
    url: &str,
    headers: &[(String, String)],
    region: &str,
    service: &str,
) -> Result<Uri, SigningError> {
    if region.is_empty()
        || service.is_empty()
        || ![region, service].iter().all(|s| {
            s.bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
        })
    {
        return Err(SigningError(
            "AWS region and service must be lowercase identifiers",
        ));
    }
    Method::from_bytes(method.as_bytes()).map_err(|_| SigningError("Invalid HTTP method"))?;
    let uri: Uri = url
        .parse()
        .map_err(|_| SigningError("Invalid signing URL"))?;
    if uri.scheme_str() != Some("https")
        || uri.authority().is_none()
        || url.contains('#')
        || uri.authority().is_some_and(|a| a.as_str().contains('@'))
    {
        return Err(SigningError(
            "Signing requires an absolute HTTPS URL without userinfo or fragment",
        ));
    }
    for (name, value) in headers {
        let name = HeaderName::from_bytes(name.as_bytes())
            .map_err(|_| SigningError("Invalid HTTP header name"))?;
        HeaderValue::from_str(value).map_err(|_| SigningError("Invalid HTTP header value"))?;
        if matches!(
            name.as_str(),
            "authorization" | "x-amz-date" | "x-amz-security-token"
        ) {
            return Err(SigningError(
                "Remove existing authentication headers before signing",
            ));
        }
        if name == http::header::HOST && value != uri.authority().unwrap().as_str() {
            return Err(SigningError("Host header differs from signing URL"));
        }
    }
    Ok(uri)
}

fn sign_with_credentials(
    method: &str,
    url: &str,
    headers: &[(String, String)],
    body: &[u8],
    region: &str,
    service: &str,
    credentials: &Credentials,
    now: SystemTime,
) -> Result<Vec<(String, String)>, SigningError> {
    let uri = validate_target(method, url, headers, region, service)?;
    let mut request = Request::builder()
        .method(method)
        .uri(uri)
        .body(body)
        .map_err(|_| SigningError("Invalid signing request"))?;
    for (name, value) in headers {
        request.headers_mut().append(
            HeaderName::from_bytes(name.as_bytes()).unwrap(),
            HeaderValue::from_str(value).unwrap(),
        );
    }
    let identity = credentials.clone().into();
    let params = v4::SigningParams::builder()
        .identity(&identity)
        .region(region)
        .name(service)
        .time(now)
        .settings(SigningSettings::default())
        .build()
        .map_err(|_| SigningError("Invalid AWS signing parameters"))?
        .into();
    let signable = SignableRequest::new(
        method,
        url,
        headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
        SignableBody::Bytes(body),
    )
    .map_err(|_| SigningError("Invalid signable request"))?;
    let (instructions, _) = sign(signable, &params)
        .map_err(|_| SigningError("AWS request signing failed"))?
        .into_parts();
    instructions.apply_to_request_http1x(&mut request);
    request
        .headers()
        .iter()
        .map(|(k, v)| {
            Ok((
                k.to_string(),
                v.to_str()
                    .map_err(|_| SigningError("Non-text signing header"))?
                    .to_owned(),
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, UNIX_EPOCH};

    fn credentials(token: Option<&str>) -> Credentials {
        Credentials::new(
            "AKIDEXAMPLE",
            "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
            token.map(str::to_owned),
            None,
            "public-aws-test-vector",
        )
    }
    fn date() -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(1440938160)
    }
    fn header(headers: &[(String, String)], name: &str) -> String {
        headers.iter().find(|(k, _)| k == name).unwrap().1.clone()
    }
    fn signed(url: &str, body: &[u8], region: &str, token: Option<&str>) -> Vec<(String, String)> {
        sign_with_credentials(
            "GET",
            url,
            &[],
            body,
            region,
            "service",
            &credentials(token),
            date(),
        )
        .unwrap()
    }

    #[test]
    fn official_get_vanilla_vector() {
        let result = signed("https://example.amazonaws.com/", &[], "us-east-1", None);
        assert_eq!(header(&result, "x-amz-date"), "20150830T123600Z");
        assert_eq!(header(&result, "authorization"), concat!(
            "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, ",
            "SignedHeaders=host;x-amz-date, Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"));
    }

    #[test]
    fn query_order_is_canonical_but_duplicate_values_are_preserved() {
        let a = signed(
            "https://example.amazonaws.com/?z=2&a=1&a=3",
            &[],
            "us-east-1",
            None,
        );
        let b = signed(
            "https://example.amazonaws.com/?a=3&z=2&a=1",
            &[],
            "us-east-1",
            None,
        );
        let c = signed(
            "https://example.amazonaws.com/?a=1&z=2",
            &[],
            "us-east-1",
            None,
        );
        assert_eq!(header(&a, "authorization"), header(&b, "authorization"));
        assert_ne!(header(&a, "authorization"), header(&c, "authorization"));
    }

    #[test]
    fn body_region_path_and_session_token_are_bound_to_signature() {
        let original = signed(
            "https://example.amazonaws.com/a%2Fb",
            b"{}",
            "us-east-1",
            None,
        );
        for changed in [
            signed(
                "https://example.amazonaws.com/a%2Fb",
                b"{ }",
                "us-east-1",
                None,
            ),
            signed(
                "https://example.amazonaws.com/a%2Fb",
                b"{}",
                "us-west-2",
                None,
            ),
            signed(
                "https://example.amazonaws.com/a/b",
                b"{}",
                "us-east-1",
                None,
            ),
            signed(
                "https://example.amazonaws.com/a%2Fb",
                b"{}",
                "us-east-1",
                Some("temporary-token"),
            ),
        ] {
            assert_ne!(
                header(&original, "authorization"),
                header(&changed, "authorization")
            );
        }
        let temporary = signed(
            "https://example.amazonaws.com/",
            &[],
            "us-east-1",
            Some("temporary-token"),
        );
        assert_eq!(
            header(&temporary, "x-amz-security-token"),
            "temporary-token"
        );
        assert!(header(&temporary, "authorization").contains("x-amz-security-token"));
        let different_service = sign_with_credentials(
            "GET",
            "https://example.amazonaws.com/a%2Fb",
            &[],
            b"{}",
            "us-east-1",
            "bedrock",
            &credentials(None),
            date(),
        )
        .unwrap();
        assert_ne!(
            header(&original, "authorization"),
            header(&different_service, "authorization")
        );
    }

    #[test]
    fn malformed_targets_and_stale_auth_headers_are_rejected() {
        for url in [
            "http://localhost/x",
            "https://user:password@example.com/x",
            "https://example.com/x#fragment",
        ] {
            assert!(validate_target("POST", url, &[], "us-east-1", "bedrock").is_err());
        }
        assert!(
            validate_target("POST", "https://example.com", &[], "us-east-1\n", "bedrock").is_err()
        );
        assert!(validate_target(
            "POST",
            "https://example.com",
            &[("Host".into(), "other.com".into())],
            "us-east-1",
            "bedrock"
        )
        .is_err());
        assert!(validate_target(
            "POST",
            "https://example.com",
            &[("Authorization".into(), "secret".into())],
            "us-east-1",
            "bedrock"
        )
        .is_err());
    }

    #[tokio::test]
    async fn injected_provider_is_resolved_for_each_attempt() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        #[derive(Debug)]
        struct Rotating(AtomicUsize);
        impl ProvideCredentials for Rotating {
            fn provide_credentials<'a>(
                &'a self,
            ) -> aws_credential_types::provider::future::ProvideCredentials<'a>
            where
                Self: 'a,
            {
                let token = format!("test-token-{}", self.0.fetch_add(1, Ordering::SeqCst));
                aws_credential_types::provider::future::ProvideCredentials::new(async move {
                    Ok(credentials(Some(&token)))
                })
            }
        }
        let signer = AwsSigner::with_provider(SharedCredentialsProvider::new(Rotating(
            AtomicUsize::new(0),
        )));
        let a = signer
            .sign_request(
                "POST",
                "https://example.amazonaws.com/",
                &[],
                b"{}",
                "us-east-1",
                "bedrock",
            )
            .await
            .unwrap();
        let b = signer
            .sign_request(
                "POST",
                "https://example.amazonaws.com/",
                &[],
                b"{}",
                "us-east-1",
                "bedrock",
            )
            .await
            .unwrap();
        assert_eq!(header(&a, "x-amz-security-token"), "test-token-0");
        assert_eq!(header(&b, "x-amz-security-token"), "test-token-1");
        assert_ne!(header(&a, "authorization"), header(&b, "authorization"));
    }

    #[tokio::test]
    async fn invalid_public_request_does_not_resolve_default_credentials() {
        let error = sign_request(
            "POST",
            "http://localhost/",
            &[],
            &[],
            "us-east-1",
            "bedrock",
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("HTTPS"));
    }
}
