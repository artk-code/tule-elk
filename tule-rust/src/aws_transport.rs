//! Explicit outbound transport; never substitutes for local model execution.
use std::{
    io::{self, Read},
    path::Path,
    time::Duration,
};

fn bounded_body(reader: impl Read) -> io::Result<Vec<u8>> {
    const LIMIT: u64 = 16 * 1024 * 1024;
    let mut body = Vec::new();
    reader.take(LIMIT + 1).read_to_end(&mut body)?;
    if body.len() as u64 > LIMIT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Request body exceeds 16 MiB",
        ));
    }
    Ok(body)
}

pub async fn request(
    url: &str,
    method: &str,
    body_file: Option<&Path>,
    region: &str,
    service: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    // Normalize once before signing. The transport sends that exact URL and body.
    let url = reqwest::Url::parse(url)?;
    let method = reqwest::Method::from_bytes(method.as_bytes())?;
    let body = if let Some(path) = body_file {
        bounded_body(std::fs::File::open(path)?)?
    } else {
        Vec::new()
    };
    let headers = vec![("content-type".into(), "application/json".into())];
    let signed = crate::sigv4::sign_request(
        method.as_str(),
        url.as_str(),
        &headers,
        &body,
        region,
        service,
    )
    .await?;
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(3600))
        .build()?;
    let mut request = client.request(method, url).body(body);
    for (name, value) in signed {
        request = request.header(name, value);
    }
    let mut response = request.send().await.map_err(|error| error.without_url())?;
    let status = response.status();
    use std::io::Write;
    let mut stdout = io::stdout();
    while let Some(bytes) = response
        .chunk()
        .await
        .map_err(|error| error.without_url())?
    {
        stdout.write_all(&bytes)?;
        stdout.flush()?;
    }
    if !status.is_success() {
        return Err(io::Error::other(format!("AWS endpoint returned HTTP {status}")).into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn oversized_body_is_rejected_even_without_a_reliable_file_size() {
        assert!(bounded_body(io::repeat(1).take(16 * 1024 * 1024 + 1)).is_err());
        assert_eq!(
            bounded_body(io::Cursor::new(b"{}".to_vec())).unwrap(),
            b"{}"
        );
    }
}
