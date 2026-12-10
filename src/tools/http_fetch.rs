//! The built-in `http_fetch` tool: one https GET behind the SSRF guard.
//!
//! FR-402 and PRD §6.4 require the fetch to block private, link-local and
//! metadata destinations, cap redirects, cap the response size and time out.
//! The guard is enforced here, in this order, before any socket is opened:
//!
//! 1. the URL is parsed;
//! 2. the host name is checked against the blocked names, then resolved and
//!    **every** resolved address is classified — a host with one public and one
//!    private address is blocked;
//! 3. only then is the scheme checked, so `http://169.254.169.254/` reports the
//!    blocked address and not the scheme;
//! 4. redirects are followed by hand, at most [`MAX_REDIRECTS`], and every
//!    `Location` goes back through steps 1–3 before the next request.
//!
//! The resolved addresses are pinned on the client, so the address that was
//! classified is the address that is connected to; a second DNS answer cannot
//! swap a public address for a private one between the check and the socket.
//!
//! `allow_private` exists only for this file's own tests, which need a listener
//! on `127.0.0.1` speaking plain http. It relaxes loopback and private
//! addresses and the http scheme; link-local, metadata and every other blocked
//! class stay blocked, so a test cannot reach a metadata endpoint either. The
//! tool's `run` always passes `false`, and there is no environment variable or
//! configuration key that turns the guard off.

use std::fmt;
use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
use std::time::Duration;

use reqwest::Url;
use reqwest::blocking::{Client, Response};
use reqwest::header::{CONTENT_TYPE, LOCATION};
use reqwest::redirect::Policy;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::context::ExecutionContext;
use crate::tool::{Tool, ToolError, tool_definition};

/// Redirects followed before the fetch gives up. Five hops is the common cap
/// and enough for ordinary short-link chains.
const MAX_REDIRECTS: usize = 5;

/// Response body cap: 1 MiB. The proof line counts whatever was read, so a
/// larger body is a typed error rather than a truncated one.
const MAX_BODY_BYTES: usize = 1024 * 1024;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const READ_CHUNK: usize = 8 * 1024;
const DEFAULT_CONTENT_TYPE: &str = "application/octet-stream";

/// Blocked by name, before resolution, so a name that fails to resolve still
/// reports the block rather than a DNS error.
const BLOCKED_HOSTS: [&str; 2] = ["metadata.google.internal", "metadata.goog"];

#[derive(Deserialize, JsonSchema)]
pub struct HttpFetchArgs {
    pub url: String,
}

pub struct HttpFetch;

impl Tool for HttpFetch {
    fn name(&self) -> &str {
        "http_fetch"
    }

    fn description(&self) -> &str {
        "Fetch an https URL and report its status, content type and size"
    }

    fn definition(&self) -> Value {
        tool_definition::<HttpFetchArgs>(self.name(), self.description())
    }

    fn run(&self, _ctx: &ExecutionContext, args: &Value) -> Result<String, ToolError> {
        let HttpFetchArgs { url } =
            serde_json::from_value(args.clone()).map_err(|error| ToolError::InvalidArguments {
                message: error.to_string(),
            })?;

        fetch(&url, false).map(|outcome| outcome.to_string())
    }
}

/// The three values the tool prints: `<status> <content-type> <bytes> bytes`.
#[derive(Debug, PartialEq, Eq)]
struct FetchOutcome {
    status: u16,
    content_type: String,
    bytes: usize,
}

impl fmt::Display for FetchOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {} {} bytes",
            self.status, self.content_type, self.bytes
        )
    }
}

/// A URL that has passed the guard, together with the addresses that were
/// classified and must be the addresses connected to.
#[derive(Debug)]
struct Target {
    url: Url,
    /// The host with brackets stripped, so an IPv6 literal parses as an address.
    host: String,
    addresses: Vec<SocketAddr>,
}

enum Hop {
    Redirect(String),
    Done(FetchOutcome),
}

/// The transport. `allow_private` is `true` only from this module's tests.
fn fetch(url: &str, allow_private: bool) -> Result<FetchOutcome, ToolError> {
    fetch_with(url, allow_private, REQUEST_TIMEOUT)
}

/// The redirect loop: validate, send once, and re-validate every `Location`.
fn fetch_with(
    url: &str,
    allow_private: bool,
    timeout: Duration,
) -> Result<FetchOutcome, ToolError> {
    let mut current = url.to_owned();
    let mut redirects = 0;

    loop {
        let target = check_url(&current, allow_private)?;

        match request(&target, timeout)? {
            Hop::Done(outcome) => return Ok(outcome),
            Hop::Redirect(location) => {
                if redirects == MAX_REDIRECTS {
                    return Err(ToolError::Evaluation {
                        message: format!("too many redirects (max {MAX_REDIRECTS})"),
                    });
                }

                redirects += 1;
                current = target
                    .url
                    .join(&location)
                    .map_err(|error| ToolError::Evaluation {
                        message: format!("invalid redirect location: {error}"),
                    })?
                    .to_string();
            }
        }
    }
}

/// Parses, blocks the host name, resolves and classifies every address, then
/// checks the scheme. The order is the task's: a blocked address is reported
/// before a disallowed scheme.
fn check_url(input: &str, allow_private: bool) -> Result<Target, ToolError> {
    let url = Url::parse(input).map_err(|error| ToolError::Evaluation {
        message: format!("invalid url: {error}"),
    })?;

    let host = url
        .host_str()
        .ok_or_else(|| ToolError::Evaluation {
            message: "invalid url: the url has no host".to_owned(),
        })?
        // This url version keeps the brackets around an IPv6 literal in
        // `host_str`, while every other form of the host is bare.
        .trim_matches(['[', ']'])
        .to_owned();

    if let Some(reason) = blocked_host(&host) {
        return Err(ToolError::Evaluation {
            message: format!("blocked host {host} ({reason})"),
        });
    }

    let addresses = resolve(&host, url.port_or_known_default().unwrap_or(443))?;

    for address in &addresses {
        if let Some(reason) = blocked(address.ip(), allow_private) {
            return Err(ToolError::Evaluation {
                message: format!("blocked address {} ({reason})", display_ip(address.ip())),
            });
        }
    }

    match url.scheme() {
        "https" => {}
        "http" if allow_private => {}
        scheme => {
            return Err(ToolError::Evaluation {
                message: format!("scheme {scheme} is not allowed; use https"),
            });
        }
    }

    Ok(Target {
        url,
        host,
        addresses,
    })
}

/// An IPv4-mapped address is reported in its IPv4 form, matching the form that
/// was classified.
fn display_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(address) => address
            .to_ipv4_mapped()
            .map(IpAddr::V4)
            .unwrap_or(IpAddr::V6(address)),
        IpAddr::V4(_) => ip,
    }
}

/// The name check runs before resolution, so `localhost` and the metadata names
/// are blocked even when the resolver fails or the hosts file points elsewhere.
fn blocked_host(host: &str) -> Option<&'static str> {
    let normalized = host.trim_end_matches('.').to_ascii_lowercase();

    if normalized == "localhost" {
        return Some("loopback");
    }

    if BLOCKED_HOSTS.contains(&normalized.as_str()) {
        return Some("metadata");
    }

    None
}

fn resolve(host: &str, port: u16) -> Result<Vec<SocketAddr>, ToolError> {
    // An address literal is not looked up, so it never reaches the resolver —
    // including an IPv4-mapped IPv6 literal, which `getaddrinfo` may refuse.
    if let Ok(ip) = host.parse::<IpAddr>() {
        return Ok(vec![SocketAddr::new(ip, port)]);
    }

    let addresses: Vec<SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|_| ToolError::Evaluation {
            message: "failed to resolve host".to_owned(),
        })?
        .collect();

    if addresses.is_empty() {
        return Err(ToolError::Evaluation {
            message: "failed to resolve host".to_owned(),
        });
    }

    Ok(addresses)
}

/// The blocked table. `None` means the address is public and may be connected
/// to. An IPv4-mapped IPv6 address is unwrapped first, so `::ffff:127.0.0.1` is
/// loopback and not an ordinary global IPv6 address.
fn classify(ip: IpAddr) -> Option<&'static str> {
    match ip {
        IpAddr::V4(address) => classify_v4(address),
        IpAddr::V6(address) => match address.to_ipv4_mapped() {
            Some(mapped) => classify_v4(mapped),
            None => classify_v6(address),
        },
    }
}

fn classify_v4(ip: Ipv4Addr) -> Option<&'static str> {
    let [a, b, c, d] = ip.octets();

    let reason = if [a, b, c, d] == [0, 0, 0, 0] {
        "unspecified"
    } else if a == 10 || (a == 172 && (16..=31).contains(&b)) || (a == 192 && b == 168) {
        "private"
    } else if a == 100 && (64..=127).contains(&b) {
        "shared"
    } else if a == 127 {
        "loopback"
    } else if a == 169 && b == 254 {
        "link-local"
    } else if (a == 192 && b == 0 && c == 2)
        || (a == 198 && b == 51 && c == 100)
        || (a == 203 && b == 0 && c == 113)
    {
        "documentation"
    } else if a == 198 && (b == 18 || b == 19) {
        "benchmark"
    } else if (224..=239).contains(&a) {
        "multicast"
    } else if [a, b, c, d] == [255, 255, 255, 255] {
        "broadcast"
    } else if a >= 240 || a == 0 {
        "reserved"
    } else {
        return None;
    };

    Some(reason)
}

fn classify_v6(ip: Ipv6Addr) -> Option<&'static str> {
    let reason = if ip.is_loopback() {
        "loopback"
    } else if ip.is_unspecified() {
        "unspecified"
    } else if ip.is_unique_local() {
        "unique-local"
    } else if ip.is_unicast_link_local() {
        "link-local"
    } else if ip.is_multicast() {
        "multicast"
    } else {
        return None;
    };

    Some(reason)
}

/// [`classify`], with the test-only relaxation: loopback and private are let
/// through when `allow_private` is set. Every other class stays blocked.
fn blocked(ip: IpAddr, allow_private: bool) -> Option<&'static str> {
    let reason = classify(ip)?;

    if allow_private && matches!(reason, "loopback" | "private") {
        return None;
    }

    Some(reason)
}

/// One request with redirects disabled, so every hop is checked by [`check_url`]
/// and the address that was classified is the one pinned on the client.
fn request(target: &Target, timeout: Duration) -> Result<Hop, ToolError> {
    let client = build_client(target, timeout)?;

    let response = client.get(target.url.clone()).send().map_err(send_error)?;

    let status = response.status().as_u16();

    if matches!(status, 301..=303 | 307..=308)
        && let Some(location) = response.headers().get(LOCATION)
    {
        let location = location.to_str().map_err(|_| ToolError::Evaluation {
            message: "invalid redirect location: the Location header is not ASCII".to_owned(),
        })?;

        return Ok(Hop::Redirect(location.to_owned()));
    }

    let content_type = content_type(&response);
    let bytes = read_capped(response, MAX_BODY_BYTES)?;

    Ok(Hop::Done(FetchOutcome {
        status,
        content_type,
        bytes,
    }))
}

fn build_client(target: &Target, timeout: Duration) -> Result<Client, ToolError> {
    let mut builder = Client::builder().timeout(timeout).redirect(Policy::none());

    // A name was resolved by `check_url`; pin the addresses it classified so
    // the connection cannot land somewhere else. An IP literal needs no pin.
    if target.host.parse::<IpAddr>().is_err() {
        let pinned: Vec<SocketAddr> = target
            .addresses
            .iter()
            .map(|address| SocketAddr::new(address.ip(), 0))
            .collect();

        builder = builder.resolve_to_addrs(&target.host, &pinned);
    }

    builder.build().map_err(|error| ToolError::Evaluation {
        message: format!("failed to build the http client: {error}"),
    })
}

fn send_error(error: reqwest::Error) -> ToolError {
    let message = if error.is_timeout() {
        "request timed out".to_owned()
    } else if error.is_connect() {
        format!("failed to connect: {error}")
    } else {
        format!("request failed: {error}")
    };

    ToolError::Evaluation { message }
}

/// Reads at most `cap` bytes, stopping at the first byte past it. The body is
/// counted, never buffered whole, so an unbounded response cannot exhaust
/// memory before the cap is noticed.
fn read_capped<R: Read>(mut reader: R, cap: usize) -> Result<usize, ToolError> {
    let mut buffer = [0u8; READ_CHUNK];
    let mut total = 0;

    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|error| ToolError::Evaluation {
                message: format!("failed to read the response body: {error}"),
            })?;

        if read == 0 {
            return Ok(total);
        }

        total += read;

        if total > cap {
            return Err(ToolError::Evaluation {
                message: format!("response body exceeds {cap} bytes"),
            });
        }
    }
}

fn content_type(response: &Response) -> String {
    response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(|value| value.split(';').next().unwrap_or_default().trim())
        .filter(|value| !value.is_empty())
        .unwrap_or(DEFAULT_CONTENT_TYPE)
        .to_owned()
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::net::TcpListener;
    use std::thread;

    use super::*;

    fn evaluation<T: fmt::Debug>(result: Result<T, ToolError>) -> String {
        match result {
            Err(ToolError::Evaluation { message }) => message,
            Err(other) => panic!("expected an evaluation error, got {other:?}"),
            Ok(value) => panic!("expected an evaluation error, got {value:?}"),
        }
    }

    fn url_error(url: &str) -> String {
        evaluation(check_url(url, false))
    }

    #[test]
    fn the_blocked_table_classifies_every_class() {
        let blocked = [
            ("0.0.0.0", "unspecified"),
            ("0.1.2.3", "reserved"),
            ("10.0.0.1", "private"),
            ("10.255.255.255", "private"),
            ("172.16.0.1", "private"),
            ("172.31.255.254", "private"),
            ("192.168.0.1", "private"),
            ("100.64.0.1", "shared"),
            ("100.127.255.255", "shared"),
            ("127.0.0.1", "loopback"),
            ("127.255.255.254", "loopback"),
            ("169.254.0.1", "link-local"),
            ("169.254.169.254", "link-local"),
            ("192.0.2.10", "documentation"),
            ("198.51.100.10", "documentation"),
            ("203.0.113.10", "documentation"),
            ("198.18.0.1", "benchmark"),
            ("198.19.255.255", "benchmark"),
            ("224.0.0.1", "multicast"),
            ("239.255.255.255", "multicast"),
            ("240.0.0.1", "reserved"),
            ("255.255.255.255", "broadcast"),
            ("::", "unspecified"),
            ("::1", "loopback"),
            ("fc00::1", "unique-local"),
            ("fd12:3456:789a::1", "unique-local"),
            ("fe80::1", "link-local"),
            ("febf:ffff::1", "link-local"),
            ("ff02::1", "multicast"),
            ("::ffff:127.0.0.1", "loopback"),
            ("::ffff:10.0.0.1", "private"),
            ("::ffff:169.254.169.254", "link-local"),
        ];

        for (text, reason) in blocked {
            let ip: IpAddr = text.parse().expect("the table holds addresses");
            assert_eq!(classify(ip), Some(reason), "address {text}");
        }

        for text in ["8.8.8.8", "1.1.1.1", "93.184.216.34", "2606:4700::1111"] {
            let ip: IpAddr = text.parse().expect("the table holds addresses");
            assert_eq!(classify(ip), None, "address {text}");
        }
    }

    #[test]
    fn an_ipv4_mapped_address_is_reported_as_its_ipv4_form() {
        assert_eq!(
            url_error("https://[::ffff:127.0.0.1]/"),
            "blocked address 127.0.0.1 (loopback)"
        );
    }

    #[test]
    fn the_blocked_names_are_rejected_before_resolution() {
        assert_eq!(
            url_error("http://localhost/"),
            "blocked host localhost (loopback)"
        );
        assert_eq!(
            url_error("https://metadata.google.internal/computeMetadata/v1/"),
            "blocked host metadata.google.internal (metadata)"
        );
        assert_eq!(
            url_error("https://metadata.goog/"),
            "blocked host metadata.goog (metadata)"
        );
    }

    #[test]
    fn a_blocked_address_is_reported_before_the_scheme() {
        assert_eq!(
            url_error("http://169.254.169.254/latest/meta-data"),
            "blocked address 169.254.169.254 (link-local)"
        );
        assert_eq!(
            url_error("http://127.0.0.1:8080/"),
            "blocked address 127.0.0.1 (loopback)"
        );
    }

    #[test]
    fn a_public_http_url_is_rejected_for_its_scheme() {
        assert_eq!(
            url_error("http://8.8.8.8/"),
            "scheme http is not allowed; use https"
        );
        assert_eq!(
            url_error("ftp://8.8.8.8/"),
            "scheme ftp is not allowed; use https"
        );
    }

    #[test]
    fn a_malformed_url_is_a_typed_error() {
        let message = url_error("not a url");

        assert!(message.starts_with("invalid url: "), "message: {message}");
    }

    #[test]
    fn a_redirect_target_that_is_private_is_rejected_by_the_validator() {
        assert_eq!(
            url_error("http://10.0.0.1/admin"),
            "blocked address 10.0.0.1 (private)"
        );
        assert_eq!(
            url_error("http://192.168.1.1/"),
            "blocked address 192.168.1.1 (private)"
        );
    }

    #[test]
    fn a_real_redirect_to_a_blocked_address_is_a_typed_error() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("the test binds a local port");
        let url = format!(
            "http://{}/",
            listener.local_addr().expect("a local address")
        );

        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("the test server accepts one call");
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request);

            stream
                .write_all(
                    b"HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/latest/meta-data\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .expect("the test server writes its response");
        });

        let message = evaluation(fetch_with(&url, true, Duration::from_secs(2)));

        server.join().expect("the test server finishes");

        assert_eq!(message, "blocked address 169.254.169.254 (link-local)");
    }

    #[test]
    fn read_capped_accepts_exactly_the_cap_and_rejects_one_more_byte() {
        let at_cap = vec![b'a'; MAX_BODY_BYTES];

        assert_eq!(
            read_capped(at_cap.as_slice(), MAX_BODY_BYTES),
            Ok(MAX_BODY_BYTES)
        );

        let mut over = vec![b'a'; MAX_BODY_BYTES];
        over.push(b'a');

        assert_eq!(
            evaluation(read_capped(over.as_slice(), MAX_BODY_BYTES)),
            "response body exceeds 1048576 bytes"
        );
    }

    #[test]
    fn a_silent_server_times_out() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("the test binds a local port");
        let url = format!(
            "http://{}/",
            listener.local_addr().expect("a local address")
        );

        // The listener accepts nothing: the connection completes from the
        // kernel's backlog and the client waits for response headers.
        let message = evaluation(fetch_with(&url, true, Duration::from_secs(1)));

        assert_eq!(message, "request timed out");
    }

    #[test]
    fn a_relative_redirect_is_resolved_against_the_current_url() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("the test binds a local port");
        let url = format!(
            "http://{}/start",
            listener.local_addr().expect("a local address")
        );

        let server = thread::spawn(move || {
            let (mut first, _) = listener
                .accept()
                .expect("the test server accepts the first call");
            let mut request = [0u8; 1024];
            let _ = first.read(&mut request);
            first
                .write_all(
                    b"HTTP/1.1 302 Found\r\nLocation: /final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .expect("the test server writes the redirect");

            let (mut second, _) = listener
                .accept()
                .expect("the test server accepts the second call");
            let read = second
                .read(&mut request)
                .expect("the second request is read");
            let request: String = String::from_utf8_lossy(&request[..read]).into_owned();

            second
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                )
                .expect("the test server writes the answer");

            request
        });

        let outcome = fetch_with(&url, true, Duration::from_secs(2)).expect("the fetch succeeds");
        let request = server.join().expect("the test server finishes");

        assert_eq!(
            outcome,
            FetchOutcome {
                status: 200,
                content_type: "text/plain".to_owned(),
                bytes: 2,
            }
        );
        assert!(
            request.starts_with("GET /final "),
            "request line: {request:?}"
        );
    }
}
