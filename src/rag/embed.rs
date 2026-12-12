//! The embedding call: an OpenAI-compatible `/embeddings` client.
//!
//! It shares [`crate::llm::LlmClient`]'s transport — the same base URL, bearer
//! key, rustls client, 60 s timeout and `kennel/<version>` user agent — so one
//! provider serves chat and embeddings and no second configuration exists. It
//! reads only the three fields [`EmbeddingConfig`] carries, so it never needs the
//! chat model. Batch ingest is why the request takes a list: `corpus add` embeds a
//! whole corpus in as few requests as the cap allows (ADR 0006).
//!
//! One model produces one vector length. A knowledge base pins both
//! (`knowledge_bases.embedding_model` and `dimensions`), so a query is embedded
//! with the model the corpus was ingested with — [`Embedder::with_model`] is that
//! retarget, not a second client.
//!
//! The API key reaches exactly one place, the `Authorization` default header. No
//! error in this module renders it.

use std::time::Duration;

use reqwest::blocking::Client;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue, USER_AGENT};
use serde::{Deserialize, Serialize};

use super::RagError;
use crate::config::EmbeddingConfig;

/// The most inputs one request may carry.
///
/// The provider accepts more, but a corpus is embedded in fixed batches so one
/// oversized document set cannot become one oversized request: 41 chunks are one
/// request, 65 are two. The cap is a documented constant rather than a flag
/// because nothing at v0.4 has a reason to change it (ADR 0006).
pub const BATCH_INPUT_CAP: usize = 64;

const TIMEOUT: Duration = Duration::from_secs(60);
const USER_AGENT_VALUE: &str = concat!("kennel/", env!("CARGO_PKG_VERSION"));

/// One `/embeddings` client, pointed at one model.
pub struct Embedder {
    client: Client,
    base_url: String,
    model: String,
}

/// The wire request: a model and the texts to embed, in the order the caller
/// wants the vectors back. The inputs are borrowed, so a caller that already holds
/// the corpus does not have to copy it to send it.
#[derive(Serialize)]
struct EmbeddingRequest<'a> {
    model: &'a str,
    input: &'a [&'a str],
}

#[derive(Deserialize)]
struct EmbeddingResponse {
    #[serde(default)]
    data: Vec<Embedding>,
}

/// One vector and the position it belongs to. The provider is not required to
/// return entries in request order, so the index is what orders them.
#[derive(Deserialize)]
struct Embedding {
    #[serde(default)]
    index: usize,
    #[serde(default)]
    embedding: Vec<f32>,
}

impl Embedder {
    /// Builds the blocking client once from the three fields an embedding call
    /// reads. A client that cannot be built is a transport failure, which the CLI
    /// reports as one `error:` line and exit 1.
    pub fn new(config: &EmbeddingConfig) -> Result<Self, RagError> {
        let mut headers = HeaderMap::new();

        let mut authorization = HeaderValue::from_str(&format!("Bearer {}", config.api_key))
            .map_err(|_| RagError::EmbeddingTransport {
                message: "the configured API key is not a valid HTTP header value".to_owned(),
            })?;
        authorization.set_sensitive(true);
        headers.insert(AUTHORIZATION, authorization);

        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers.insert(USER_AGENT, HeaderValue::from_static(USER_AGENT_VALUE));

        let client = Client::builder()
            .timeout(TIMEOUT)
            .default_headers(headers)
            .build()
            .map_err(|error| RagError::EmbeddingTransport {
                message: error.to_string(),
            })?;

        Ok(Embedder {
            client,
            base_url: config.base_url.trim_end_matches('/').to_owned(),
            model: config.embedding_model.clone(),
        })
    }

    /// The model this client embeds with.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// The same transport pointed at another model, for a query embedded against
    /// a knowledge base that was ingested with a model the config no longer
    /// names. The caller keeps the original, so one client can always go back to
    /// the configured default.
    pub fn with_model(&self, model: &str) -> Self {
        Embedder {
            client: self.client.clone(),
            base_url: self.base_url.clone(),
            model: model.to_owned(),
        }
    }

    /// Embeds every text and returns one vector per input, in input order.
    ///
    /// Inputs are sent in batches of [`BATCH_INPUT_CAP`]; an empty list makes no
    /// request at all, so a corpus of empty documents costs nothing. Each input is
    /// only borrowed, so `corpus add` passes slices of the chunks it already holds
    /// instead of a second copy of every chunk's text.
    pub fn embed<S: AsRef<str>>(&self, texts: &[S]) -> Result<Vec<Vec<f32>>, RagError> {
        let mut vectors = Vec::with_capacity(texts.len());

        for batch in texts.chunks(BATCH_INPUT_CAP) {
            let inputs: Vec<&str> = batch.iter().map(AsRef::as_ref).collect();
            vectors.extend(self.embed_batch(&inputs)?);
        }

        Ok(vectors)
    }

    fn embed_batch(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, RagError> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }

        let url = format!("{}/embeddings", self.base_url);
        let request = EmbeddingRequest {
            model: &self.model,
            input: inputs,
        };

        let response = self
            .client
            .post(&url)
            .json(&request)
            .send()
            .map_err(|error| RagError::EmbeddingTransport {
                message: error.to_string(),
            })?;

        let status = response.status().as_u16();

        if !(200..300).contains(&status) {
            let body = crate::text::error_body(response).map_err(|error| {
                RagError::EmbeddingTransport {
                    message: error.to_string(),
                }
            })?;

            return Err(RagError::EmbeddingStatus {
                status,
                body: crate::text::error_summary(&body),
            });
        }

        let body = response
            .text()
            .map_err(|error| RagError::EmbeddingTransport {
                message: error.to_string(),
            })?;

        parse(&body, inputs.len())
    }
}

/// Parses a success body into vectors in request order.
///
/// Three failures are distinct rather than one: a body that is not JSON is
/// malformed, a body that carries the wrong number of vectors, an empty one or a
/// vector of another length is the wrong shape, and each is reported with the
/// request's count or the offending index so the message says what was expected. A
/// vector's `index` is sorted on because the provider may answer out of order, and
/// an index that does not cover `0..n` is a shape failure rather than a silently
/// rotated result. A repeated index is reported as that duplicate, not as the
/// input its repetition leaves uncovered.
///
/// One model produces one length, so a ragged answer is refused here: the corpus
/// pins a single `dimensions` from the first vector, and every row of another
/// length would then be skipped by every later search without saying why.
fn parse(body: &str, expected: usize) -> Result<Vec<Vec<f32>>, RagError> {
    let parsed: EmbeddingResponse =
        serde_json::from_str(body).map_err(|error| RagError::EmbeddingMalformed {
            message: error.to_string(),
        })?;

    if parsed.data.len() != expected {
        return Err(RagError::EmbeddingShape {
            message: format!(
                "the response carries {} vectors for {expected} inputs",
                parsed.data.len()
            ),
        });
    }

    let mut data = parsed.data;
    data.sort_by_key(|entry| entry.index);

    let mut vectors = Vec::with_capacity(expected);
    let mut length: Option<usize> = None;

    let mut previous: Option<usize> = None;

    for (position, entry) in data.into_iter().enumerate() {
        if previous == Some(entry.index) {
            return Err(RagError::EmbeddingShape {
                message: format!(
                    "input {} appears more than once in the response",
                    entry.index
                ),
            });
        }

        previous = Some(entry.index);

        if entry.index != position {
            return Err(RagError::EmbeddingShape {
                message: format!("the response has no vector for input {position}"),
            });
        }

        if entry.embedding.is_empty() {
            return Err(RagError::EmbeddingShape {
                message: format!("input {position} came back with no vector"),
            });
        }

        let produced = entry.embedding.len();

        match length {
            Some(first) if produced != first => {
                return Err(RagError::EmbeddingShape {
                    message: format!(
                        "input {position} came back with {produced} dimensions, not {first}"
                    ),
                });
            }
            Some(_) => {}
            None => length = Some(produced),
        }

        vectors.push(entry.embedding);
    }

    Ok(vectors)
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use mockito::Server;

    use super::*;
    use crate::config::{DEFAULT_BASE_URL, DEFAULT_EMBEDDING_MODEL};

    /// The three-field embedding view that `corpus add` and `search` resolve: the
    /// same provider, without the chat model. The stub server never reads the key,
    /// so the value only has to be present.
    fn embeddings(base_url: String) -> EmbeddingConfig {
        EmbeddingConfig {
            base_url,
            api_key: "test".to_owned(),
            embedding_model: DEFAULT_EMBEDDING_MODEL.to_owned(),
        }
    }

    fn embedder(base_url: String) -> Embedder {
        Embedder::new(&embeddings(base_url)).expect("client")
    }

    /// A stub that answers one constant vector per input, in request order, and
    /// records how many inputs each request carried.
    fn stub(input_sizes: Arc<Mutex<Vec<usize>>>, dims: usize) -> mockito::ServerGuard {
        let mut server = Server::new();
        server
            .mock("POST", "/embeddings")
            .with_body_from_request(move |request| {
                let body = request.body().expect("the request body was read");
                let parsed: serde_json::Value =
                    serde_json::from_slice(body).expect("the request body is JSON");
                let inputs = parsed
                    .get("input")
                    .and_then(|input| input.as_array())
                    .expect("the request carries an input list");
                input_sizes
                    .lock()
                    .expect("the request log is not poisoned")
                    .push(inputs.len());

                let data: Vec<serde_json::Value> = (0..inputs.len())
                    .map(|index| {
                        serde_json::json!({
                            "index": index,
                            "embedding": vec![0.5_f32; dims],
                        })
                    })
                    .collect();

                serde_json::to_vec(&serde_json::json!({ "data": data }))
                    .expect("the stub body serializes")
            })
            .create();

        server
    }

    fn texts(count: usize) -> Vec<String> {
        (0..count).map(|index| format!("text {index}")).collect()
    }

    #[test]
    fn sixty_five_inputs_are_split_into_two_requests_of_at_most_the_cap() {
        let sizes = Arc::new(Mutex::new(Vec::new()));
        let server = stub(Arc::clone(&sizes), 3);
        let embedder = embedder(server.url());

        let vectors = embedder.embed(&texts(65)).expect("both batches succeed");

        assert_eq!(vectors.len(), 65);
        assert_eq!(*sizes.lock().expect("the request log reads"), vec![64, 1]);
        assert_eq!(vectors[0], vec![0.5_f32; 3]);
    }

    #[test]
    fn an_empty_input_list_makes_no_request() {
        let sizes = Arc::new(Mutex::new(Vec::new()));
        let server = stub(Arc::clone(&sizes), 3);
        let embedder = embedder(server.url());

        assert!(
            embedder
                .embed::<&str>(&[])
                .expect("no input is not a failure")
                .is_empty()
        );
        assert!(sizes.lock().expect("the request log reads").is_empty());
    }

    #[test]
    fn vectors_are_returned_in_input_order_whatever_order_the_provider_uses() {
        let mut server = Server::new();
        server
            .mock("POST", "/embeddings")
            .with_status(200)
            .with_body(
                r#"{"data":[
                    {"index":2,"embedding":[3.0]},
                    {"index":0,"embedding":[1.0]},
                    {"index":1,"embedding":[2.0]}
                ]}"#,
            )
            .create();

        let vectors = embedder(server.url())
            .embed(&texts(3))
            .expect("out-of-order indices are sorted");

        assert_eq!(vectors, vec![vec![1.0], vec![2.0], vec![3.0]]);
    }

    #[test]
    fn the_request_carries_the_model_and_the_inputs() {
        let mut server = Server::new();
        server
            .mock("POST", "/embeddings")
            .match_header("authorization", "Bearer test")
            .match_body(mockito::Matcher::Json(serde_json::json!({
                "model": DEFAULT_EMBEDDING_MODEL,
                "input": ["ping"],
            })))
            .with_status(200)
            .with_body(r#"{"data":[{"index":0,"embedding":[0.1,0.2]}]}"#)
            .create();

        let vectors = embedder(server.url())
            .embed(&["ping".to_owned()])
            .expect("the matched request succeeds");

        assert_eq!(vectors, vec![vec![0.1, 0.2]]);
    }

    #[test]
    fn a_body_that_is_not_json_is_malformed() {
        let mut server = Server::new();
        server
            .mock("POST", "/embeddings")
            .with_status(200)
            .with_body("not json")
            .create();

        let error = embedder(server.url())
            .embed(&texts(1))
            .expect_err("bad JSON must fail");

        assert!(matches!(error, RagError::EmbeddingMalformed { .. }));
        assert!(error.to_string().contains("malformed embedding response"));
    }

    #[test]
    fn a_response_with_no_vector_for_an_input_is_a_shape_error() {
        let mut server = Server::new();
        server
            .mock("POST", "/embeddings")
            .with_status(200)
            .with_body(r#"{"data":[{"index":0,"embedding":[1.0]}]}"#)
            .create();

        let error = embedder(server.url())
            .embed(&texts(2))
            .expect_err("a missing vector must fail");

        assert!(matches!(error, RagError::EmbeddingShape { .. }));
        assert!(error.to_string().contains("1 vectors for 2 inputs"));
    }

    #[test]
    fn an_empty_vector_is_a_shape_error() {
        let mut server = Server::new();
        server
            .mock("POST", "/embeddings")
            .with_status(200)
            .with_body(r#"{"data":[{"index":0,"embedding":[]}]}"#)
            .create();

        let error = embedder(server.url())
            .embed(&texts(1))
            .expect_err("an empty vector must fail");

        assert!(matches!(error, RagError::EmbeddingShape { .. }));
        assert!(error.to_string().contains("no vector"));
    }

    #[test]
    fn a_repeated_index_is_a_shape_error_naming_the_duplicate() {
        let mut server = Server::new();
        server
            .mock("POST", "/embeddings")
            .with_status(200)
            .with_body(r#"{"data":[{"index":0,"embedding":[1.0]},{"index":0,"embedding":[2.0]}]}"#)
            .create();

        let error = embedder(server.url())
            .embed(&texts(2))
            .expect_err("a repeated index must fail");

        match error {
            RagError::EmbeddingShape { message } => {
                assert_eq!(message, "input 0 appears more than once in the response");
            }
            other => panic!("expected a shape error, got {other:?}"),
        }
    }

    /// One model produces one length. A ragged answer must be refused with the
    /// offending index and both lengths, not stored with a `dimensions` that
    /// describes only some rows.
    #[test]
    fn a_vector_of_another_length_is_a_shape_error_naming_both_lengths() {
        let mut server = Server::new();
        server
            .mock("POST", "/embeddings")
            .with_status(200)
            .with_body(
                r#"{"data":[
                    {"index":0,"embedding":[1.0,2.0,3.0]},
                    {"index":1,"embedding":[4.0,5.0]}
                ]}"#,
            )
            .create();

        let error = embedder(server.url())
            .embed(&texts(2))
            .expect_err("a ragged response must fail");

        assert!(matches!(error, RagError::EmbeddingShape { .. }));
        let message = error.to_string();
        assert!(message.contains("input 1"), "message: {message}");
        assert!(message.contains("2 dimensions"), "message: {message}");
        assert!(message.contains("not 3"), "message: {message}");
    }

    #[test]
    fn a_non_success_status_is_reported_without_the_key() {
        let mut server = Server::new();
        server
            .mock("POST", "/embeddings")
            .with_status(404)
            .with_body(r#"{"error":"unknown endpoint"}"#)
            .create();

        let error = embedder(server.url())
            .embed(&texts(1))
            .expect_err("404 must fail");

        assert!(matches!(
            error,
            RagError::EmbeddingStatus { status: 404, .. }
        ));
        assert!(error.to_string().contains("unknown endpoint"));
        assert!(!error.to_string().contains("Bearer"));
    }

    #[test]
    fn an_unreachable_host_is_a_transport_error() {
        let error = embedder("http://127.0.0.1:1".to_owned())
            .embed(&texts(1))
            .expect_err("an unreachable host must fail");

        assert!(matches!(error, RagError::EmbeddingTransport { .. }));
    }

    #[test]
    fn with_model_retargets_the_request_and_leaves_the_original_alone() {
        let mut server = Server::new();
        server
            .mock("POST", "/embeddings")
            .match_body(mockito::Matcher::Json(serde_json::json!({
                "model": "other-model",
                "input": ["ping"],
            })))
            .with_status(200)
            .with_body(r#"{"data":[{"index":0,"embedding":[1.0]}]}"#)
            .create();

        let embedder = embedder(server.url());
        let retargeted = embedder.with_model("other-model");

        assert_eq!(retargeted.model(), "other-model");
        assert_eq!(embedder.model(), DEFAULT_EMBEDDING_MODEL);
        assert_eq!(
            retargeted
                .embed(&["ping".to_owned()])
                .expect("the retarget"),
            vec![vec![1.0]]
        );
    }

    /// The default base URL is only read, never fetched: this pins that a config
    /// with a slash-suffixed base URL is trimmed rather than doubled.
    #[test]
    fn a_trailing_slash_is_trimmed() {
        let embedder = embedder(format!("{DEFAULT_BASE_URL}/"));

        assert_eq!(embedder.base_url, DEFAULT_BASE_URL);
    }
}
