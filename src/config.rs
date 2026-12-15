//! Resolved provider configuration.
//!
//! Precedence is per field: flag, then environment, then `kennel.toml`, then
//! the built-in default. The API key is carried but never rendered: `Config`
//! has a hand-written `Debug` that prints a redaction marker instead.

use std::env;
use std::fmt;
use std::fs;
use std::io;

use serde::Deserialize;

pub const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
pub const DEFAULT_EMBEDDING_MODEL: &str = "text-embedding-3-small";
/// The request size, in estimated tokens, below which a context strategy is not
/// applied. The estimate is the chars/4 one the trace prints.
pub const DEFAULT_CONTEXT_THRESHOLD: u32 = 50_000;
pub const ENV_API_KEY: &str = "KENNEL_API_KEY";
pub const ENV_BASE_URL: &str = "KENNEL_BASE_URL";
pub const ENV_MODEL: &str = "KENNEL_MODEL";
pub const ENV_EMBEDDING_MODEL: &str = "KENNEL_EMBEDDING_MODEL";
pub const ENV_CONTEXT_MODEL: &str = "KENNEL_CONTEXT_MODEL";
pub const ENV_CONTEXT_THRESHOLD: &str = "KENNEL_CONTEXT_THRESHOLD";
pub const CONFIG_FILE: &str = "kennel.toml";

const REDACTED: &str = "set (redacted)";

/// Where the resolved API key came from. Rendered as `flag`, the environment
/// variable name, or `kennel.toml`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Flag,
    Env(&'static str),
    File,
}

impl fmt::Display for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Source::Flag => f.write_str("flag"),
            Source::Env(name) => f.write_str(name),
            Source::File => f.write_str(CONFIG_FILE),
        }
    }
}

/// Command-line overrides. Kept separate from [`Config`] because a flag value
/// is untrusted input that may be absent, and because this type must not be
/// printed either.
#[derive(Default)]
pub struct Overrides {
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub model: Option<String>,
    /// Set by `corpus add --embedding-model` only: every other command takes the
    /// resolved embedding model from the environment, the file or the default.
    pub embedding_model: Option<String>,
    /// Set by `ask --context-model` only: the model a summary strategy calls.
    pub context_model: Option<String>,
    /// Set by `ask --context-threshold` only: the estimate below which a
    /// strategy is not applied.
    pub context_threshold: Option<u32>,
}

pub struct Config {
    pub base_url: String,
    pub model: String,
    /// The model `corpus add` embeds with. A knowledge base pins the model it was
    /// ingested with, so this is the default a new corpus starts from.
    pub embedding_model: String,
    /// The model a context strategy's summarizer call uses. Defaults to the chat
    /// model, because a provider that answers chat can summarize its own log.
    pub context_model: String,
    /// The estimated request size below which a strategy is not applied.
    pub context_threshold: u32,
    /// Read by the provider client, which puts it in the `Authorization`
    /// header. It must never reach a rendered value.
    pub api_key: String,
    pub api_key_source: Source,
}

/// The provider fields an embedding call reads, and nothing else.
///
/// It exists because those calls never name a chat model: `corpus add` and
/// `search` resolve this, so a machine with a key and a base URL but no
/// `KENNEL_MODEL` can still ingest and query. The key is carried and never
/// rendered, matching [`Config`]; there is no `Debug` here for the same reason.
pub struct EmbeddingConfig {
    pub base_url: String,
    pub api_key: String,
    pub embedding_model: String,
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("embedding_model", &self.embedding_model)
            .field("context_model", &self.context_model)
            .field("context_threshold", &self.context_threshold)
            .field("api_key", &REDACTED)
            .field("api_key_source", &self.api_key_source)
            .finish()
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ConfigError {
    MissingKey,
    MissingModel,
    ContextThreshold { message: String },
    File { message: String },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::MissingKey => write!(f, "{ENV_API_KEY} is not set"),
            ConfigError::MissingModel => write!(f, "{ENV_MODEL} is not set"),
            ConfigError::ContextThreshold { message } => f.write_str(message),
            ConfigError::File { message } => write!(f, "{CONFIG_FILE}: {message}"),
        }
    }
}

impl std::error::Error for ConfigError {}

#[derive(Debug, Default, Deserialize)]
struct FileConfig {
    #[serde(default)]
    provider: FileProvider,
    #[serde(default)]
    context: FileContext,
}

#[derive(Debug, Default, Deserialize)]
struct FileProvider {
    api_key: Option<String>,
    base_url: Option<String>,
    model: Option<String>,
    embedding_model: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct FileContext {
    model: Option<String>,
    threshold: Option<u32>,
}

/// Resolves every field independently. The API key is checked before the
/// model, so a run with neither reports the key.
pub fn resolve(overrides: Overrides) -> Result<Config, ConfigError> {
    // `dotenvy` never overwrites a variable that is already set, so the real
    // environment keeps precedence over `.env`.
    let _ = dotenvy::dotenv();

    let file = read_file()?;

    let (api_key, api_key_source) = pick(overrides.api_key, ENV_API_KEY, file.provider.api_key)
        .ok_or(ConfigError::MissingKey)?;

    let (model, _) =
        pick(overrides.model, ENV_MODEL, file.provider.model).ok_or(ConfigError::MissingModel)?;

    Ok(Config {
        base_url: resolve_base_url(overrides.base_url, file.provider.base_url),
        context_model: resolve_context_model(overrides.context_model, file.context.model, &model),
        context_threshold: resolve_context_threshold(
            overrides.context_threshold,
            file.context.threshold,
        )?,
        model,
        embedding_model: resolve_embedding_model(
            overrides.embedding_model,
            file.provider.embedding_model,
        ),
        api_key,
        api_key_source,
    })
}

/// Resolves only what an embedding call reads: base URL, key and embedding model.
///
/// The chat model is deliberately not one of them, so this never fails with
/// [`ConfigError::MissingModel`] — `corpus add` and `search` embed and never chat,
/// and a machine with no `KENNEL_MODEL` can still do both. Precedence per field is
/// the same as [`resolve`]'s.
pub fn resolve_embeddings(overrides: Overrides) -> Result<EmbeddingConfig, ConfigError> {
    let _ = dotenvy::dotenv();

    let provider = read_file()?.provider;

    let (api_key, _) =
        pick(overrides.api_key, ENV_API_KEY, provider.api_key).ok_or(ConfigError::MissingKey)?;

    Ok(EmbeddingConfig {
        base_url: resolve_base_url(overrides.base_url, provider.base_url),
        api_key,
        embedding_model: resolve_embedding_model(
            overrides.embedding_model,
            provider.embedding_model,
        ),
    })
}

/// The base URL, from the flag, the environment, the file or the default. One
/// home for that precedence: [`resolve`] and [`resolve_embeddings`] both use it.
fn resolve_base_url(flag: Option<String>, file: Option<String>) -> String {
    pick(flag, ENV_BASE_URL, file)
        .map(|(value, _)| value)
        .unwrap_or_else(|| DEFAULT_BASE_URL.to_owned())
}

/// The embedding model, with the same four-step precedence as the base URL.
fn resolve_embedding_model(flag: Option<String>, file: Option<String>) -> String {
    pick(flag, ENV_EMBEDDING_MODEL, file)
        .map(|(value, _)| value)
        .unwrap_or_else(|| DEFAULT_EMBEDDING_MODEL.to_owned())
}

/// The summarizer model: the flag, the environment or `[context] model`, else
/// the chat model the run already resolved. A provider that answers chat can
/// summarize its own log, so this needs no separate default.
fn resolve_context_model(flag: Option<String>, file: Option<String>, chat_model: &str) -> String {
    pick(flag, ENV_CONTEXT_MODEL, file)
        .map(|(value, _)| value)
        .unwrap_or_else(|| chat_model.to_owned())
}

/// The threshold: the flag, then the environment parsed as a `u32`, then
/// `[context] threshold`, then [`DEFAULT_CONTEXT_THRESHOLD`].
///
/// The environment carries text, so a value that is not an unsigned integer —
/// including one that overflows — is a [`ConfigError::ContextThreshold`] naming
/// the variable and the value rather than a silently ignored setting.
fn resolve_context_threshold(flag: Option<u32>, file: Option<u32>) -> Result<u32, ConfigError> {
    if let Some(value) = flag {
        return Ok(value);
    }

    if let Some(raw) = non_empty(env::var(ENV_CONTEXT_THRESHOLD).ok()) {
        return raw
            .trim()
            .parse::<u32>()
            .map_err(|_| ConfigError::ContextThreshold {
                message: format!(
                    "{ENV_CONTEXT_THRESHOLD} must be an unsigned integer, got '{raw}'"
                ),
            });
    }

    Ok(file.unwrap_or(DEFAULT_CONTEXT_THRESHOLD))
}

fn read_file() -> Result<FileConfig, ConfigError> {
    let text = match fs::read_to_string(CONFIG_FILE) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(FileConfig::default());
        }
        Err(error) => {
            return Err(ConfigError::File {
                message: error.to_string(),
            });
        }
    };

    toml::from_str(&text).map_err(|error| ConfigError::File {
        message: error.to_string(),
    })
}

fn pick(
    flag: Option<String>,
    env_name: &'static str,
    file: Option<String>,
) -> Option<(String, Source)> {
    if let Some(value) = non_empty(flag) {
        return Some((value, Source::Flag));
    }

    if let Some(value) = non_empty(env::var(env_name).ok()) {
        return Some((value, Source::Env(env_name)));
    }

    non_empty(file).map(|value| (value, Source::File))
}

/// An empty or whitespace-only value is treated as absent, so a blank
/// `KENNEL_API_KEY=` in `.env` does not shadow the file or count as a key.
fn non_empty(value: Option<String>) -> Option<String> {
    value.filter(|value| !value.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_never_prints_the_key() {
        let config = Config {
            base_url: DEFAULT_BASE_URL.to_owned(),
            model: "gpt-4.1-mini".to_owned(),
            embedding_model: DEFAULT_EMBEDDING_MODEL.to_owned(),
            context_model: "gpt-4.1-mini".to_owned(),
            context_threshold: DEFAULT_CONTEXT_THRESHOLD,
            api_key: "sk-test-DO-NOT-PRINT-0123456789".to_owned(),
            api_key_source: Source::Env(ENV_API_KEY),
        };

        let rendered = format!("{config:?}");

        assert!(!rendered.contains("DO-NOT-PRINT"), "key leaked: {rendered}");
        assert!(
            rendered.contains(REDACTED),
            "no redaction marker: {rendered}"
        );
    }

    #[test]
    fn source_renders_each_variant() {
        assert_eq!(Source::Flag.to_string(), "flag");
        assert_eq!(Source::Env(ENV_API_KEY).to_string(), "KENNEL_API_KEY");
        assert_eq!(Source::File.to_string(), "kennel.toml");
    }

    #[test]
    fn blank_values_are_absent() {
        assert_eq!(non_empty(None), None);
        assert_eq!(non_empty(Some(String::new())), None);
        assert_eq!(non_empty(Some("   ".to_owned())), None);
        assert_eq!(non_empty(Some("x".to_owned())), Some("x".to_owned()));
    }
}
