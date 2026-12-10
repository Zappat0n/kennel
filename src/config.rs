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
pub const ENV_API_KEY: &str = "KENNEL_API_KEY";
pub const ENV_BASE_URL: &str = "KENNEL_BASE_URL";
pub const ENV_MODEL: &str = "KENNEL_MODEL";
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
}

pub struct Config {
    pub base_url: String,
    pub model: String,
    /// Read by the provider client at T-v01-03. Nothing in the binary consumes
    /// it yet, and it must never reach a rendered value.
    #[allow(dead_code)]
    pub api_key: String,
    pub api_key_source: Source,
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &REDACTED)
            .field("api_key_source", &self.api_key_source)
            .finish()
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ConfigError {
    MissingKey,
    MissingModel,
    File { message: String },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::MissingKey => write!(f, "{ENV_API_KEY} is not set"),
            ConfigError::MissingModel => write!(f, "{ENV_MODEL} is not set"),
            ConfigError::File { message } => write!(f, "{CONFIG_FILE}: {message}"),
        }
    }
}

impl std::error::Error for ConfigError {}

#[derive(Debug, Default, Deserialize)]
struct FileConfig {
    #[serde(default)]
    provider: FileProvider,
}

#[derive(Debug, Default, Deserialize)]
struct FileProvider {
    api_key: Option<String>,
    base_url: Option<String>,
    model: Option<String>,
}

/// Resolves every field independently. The API key is checked before the
/// model, so a run with neither reports the key.
pub fn resolve(overrides: Overrides) -> Result<Config, ConfigError> {
    // `dotenvy` never overwrites a variable that is already set, so the real
    // environment keeps precedence over `.env`.
    let _ = dotenvy::dotenv();

    let provider = read_file()?.provider;

    let (api_key, api_key_source) =
        pick(overrides.api_key, ENV_API_KEY, provider.api_key).ok_or(ConfigError::MissingKey)?;

    let (model, _) =
        pick(overrides.model, ENV_MODEL, provider.model).ok_or(ConfigError::MissingModel)?;

    let base_url = pick(overrides.base_url, ENV_BASE_URL, provider.base_url)
        .map(|(value, _)| value)
        .unwrap_or_else(|| DEFAULT_BASE_URL.to_owned());

    Ok(Config {
        base_url,
        model,
        api_key,
        api_key_source,
    })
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
