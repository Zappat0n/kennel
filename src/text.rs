//! One place for what every terminal line does to provider text.
//!
//! Three outputs share it: a provider error body ([`crate::llm`]), an embedding
//! error body ([`crate::rag::embed`]) and a search snippet ([`crate::rag::search`]).
//! A line has to stay one line and must not flood the terminal, so every run of
//! whitespace becomes one space and a text longer than its cap loses its last
//! character to `…`. An error body is also echoed from a provider, so a credential
//! in it is replaced before the text is printed.

const REDACTED: &str = "[redacted]";

/// How long an identifier-shaped run has to be before it is treated as a secret.
const MIN_TOKEN_CHARS: usize = 20;

/// The scheme prefix a token follows in an `Authorization` header.
const BEARER: &str = "Bearer";

/// Collapses whitespace to single spaces and caps at `max_chars`, `…` last when it
/// had to cut.
///
/// A text of exactly `max_chars` is returned whole; one character longer is cut to
/// `max_chars` with the ellipsis in the final position, so the cap counts the
/// ellipsis. The cut is on a character boundary, never a byte. A `max_chars` of
/// zero has no meaningful cut and yields the ellipsis alone rather than panicking.
pub(crate) fn capped_line(text: &str, max_chars: usize) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");

    if flat.chars().count() <= max_chars {
        return flat;
    }

    let mut truncated: String = flat.chars().take(max_chars.saturating_sub(1)).collect();
    truncated.push('…');
    truncated
}

/// Replaces anything shaped like a credential with `[redacted]`.
///
/// An error body is the provider's text, echoed up to the cap: a gateway that
/// reflects the request — or its `Authorization` header — would otherwise print a
/// key. Two shapes are dropped and everything else is left alone:
///
/// - `Bearer <token>`, case-insensitively, replaced whole (the token runs to the
///   next whitespace, so a JWT's dots stay part of it);
/// - any run of `[A-Za-z0-9_-]` of [`MIN_TOKEN_CHARS`] or more, and any run
///   starting with `sk-`, which is the shape of an OpenAI-style key.
pub(crate) fn scrub_secrets(text: &str) -> String {
    let mut scrubbed = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(head) = rest.chars().next() {
        if starts_with_ignore_ascii_case(rest, BEARER) {
            let after = &rest[BEARER.len()..];
            let token = after.trim_start();
            let end = token
                .char_indices()
                .find(|(_, character)| character.is_whitespace())
                .map(|(index, _)| index)
                .unwrap_or(token.len());

            if end > 0 {
                scrubbed.push_str(REDACTED);
                rest = &token[end..];
                continue;
            }
        }

        if is_token_char(head) {
            let run = token_run(rest);

            if run.chars().count() >= MIN_TOKEN_CHARS
                || run
                    .get(..3)
                    .is_some_and(|prefix| prefix.eq_ignore_ascii_case("sk-"))
            {
                scrubbed.push_str(REDACTED);
            } else {
                scrubbed.push_str(run);
            }

            rest = &rest[run.len()..];
            continue;
        }

        scrubbed.push(head);
        rest = &rest[head.len_utf8()..];
    }

    scrubbed
}

/// Whether a character continues an identifier-shaped run.
fn is_token_char(character: char) -> bool {
    character.is_ascii_alphanumeric() || character == '_' || character == '-'
}

/// The whole identifier-shaped run at the start of `text`.
fn token_run(text: &str) -> &str {
    let end = text
        .char_indices()
        .find(|(_, character)| !is_token_char(*character))
        .map(|(index, _)| index)
        .unwrap_or(text.len());

    &text[..end]
}

/// `str::starts_with` without case, safe on a multi-byte head.
fn starts_with_ignore_ascii_case(text: &str, prefix: &str) -> bool {
    text.get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitespace_collapses_to_one_space() {
        assert_eq!(
            capped_line("The Moon\norbits\tEarth.", 160),
            "The Moon orbits Earth."
        );
    }

    /// The cap is inclusive: exactly `max_chars` is not "too long".
    #[test]
    fn a_text_of_exactly_the_cap_is_returned_whole() {
        let text = "a".repeat(10);

        assert_eq!(capped_line(&text, 10), text);
    }

    #[test]
    fn one_character_over_the_cap_is_cut_with_the_ellipsis_last() {
        let cut = capped_line(&"a".repeat(11), 10);

        assert_eq!(cut.chars().count(), 10);
        assert_eq!(cut, format!("{}…", "a".repeat(9)));
    }

    #[test]
    fn a_multibyte_text_is_cut_on_a_character_boundary() {
        let text: String = std::iter::repeat_n("🦀", 6).collect();
        let cut = capped_line(&text, 4);

        assert_eq!(cut.chars().count(), 4);
        assert_eq!(
            cut.chars().filter(|character| *character == '🦀').count(),
            3
        );
    }

    #[test]
    fn a_bearer_token_is_replaced_whole() {
        assert_eq!(
            scrub_secrets("authorization: Bearer abc.def-123"),
            "authorization: [redacted]"
        );
        assert_eq!(scrub_secrets("BEARER sk-live-0123456789"), "[redacted]");
    }

    #[test]
    fn a_key_shaped_body_loses_its_key() {
        let body = r#"{"error":"bad key","api_key":"sk-SECRET-0123456789abcdef"}"#;
        let scrubbed = scrub_secrets(body);

        assert!(!scrubbed.contains("SECRET"), "scrubbed: {scrubbed}");
        assert!(scrubbed.contains("[redacted]"), "scrubbed: {scrubbed}");
        assert!(scrubbed.contains("bad key"), "scrubbed: {scrubbed}");
    }

    #[test]
    fn a_plain_sentence_is_unchanged() {
        let sentence = "the model is not available; try again later";

        assert_eq!(scrub_secrets(sentence), sentence);
    }

    #[test]
    fn a_long_identifier_shaped_token_is_replaced() {
        assert_eq!(
            scrub_secrets("request 0123456789abcdef0123456789abcdef failed"),
            "request [redacted] failed"
        );
    }

    /// `Bearer` with nothing after it is just a word: no replacement, no loop.
    #[test]
    fn a_bare_bearer_word_is_left_alone() {
        assert_eq!(scrub_secrets("Bearer"), "Bearer");
    }
}
