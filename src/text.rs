//! One place for what every terminal line does to provider text.
//!
//! Three outputs share it: a provider error body ([`crate::llm`]), an embedding
//! error body ([`crate::rag::embed`]) — both through [`error_summary`] — and a
//! search snippet ([`crate::rag::search`]). A line has to stay one line and must not
//! flood the terminal, so every run of whitespace becomes one space and a text
//! longer than its cap loses its last character to `…`. An error body is also
//! echoed from a provider, so a credential in it is replaced before the text is
//! printed.

use std::io::Read;

const REDACTED: &str = "[redacted]";

/// How long an identifier-shaped run has to be before it is treated as a secret.
const MIN_TOKEN_CHARS: usize = 20;

/// The scheme prefix a token follows in an `Authorization` header.
const BEARER: &str = "Bearer";

/// The cap on a provider error body before it is printed.
pub(crate) const MAX_ERROR_BODY_CHARS: usize = 300;

/// The most bytes of a provider error body that is read at all.
///
/// It mirrors the fetch tool's 1 MiB response cap ([`crate::tools::http_fetch`]),
/// so a misconfigured base URL or a hostile gateway cannot stream an unbounded
/// body into memory on the error path. Only the prefix is ever looked at, and
/// [`MAX_ERROR_BODY_CHARS`] cuts it to one line long before this matters.
pub(crate) const MAX_ERROR_BODY_BYTES: usize = 1024 * 1024;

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
///   next whitespace, so a JWT's dots stay part of it). The scheme word has to be a
///   word of its own: it is followed by whitespace or ends the text, so `Bearers`
///   stays prose instead of losing its first six characters as a token;
/// - any run of `[A-Za-z0-9_-]` of [`MIN_TOKEN_CHARS`] or more, and any run
///   starting with `sk-`, which is the shape of an OpenAI-style key. That second
///   shape catches a `Bearer sk-…` key on its own.
pub(crate) fn scrub_secrets(text: &str) -> String {
    let mut scrubbed = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(head) = rest.chars().next() {
        if starts_with_ignore_ascii_case(rest, BEARER) && is_word_boundary(rest, BEARER.len()) {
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

/// The one line a provider error body is printed as.
///
/// Whitespace is collapsed so a multi-line provider body stays one line, and the
/// result is capped at [`MAX_ERROR_BODY_CHARS`] so an HTML error page cannot flood
/// the terminal. Credentials are dropped before anything is printed, because the
/// body is the provider's text and a gateway may reflect its own request. Only the
/// "nothing at all" case is this function's own.
pub(crate) fn error_summary(body: &str) -> String {
    let flat = capped_line(&scrub_secrets(body), MAX_ERROR_BODY_CHARS);

    if flat.is_empty() {
        return "empty response body".to_owned();
    }

    flat
}

/// Reads a bounded prefix of an error body.
///
/// The status is known before the body is touched, so this is only called on the
/// failing branch — but that branch still holds the whole body otherwise, and an
/// unbounded error response would be read into memory whole. At most
/// [`MAX_ERROR_BODY_BYTES`] are read; the bytes past the cap are dropped rather
/// than reported, because exceeding a cap is not this function's error. The bytes
/// are decoded with [`String::from_utf8_lossy`] because the cut can split a
/// multi-byte character, and a body that is not UTF-8 is still worth printing.
pub(crate) fn error_body(reader: impl Read) -> std::io::Result<String> {
    let mut bytes = Vec::new();

    reader
        .take(MAX_ERROR_BODY_BYTES as u64)
        .read_to_end(&mut bytes)?;

    Ok(String::from_utf8_lossy(&bytes).into_owned())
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

/// Whether `offset` in `text` ends a word: the next character is whitespace, or
/// `text` ends there.
///
/// A scheme name only opens an echoed `Authorization` header when it is a word of
/// its own, so `Bearers` is prose rather than a token's prefix.
fn is_word_boundary(text: &str, offset: usize) -> bool {
    text.get(offset..)
        .and_then(|tail| tail.chars().next())
        .is_none_or(char::is_whitespace)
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

        // The scrubbed text stays out of every message: a panic writes to stderr,
        // which CodeQL reads as a log sink, and it cannot tell this redactor from a
        // leak on the function's name (`rust/cleartext-logging`). The three
        // assertions are unchanged in what they prove.
        assert!(!scrubbed.contains("SECRET"), "the key survived scrubbing");
        assert!(scrubbed.contains("[redacted]"), "the key was not redacted");
        assert!(scrubbed.contains("bad key"), "unrelated text was dropped");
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

    /// A word that only begins with the scheme name is prose, not a token.
    #[test]
    fn a_word_that_only_starts_with_bearer_is_left_alone() {
        let sentence = "Bearers are nice, and bearers too";

        assert_eq!(scrub_secrets(sentence), sentence);
    }

    /// The boundary rule does not make a scheme word followed by a plain word
    /// prose: `Bearer <word>` is still the header-echo shape, so that word is
    /// redacted. Narrowing this further would need the echoed token itself to be
    /// distinguished from an English word, which is a decision, not a fix.
    #[test]
    fn a_scheme_word_followed_by_a_plain_word_still_reads_as_a_header() {
        assert_eq!(
            scrub_secrets("the Bearer scheme is not a token"),
            "the [redacted] is not a token"
        );
    }

    /// The identifier rule still catches a long run the scheme prefix opens.
    #[test]
    fn a_long_run_starting_with_bearer_is_still_a_token() {
        assert_eq!(scrub_secrets("Bearer0123456789abcdefghij"), "[redacted]");
    }

    #[test]
    fn an_error_body_collapses_to_one_line() {
        assert_eq!(
            error_summary("{\"error\":\n  \"overloaded\"\r\n}"),
            "{\"error\": \"overloaded\" }"
        );
    }

    #[test]
    fn an_error_body_longer_than_the_cap_is_cut_with_the_ellipsis() {
        let summary = error_summary(&".".repeat(MAX_ERROR_BODY_CHARS + 1));

        assert_eq!(summary.chars().count(), MAX_ERROR_BODY_CHARS);
        assert!(summary.ends_with('…'), "summary: {summary}");
    }

    #[test]
    fn an_empty_error_body_says_there_was_none() {
        assert_eq!(error_summary(""), "empty response body");
        assert_eq!(error_summary(" \r\n\t"), "empty response body");
    }

    #[test]
    fn an_error_body_loses_its_key() {
        let summary =
            error_summary("{\"error\":\"bad key\",\"api_key\":\"sk-SECRET-0123456789abcdef\"}");

        assert!(!summary.contains("SECRET"), "summary: {summary}");
        assert!(summary.contains("[redacted]"), "summary: {summary}");
    }

    /// The cap is inclusive: a body of exactly the cap is read whole.
    #[test]
    fn an_error_body_of_exactly_the_byte_cap_is_read_whole() {
        let body = vec![b'a'; MAX_ERROR_BODY_BYTES];
        let read = error_body(std::io::Cursor::new(&body)).expect("a body is read");

        assert_eq!(read.len(), MAX_ERROR_BODY_BYTES);
    }

    /// One byte over the cap is dropped, not a failure: the read stops at the cap.
    #[test]
    fn an_error_body_one_byte_over_the_cap_keeps_only_the_cap() {
        let mut body = vec![b'a'; MAX_ERROR_BODY_BYTES];
        body.push(b'a');
        let read = error_body(std::io::Cursor::new(&body)).expect("a body is read");

        assert_eq!(read.len(), MAX_ERROR_BODY_BYTES);
    }

    /// A cut can split a multi-byte character, and a non-UTF-8 body is still text.
    #[test]
    fn an_error_body_that_is_not_utf8_is_decoded_lossily() {
        let read = error_body(std::io::Cursor::new([0xffu8, 0xfe, b'a']))
            .expect("invalid UTF-8 is not a read failure");

        assert!(read.contains('\u{FFFD}'), "read: {read:?}");
        assert!(read.ends_with('a'), "read: {read:?}");
    }
}
