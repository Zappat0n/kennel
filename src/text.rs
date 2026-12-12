//! One place for "collapse to a single line and cap it".
//!
//! Three outputs have the same shape for the same reason: a provider error body
//! ([`crate::llm`]), an embedding error body ([`crate::rag::embed`]) and a search
//! snippet ([`crate::rag::search`]) all have to stay one terminal line and must not
//! flood it. Every run of whitespace becomes one space, and a text longer than its
//! cap loses its last character to `…`, so the result is never longer than the cap.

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
}
