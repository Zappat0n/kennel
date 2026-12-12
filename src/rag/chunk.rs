//! Splitting text into fixed-size overlapping chunks.
//!
//! The window is measured in Unicode scalar values, never bytes, so a chunk
//! boundary can never cut a character in half. Windows advance by
//! `size - overlap`, the final tail is kept even when it is shorter than a
//! window, and empty text yields no chunks at all.

pub const DEFAULT_SIZE: usize = 800;
pub const DEFAULT_OVERLAP: usize = 100;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkConfig {
    pub size: usize,
    pub overlap: usize,
}

impl ChunkConfig {
    pub const DEFAULT: Self = Self {
        size: DEFAULT_SIZE,
        overlap: DEFAULT_OVERLAP,
    };

    /// The only forgiving construction path: a zero window and an overlap that
    /// is not smaller than the window are both errors. `--size 0` or
    /// `--overlap 800` is a usage error, not a silently different chunking.
    pub fn new(size: usize, overlap: usize) -> Result<Self, ChunkConfigError> {
        if size == 0 {
            return Err(ChunkConfigError::EmptyWindow);
        }

        if overlap >= size {
            return Err(ChunkConfigError::OverlapTooLarge { size, overlap });
        }

        Ok(ChunkConfig { size, overlap })
    }

    /// How far each window moves. Validated, so [`ChunkConfig::new`] never
    /// produces a zero; a struct literal bypassing the validation still yields
    /// at least one character per step rather than underflowing.
    pub fn step(&self) -> usize {
        self.size.saturating_sub(self.overlap).max(1)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ChunkConfigError {
    EmptyWindow,
    OverlapTooLarge { size: usize, overlap: usize },
}

/// Splits `text` into consecutive windows of `config.size` scalar values.
///
/// A struct literal can bypass [`ChunkConfig::new`]; a zero window then yields
/// no chunks and an overlap at or above the window advances by one character,
/// rather than underflowing and looping forever.
pub fn chunk(text: &str, config: ChunkConfig) -> Vec<String> {
    if config.size == 0 {
        return Vec::new();
    }

    let characters: Vec<char> = text.chars().collect();

    if characters.is_empty() {
        return Vec::new();
    }

    let step = config.step();
    let mut chunks = Vec::new();
    let mut start = 0;

    loop {
        let end = (start + config.size).min(characters.len());
        chunks.push(characters[start..end].iter().collect());

        if end == characters.len() {
            return chunks;
        }

        start += step;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(size: usize, overlap: usize) -> ChunkConfig {
        ChunkConfig::new(size, overlap).expect("the test's config is valid")
    }

    #[test]
    fn empty_text_has_no_chunks() {
        assert!(chunk("", ChunkConfig::DEFAULT).is_empty());
    }

    #[test]
    fn text_shorter_than_a_window_is_one_chunk() {
        let chunks = chunk("hello", ChunkConfig::DEFAULT);

        assert_eq!(chunks, vec!["hello".to_owned()]);
    }

    #[test]
    fn text_exactly_one_window_is_one_chunk() {
        let text = "a".repeat(800);

        assert_eq!(chunk(&text, config(800, 100)), vec![text]);
    }

    /// Pins the agreed algorithm: windows at 0, 700 and 1400 for 1600 chars.
    /// The count follows the advance, not a rounding rule of its own.
    #[test]
    fn an_exact_multiple_still_advances_by_the_step() {
        let text: String = (0..1600)
            .map(|index| char::from(b'a' + (index % 26) as u8))
            .collect();
        let chunks = chunk(&text, config(800, 100));

        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].chars().count(), 800);
        assert_eq!(chunks[1].chars().count(), 800);
        assert_eq!(chunks[2].chars().count(), 200);
        assert_eq!(chunks[0], text[0..800]);
        assert_eq!(chunks[1], text[700..1500]);
        assert_eq!(chunks[2], text[1400..1600]);
    }

    #[test]
    fn a_shorter_tail_is_kept() {
        let text = "b".repeat(900);
        let chunks = chunk(&text, config(800, 100));

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[1].chars().count(), 200);
    }

    #[test]
    fn consecutive_chunks_share_exactly_the_overlap() {
        let text: String = (0..2000)
            .map(|index| (b'a' + (index % 26) as u8) as char)
            .collect();
        let overlap = 100;
        let chunks = chunk(&text, config(800, overlap));

        for pair in chunks.windows(2) {
            let head: String = pair[1].chars().take(overlap).collect();

            assert!(
                pair[0].ends_with(&head),
                "the windows do not overlap by {overlap}"
            );
        }
    }

    #[test]
    fn unicode_and_emoji_boundaries_never_split_a_character() {
        // Three scalar values per group, all multi-byte: 4-byte emoji, 2-byte
        // Latin-1, 3-byte CJK. Windows of 7 land in the middle of groups.
        let text: String = std::iter::repeat_n("🦀é日", 400).collect();
        let config = config(7, 2);
        let chunks = chunk(&text, config);

        assert!(chunks.len() > 1, "the fixture must span several windows");

        for chunk in &chunks {
            assert!(
                chunk.chars().count() <= 7,
                "a chunk exceeded the window: {chunk:?}"
            );
        }

        // Every window is exactly the character range the algorithm names, so
        // no character is split, dropped or duplicated except by the overlap.
        let characters: Vec<char> = text.chars().collect();
        let mut start = 0;

        for chunk in &chunks {
            let end = (start + config.size).min(characters.len());
            let expected: String = characters[start..end].iter().collect();

            assert_eq!(*chunk, expected, "the window at {start} is wrong");
            start += config.step();
        }

        // The first chunk starts at the first character and the last ends at
        // the last one: the whole text is covered.
        assert_eq!(chunks[0].chars().next(), text.chars().next());
        assert_eq!(
            chunks.last().unwrap().chars().next_back(),
            text.chars().next_back()
        );
    }

    #[test]
    fn a_zero_window_is_rejected() {
        assert_eq!(ChunkConfig::new(0, 0), Err(ChunkConfigError::EmptyWindow));
    }

    #[test]
    fn an_overlap_at_or_above_the_size_is_rejected() {
        assert_eq!(
            ChunkConfig::new(800, 800),
            Err(ChunkConfigError::OverlapTooLarge {
                size: 800,
                overlap: 800
            })
        );
        assert_eq!(
            ChunkConfig::new(800, 900),
            Err(ChunkConfigError::OverlapTooLarge {
                size: 800,
                overlap: 900
            })
        );
        assert!(ChunkConfig::new(1, 0).is_ok());
    }

    /// A struct literal bypasses validation; the chunker must still terminate.
    #[test]
    fn an_unvalidated_zero_window_yields_no_chunks() {
        assert!(
            chunk(
                "hello",
                ChunkConfig {
                    size: 0,
                    overlap: 0
                }
            )
            .is_empty()
        );
        assert_eq!(
            chunk(
                "hello",
                ChunkConfig {
                    size: 1,
                    overlap: 0
                }
            )
            .len(),
            5
        );
    }

    /// A struct literal whose overlap exceeds the window would underflow
    /// `size - overlap`; the step must stay at least one character so chunking
    /// terminates instead of panicking.
    #[test]
    fn an_unvalidated_overlap_above_the_size_still_chunks() {
        let config = ChunkConfig {
            size: 1,
            overlap: 5,
        };

        assert_eq!(config.step(), 1);

        let chunks = chunk("hello", config);

        assert_eq!(chunks, vec!["h", "e", "l", "l", "o"]);
    }
}
