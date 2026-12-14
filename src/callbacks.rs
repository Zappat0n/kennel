//! Hooks around a tool call: refusal before it runs, and a cap on what it returns.
//!
//! The loop owns one [`ToolCallbacks`] value, so a run can be widened without a
//! second dispatch path. Two implementations ship: [`TruncateResults`], the
//! default, which does nothing but bound an oversized observation, and
//! [`Approval`], which asks the operator before a named tool runs.
//!
//! A refusal is not a failure of the run. [`ToolDecision::Deny`] carries the text
//! the model receives instead of a result, so a denied call is an observation the
//! model can read and recover from — the same shape as a tool error (FR-601,
//! FR-604).

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Write};

use serde_json::Value;

/// The call a hook sees: its name and its parsed arguments, borrowed for the call.
#[derive(Clone, Copy)]
pub struct ToolCall<'a> {
    pub name: &'a str,
    pub arguments: &'a Value,
}

/// What to do with a call [`ToolCallbacks::before_tool`] was handed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolDecision {
    Run,
    /// The tool never executes. The text is the observation the model receives
    /// and the line the CLI displays, but `after_tool` may still rewrite it like
    /// any other observation.
    Deny(String),
}

/// The hooks a run installs. Both default to "do nothing", so an implementor
/// only writes the half it cares about.
///
/// `&self` rather than `&mut self` is deliberate: the CLI's [`Approval`] keeps
/// its streams in `RefCell`s, and the loop holds the callbacks behind one shared
/// reference for the whole run.
pub trait ToolCallbacks {
    fn before_tool(&self, _call: ToolCall<'_>) -> ToolDecision {
        ToolDecision::Run
    }

    fn after_tool(&self, _call: ToolCall<'_>, observation: String) -> String {
        observation
    }
}

/// The most bytes of one observation the model is shown, the truncation marker
/// included. A tool that reads a whole file would otherwise spend a run's
/// context on one result.
pub const MAX_TOOL_RESULT_BYTES: usize = 64 * 1024;

/// Appended to a capped observation, with a leading newline so it reads as its
/// own line rather than as part of the last one.
pub const TRUNCATION_MARKER: &str = "\n… [truncated]";

/// Caps one observation. The cap counts the marker, so the head and
/// [`TRUNCATION_MARKER`] together are at most [`MAX_TOOL_RESULT_BYTES`] — the same
/// rule as `text::capped_line`, where the cap is the whole returned text rather
/// than the part before the ellipsis. A multi-byte character cut by the cap is
/// backed out of rather than split, so the result is always valid UTF-8.
pub fn truncate_result(observation: String) -> String {
    if observation.len() <= MAX_TOOL_RESULT_BYTES {
        return observation;
    }

    let mut end = MAX_TOOL_RESULT_BYTES - TRUNCATION_MARKER.len();

    while !observation.is_char_boundary(end) {
        end -= 1;
    }

    let mut truncated = observation;

    truncated.truncate(end);
    truncated.push_str(TRUNCATION_MARKER);

    truncated
}

/// The default: nothing before the call, a cap after it.
pub struct TruncateResults;

impl ToolCallbacks for TruncateResults {
    fn after_tool(&self, _call: ToolCall<'_>, observation: String) -> String {
        truncate_result(observation)
    }
}

/// The opt-in approval prompt: a name in the gate stops the run at stdin before
/// the tool executes.
///
/// It gates only what it is given. A name that is not listed never prompts, and a
/// name no tool carries is never consulted, so `--approve` narrows a run rather
/// than granting anything.
pub struct Approval {
    gated: BTreeSet<String>,
    input: RefCell<Box<dyn BufRead>>,
    output: RefCell<Box<dyn Write>>,
}

impl Approval {
    /// The CLI's instance: the gate reads the operator's terminal and the prompt
    /// goes to stderr, so stdout stays the run's output.
    pub fn new(names: impl IntoIterator<Item = String>) -> Self {
        Self::with_io(
            names,
            Box::new(BufReader::new(std::io::stdin())),
            Box::new(std::io::stderr()),
        )
    }

    /// The same gate over caller-supplied streams, so a test can answer the
    /// prompt and read it back without a terminal.
    pub fn with_io(
        names: impl IntoIterator<Item = String>,
        input: Box<dyn BufRead>,
        output: Box<dyn Write>,
    ) -> Self {
        Approval {
            gated: names.into_iter().collect(),
            input: RefCell::new(input),
            output: RefCell::new(output),
        }
    }

    /// Asks one question and answers it. Only `y` or `yes`, in any case, approves
    /// and everything else — an empty line, `n`, EOF, a read error — denies, so a
    /// stream that ends is never mistaken for consent. A prompt that cannot be
    /// written denies for the same reason: it fails closed.
    fn approve(&self, call: ToolCall<'_>) -> bool {
        {
            let mut output = self.output.borrow_mut();

            if write!(output, "approve {} {}? [y/N] ", call.name, call.arguments)
                .and_then(|()| output.flush())
                .is_err()
            {
                return false;
            }
        }

        let mut line = String::new();

        match self.input.borrow_mut().read_line(&mut line) {
            Ok(0) | Err(_) => false,
            Ok(_) => matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes"),
        }
    }
}

impl ToolCallbacks for Approval {
    fn before_tool(&self, call: ToolCall<'_>) -> ToolDecision {
        if !self.gated.contains(call.name) {
            return ToolDecision::Run;
        }

        if self.approve(call) {
            return ToolDecision::Run;
        }

        ToolDecision::Deny("denied by operator".to_owned())
    }

    fn after_tool(&self, _call: ToolCall<'_>, observation: String) -> String {
        truncate_result(observation)
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use serde_json::json;

    use super::*;

    /// The prompt sink: a shared buffer the test reads after the gate wrote to it.
    #[derive(Clone)]
    struct SharedWriter(Rc<RefCell<Vec<u8>>>);

    impl Write for SharedWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.borrow_mut().extend_from_slice(buf);

            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// A gate over the given names whose answer is `input`, plus the buffer its
    /// prompt lands in.
    fn approval(gated: &[&str], input: &str) -> (Approval, Rc<RefCell<Vec<u8>>>) {
        let written = Rc::new(RefCell::new(Vec::new()));

        let approval = Approval::with_io(
            gated.iter().map(|name| (*name).to_owned()),
            Box::new(std::io::Cursor::new(input.as_bytes().to_vec())),
            Box::new(SharedWriter(Rc::clone(&written))),
        );

        (approval, written)
    }

    fn probe() -> Value {
        json!({"x": 1})
    }

    fn call<'a>(arguments: &'a Value) -> ToolCall<'a> {
        ToolCall {
            name: "probe",
            arguments,
        }
    }

    fn prompt(written: &Rc<RefCell<Vec<u8>>>) -> String {
        String::from_utf8(written.borrow().clone()).expect("the prompt is UTF-8")
    }

    /// Exactly the cap is under the limit, so it is returned untouched.
    #[test]
    fn an_observation_at_the_cap_is_returned_whole() {
        let observation = "x".repeat(MAX_TOOL_RESULT_BYTES);

        assert_eq!(truncate_result(observation.clone()), observation);
    }

    /// One byte over keeps the head that fits beside the marker and says it cut
    /// the rest; the returned text is still within the cap.
    #[test]
    fn an_observation_over_the_cap_keeps_the_cap_and_the_marker() {
        let budget = MAX_TOOL_RESULT_BYTES - TRUNCATION_MARKER.len();
        let observation = "x".repeat(MAX_TOOL_RESULT_BYTES + 1);
        let truncated = truncate_result(observation);

        assert_eq!(
            truncated,
            format!("{}{TRUNCATION_MARKER}", "x".repeat(budget))
        );
        assert!(truncated.len() <= MAX_TOOL_RESULT_BYTES);
    }

    /// A cap that lands inside a multi-byte character backs up to the previous
    /// boundary instead of splitting the character.
    #[test]
    fn a_cut_inside_a_character_backs_up_to_a_boundary() {
        let budget = MAX_TOOL_RESULT_BYTES - TRUNCATION_MARKER.len();
        let mut observation = "a".repeat(budget - 1);
        observation.push('é');
        observation.push_str(&"z".repeat(TRUNCATION_MARKER.len()));

        let truncated = truncate_result(observation);

        assert_eq!(
            truncated,
            format!("{}{TRUNCATION_MARKER}", "a".repeat(budget - 1))
        );
        assert!(truncated.len() <= MAX_TOOL_RESULT_BYTES);
    }

    /// A tool outside the gate is not the operator's business: no prompt, no read.
    #[test]
    fn an_unlisted_tool_runs_without_a_prompt() {
        let (approval, written) = approval(&["delete_file"], "n\n");
        let arguments = probe();

        assert_eq!(approval.before_tool(call(&arguments)), ToolDecision::Run);
        assert_eq!(prompt(&written), "");
    }

    /// The prompt is the tool's name and its compact arguments, so the operator
    /// approves the call it actually is.
    #[test]
    fn a_listed_tool_prompts_with_its_name_and_arguments() {
        let (approval, written) = approval(&["probe"], "y\n");
        let arguments = probe();

        assert_eq!(approval.before_tool(call(&arguments)), ToolDecision::Run);
        assert_eq!(prompt(&written), "approve probe {\"x\":1}? [y/N] ");
    }

    #[test]
    fn y_and_yes_in_any_case_approve() {
        for input in ["y\n", "Y\n", "yes\n", "YES\n"] {
            let (approval, _) = approval(&["probe"], input);
            let arguments = probe();

            assert_eq!(
                approval.before_tool(call(&arguments)),
                ToolDecision::Run,
                "input {input:?}"
            );
        }
    }

    /// Everything that is not a yes denies, and EOF is a denial rather than a
    /// wait: a closed stdin must never read as consent.
    #[test]
    fn n_an_empty_line_and_eof_deny() {
        for input in ["n\n", "\n", ""] {
            let (approval, _) = approval(&["probe"], input);
            let arguments = probe();

            assert_eq!(
                approval.before_tool(call(&arguments)),
                ToolDecision::Deny("denied by operator".to_owned()),
                "input {input:?}"
            );
        }
    }

    /// The gate caps a result like the default does: approval is not a second
    /// answer to how much of an observation the model sees.
    #[test]
    fn after_tool_truncates_a_one_megabyte_result() {
        let (approval, _) = approval(&[], "");
        let arguments = probe();
        let huge = "x".repeat(1024 * 1024);

        let observation = approval.after_tool(call(&arguments), huge.clone());

        assert_eq!(observation, truncate_result(huge));
        assert!(observation.len() < 1024 * 1024);
        assert!(observation.ends_with(TRUNCATION_MARKER));
    }
}
