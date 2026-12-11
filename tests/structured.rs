//! T-v03-06: the `final_answer` tool that carries a run's structured output.
//!
//! The schema is the contract: a payload it accepts comes back as its own
//! compact JSON, and anything it rejects is an evaluation error naming the
//! keyword that failed, which the model receives as an observation and may
//! retry. The definition test pins the schema to the fixture byte for byte, so
//! the wire cannot drift from what `--output` reads.

use kennel::context::ExecutionContext;
use kennel::tool::{Tool, ToolError};
use kennel::tools::final_answer::FinalAnswer;
use serde_json::{Value, json};

const SCHEMA: &str = include_str!("fixtures/sentiment.schema.json");

fn schema() -> Value {
    serde_json::from_str(SCHEMA).expect("the fixture is a JSON Schema object")
}

fn tool() -> FinalAnswer {
    FinalAnswer::new(schema()).expect("the fixture schema compiles")
}

fn run(args: Value) -> Result<String, ToolError> {
    tool().run(&ExecutionContext::new("test"), &args)
}

fn evaluation_error(args: Value) -> String {
    match run(args) {
        Err(ToolError::Evaluation { message }) => message,
        other => panic!("expected an evaluation error, got {other:?}"),
    }
}

#[test]
fn a_valid_payload_returns_the_same_compact_json() {
    let args = json!({"sentiment": "positive", "confidence": 0.92});

    assert_eq!(
        run(args.clone()).expect("the payload matches the schema"),
        args.to_string()
    );

    // Field order is the caller's, not the schema's: the answer is the document
    // the model wrote, compacted.
    assert_eq!(
        run(json!({"confidence": 0.5, "sentiment": "neutral"})).expect("the payload matches"),
        r#"{"confidence":0.5,"sentiment":"neutral"}"#
    );
}

#[test]
fn a_missing_required_field_is_an_evaluation_error_naming_it() {
    let message = evaluation_error(json!({"sentiment": "positive"}));

    assert!(
        message.contains(r#""confidence" is a required property"#),
        "message: {message}"
    );
}

#[test]
fn a_wrong_type_is_an_evaluation_error_naming_the_problem() {
    let message = evaluation_error(json!({"sentiment": "positive", "confidence": "high"}));

    assert!(
        message.contains(r#""high" is not of type "number""#),
        "message: {message}"
    );
}

#[test]
fn an_out_of_enum_value_is_an_evaluation_error_listing_the_choices() {
    let message = evaluation_error(json!({"sentiment": "happy", "confidence": 0.5}));

    assert!(
        message.contains(r#""happy" is not one of"#),
        "message: {message}"
    );
    assert!(message.contains(r#""positive""#), "message: {message}");
}

#[test]
fn a_number_above_the_maximum_is_an_evaluation_error() {
    let message = evaluation_error(json!({"sentiment": "positive", "confidence": 2}));

    assert!(
        message.contains("greater than the maximum of 1"),
        "message: {message}"
    );
}

#[test]
fn the_definition_carries_the_schema_verbatim() {
    let definition = tool().definition();

    assert_eq!(definition["type"], "function");
    assert_eq!(definition["function"]["name"], "final_answer");
    assert_eq!(
        definition["function"]["description"],
        "Return the final structured answer matching the required schema."
    );
    assert_eq!(definition["function"]["parameters"], schema());
}
