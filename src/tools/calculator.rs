//! The built-in `calculator` tool.
//!
//! The parser is a hand-written recursive descent over `&str`: `+ - * /`,
//! parentheses, unary minus, decimal numbers and whitespace. No `eval`, no
//! shell, no regex. Every failure is a [`CalcError`] and recursion is capped, so
//! hostile input cannot panic the process.

use std::fmt;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::context::ExecutionContext;
use crate::tool::{Tool, ToolError, tool_definition};

/// Nesting allowed before the parser gives up. Every nested parenthesis and
/// every unary minus costs one level, so a ten-thousand-character run of `(`
/// stops here instead of overflowing the stack.
const MAX_DEPTH: usize = 64;

#[derive(Debug, PartialEq, Eq)]
enum CalcError {
    Empty,
    UnexpectedEnd,
    UnexpectedCharacter(char),
    UnclosedParenthesis,
    DivisionByZero,
    NotFinite,
    TooDeep,
}

impl fmt::Display for CalcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CalcError::Empty => f.write_str("empty expression"),
            CalcError::UnexpectedEnd => f.write_str("unexpected end of expression"),
            CalcError::UnexpectedCharacter(character) => {
                write!(f, "unexpected character {character:?}")
            }
            CalcError::UnclosedParenthesis => f.write_str("unclosed parenthesis"),
            CalcError::DivisionByZero => f.write_str("division by zero"),
            CalcError::NotFinite => f.write_str("result is not finite"),
            CalcError::TooDeep => f.write_str("expression is too deeply nested"),
        }
    }
}

impl std::error::Error for CalcError {}

/// The argument struct is the schema: no hand-written properties, no field doc
/// comment, so `expression` is exactly `{"type":"string"}` on the wire.
#[derive(Deserialize, JsonSchema)]
pub struct CalculatorArgs {
    pub expression: String,
}

pub struct Calculator;

impl Tool for Calculator {
    fn name(&self) -> &str {
        "calculator"
    }

    fn description(&self) -> &str {
        "Evaluate an arithmetic expression"
    }

    fn definition(&self) -> Value {
        tool_definition::<CalculatorArgs>(self.name(), self.description())
    }

    fn run(&self, _ctx: &ExecutionContext, args: &Value) -> Result<String, ToolError> {
        let CalculatorArgs { expression } =
            serde_json::from_value(args.clone()).map_err(|error| ToolError::InvalidArguments {
                message: error.to_string(),
            })?;

        let value = evaluate(&expression).map_err(|error| ToolError::Evaluation {
            message: error.to_string(),
        })?;

        // `f64`'s `Display` is the shortest decimal that round-trips and never
        // appends `.0`, so `1234*5678` renders as `7006652`.
        Ok(value.to_string())
    }
}

/// Evaluates a whole expression, rejecting anything left over.
fn evaluate(expression: &str) -> Result<f64, CalcError> {
    let characters: Vec<char> = expression.chars().collect();
    let mut parser = Parser {
        characters: &characters,
        index: 0,
    };

    parser.skip_whitespace();

    if parser.peek().is_none() {
        return Err(CalcError::Empty);
    }

    let value = parser.expression(0)?;
    parser.skip_whitespace();

    match parser.peek() {
        None if value.is_finite() => Ok(value),
        None => Err(CalcError::NotFinite),
        Some(character) => Err(CalcError::UnexpectedCharacter(character)),
    }
}

struct Parser<'a> {
    characters: &'a [char],
    index: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<char> {
        self.characters.get(self.index).copied()
    }

    fn bump(&mut self) {
        self.index += 1;
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(character) if character.is_whitespace()) {
            self.bump();
        }
    }

    fn expression(&mut self, depth: usize) -> Result<f64, CalcError> {
        let mut value = self.term(depth)?;

        loop {
            self.skip_whitespace();

            match self.peek() {
                Some('+') => {
                    self.bump();
                    value += self.term(depth)?;
                }
                Some('-') => {
                    self.bump();
                    value -= self.term(depth)?;
                }
                _ => return Ok(value),
            }
        }
    }

    fn term(&mut self, depth: usize) -> Result<f64, CalcError> {
        let mut value = self.factor(depth)?;

        loop {
            self.skip_whitespace();

            match self.peek() {
                Some('*') => {
                    self.bump();
                    value *= self.factor(depth)?;
                }
                Some('/') => {
                    self.bump();

                    let divisor = self.factor(depth)?;

                    if divisor == 0.0 {
                        return Err(CalcError::DivisionByZero);
                    }

                    value /= divisor;
                }
                _ => return Ok(value),
            }
        }
    }

    fn factor(&mut self, depth: usize) -> Result<f64, CalcError> {
        self.skip_whitespace();

        match self.peek() {
            Some('-') => {
                self.bump();
                Ok(-self.factor(descend(depth)?)?)
            }
            _ => self.primary(depth),
        }
    }

    fn primary(&mut self, depth: usize) -> Result<f64, CalcError> {
        self.skip_whitespace();

        match self.peek() {
            None => Err(CalcError::UnexpectedEnd),
            Some('(') => {
                self.bump();

                let value = self.expression(descend(depth)?)?;

                match self.peek() {
                    Some(')') => {
                        self.bump();
                        Ok(value)
                    }
                    None => Err(CalcError::UnclosedParenthesis),
                    Some(character) => Err(CalcError::UnexpectedCharacter(character)),
                }
            }
            Some(character) if character.is_ascii_digit() || character == '.' => self.number(),
            Some(character) => Err(CalcError::UnexpectedCharacter(character)),
        }
    }

    /// Accepts ASCII digits with at most one `.`. A second dot is left for the
    /// caller, which reports it as an unexpected character.
    fn number(&mut self) -> Result<f64, CalcError> {
        let start = self.index;
        let mut digits = 0;
        let mut dots = 0;

        while let Some(character) = self.peek() {
            if character.is_ascii_digit() {
                digits += 1;
                self.bump();
            } else if character == '.' && dots == 0 {
                dots += 1;
                self.bump();
            } else {
                break;
            }
        }

        if digits == 0 {
            return Err(match self.peek() {
                Some(character) => CalcError::UnexpectedCharacter(character),
                None => CalcError::UnexpectedEnd,
            });
        }

        let text: String = self.characters[start..self.index].iter().collect();

        // The scanner only consumes ASCII digits and one dot, so this parse
        // cannot fail while `digits > 0`; the arm exists because `parse` returns
        // a `Result` and no path may panic.
        text.parse::<f64>().map_err(|_| CalcError::UnexpectedEnd)
    }
}

fn descend(depth: usize) -> Result<usize, CalcError> {
    if depth >= MAX_DEPTH {
        return Err(CalcError::TooDeep);
    }

    Ok(depth + 1)
}
