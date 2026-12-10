//! The built-in `current_time` tool.
//!
//! The zone is explicit and comes from the caller, never from the machine's
//! local zone: a model running on a server in one region should not be told the
//! server's wall clock when it asked for a named zone. The formatter is pure so
//! a test can pass a fixed instant.

use chrono::{DateTime, SecondsFormat, Utc};
use chrono_tz::Tz;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::context::ExecutionContext;
use crate::tool::{Tool, ToolError, tool_definition};

#[derive(Deserialize, JsonSchema)]
pub struct CurrentTimeArgs {
    pub timezone: String,
}

pub struct CurrentTime;

impl Tool for CurrentTime {
    fn name(&self) -> &str {
        "current_time"
    }

    fn description(&self) -> &str {
        "Current time in an IANA timezone"
    }

    fn definition(&self) -> Value {
        tool_definition::<CurrentTimeArgs>(self.name(), self.description())
    }

    fn run(&self, _ctx: &ExecutionContext, args: &Value) -> Result<String, ToolError> {
        let CurrentTimeArgs { timezone } =
            serde_json::from_value(args.clone()).map_err(|error| ToolError::InvalidArguments {
                message: error.to_string(),
            })?;

        let zone: Tz = timezone.parse().map_err(|_| ToolError::Evaluation {
            message: format!("unknown timezone '{timezone}'"),
        })?;

        Ok(format(Utc::now(), zone))
    }
}

/// `<RFC 3339 with the zone's offset> <IANA name>`, one line.
///
/// The offset is always written (`+01:00`, `+00:00`), never `Z`: the reader
/// asked for a zone, and a literal `Z` would throw the zone away.
fn format(now: DateTime<Utc>, zone: Tz) -> String {
    let local = now.with_timezone(&zone);

    format!(
        "{} {}",
        local.to_rfc3339_opts(SecondsFormat::Secs, false),
        zone.name()
    )
}

#[cfg(test)]
mod tests {
    use chrono::TimeZone;

    use super::*;

    fn instant() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 10, 15, 4, 5)
            .single()
            .expect("the fixed instant is valid")
    }

    #[test]
    fn the_same_instant_renders_in_each_zone() {
        assert_eq!(
            format(instant(), chrono_tz::UTC),
            "2026-12-10T15:04:05+00:00 UTC"
        );
        assert_eq!(
            format(instant(), chrono_tz::Europe::Paris),
            "2026-12-10T16:04:05+01:00 Europe/Paris"
        );
        assert_eq!(
            format(instant(), chrono_tz::America::New_York),
            "2026-12-10T10:04:05-05:00 America/New_York"
        );
    }

    #[test]
    fn a_dst_date_renders_the_summer_offset() {
        let summer = Utc
            .with_ymd_and_hms(2026, 7, 1, 12, 0, 0)
            .single()
            .expect("the fixed instant is valid");

        assert_eq!(
            format(summer, chrono_tz::Europe::Paris),
            "2026-07-01T14:00:00+02:00 Europe/Paris"
        );
    }

    #[test]
    fn an_unknown_zone_is_a_typed_error() {
        let message = match CurrentTime.run(
            &ExecutionContext::new("test"),
            &serde_json::json!({ "timezone": "Mars/Base" }),
        ) {
            Err(ToolError::Evaluation { message }) => message,
            other => panic!("expected an evaluation error, got {other:?}"),
        };

        assert_eq!(message, "unknown timezone 'Mars/Base'");
    }

    #[test]
    fn the_zone_is_explicit_and_never_the_machine_zone() {
        // UTC and Paris differ by an hour on this instant; a formatter that
        // ignored the argument could not produce both lines.
        assert_ne!(
            format(instant(), chrono_tz::UTC),
            format(instant(), chrono_tz::Europe::Paris)
        );
    }
}
