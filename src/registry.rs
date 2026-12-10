//! The one lookup path: a name-keyed registry with an optional allowlist.
//!
//! Registration and resolution are the same map, so a name that is registered
//! and not allowlisted is a distinct failure from a name that was never
//! registered. [`ToolRegistry::get`] is the only way to reach a [`Tool`]: the
//! `tool` subcommands and, from T-v02-03, the agent loop all go through it.
//!
//! Every ordered output comes from a [`BTreeMap`] or a [`BTreeSet`], so the
//! proof lines in `docs/tasks.md` do not depend on a hash seed.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use crate::context::ExecutionContext;
use crate::tool::{Tool, ToolError};

pub struct ToolRegistry {
    tools: BTreeMap<String, Box<dyn Tool>>,
    /// `None` leaves every registered tool callable; `Some(empty)` leaves none.
    allowlist: Option<BTreeSet<String>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self {
            tools: BTreeMap::new(),
            allowlist: None,
        }
    }

    /// `names` is the exact set the run was given. An empty iterator means
    /// nothing is callable, which is not the same as [`ToolRegistry::new`].
    pub fn with_allowlist<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            tools: BTreeMap::new(),
            allowlist: Some(names.into_iter().map(Into::into).collect()),
        }
    }

    /// Rejects a blank or duplicate name. The first tool registered under a
    /// name is kept: a second one is an error, never a silent replacement.
    pub fn register(&mut self, tool: Box<dyn Tool>) -> Result<(), ToolError> {
        let name = tool.name().to_owned();

        if name.trim().is_empty() {
            return Err(ToolError::InvalidName { name });
        }

        if self.tools.contains_key(&name) {
            return Err(ToolError::Duplicate { name });
        }

        self.tools.insert(name, tool);

        Ok(())
    }

    /// The single resolution path. A registered name outside the allowlist is
    /// not resolvable, exactly as if it had never been registered — except for
    /// the error, which says which of the two it is.
    pub fn get(&self, name: &str) -> Result<&dyn Tool, ToolError> {
        let tool = self.tools.get(name).ok_or_else(|| self.unknown(name))?;

        if let Some(allowlist) = &self.allowlist
            && !allowlist.contains(name)
        {
            return Err(ToolError::NotAllowed {
                name: name.to_owned(),
            });
        }

        Ok(tool.as_ref())
    }

    /// `(name, description)` for the callable tools, in name order.
    pub fn list(&self) -> Vec<(&str, &str)> {
        self.callable()
            .map(|(name, tool)| (name.as_str(), tool.description()))
            .collect()
    }

    /// The wire definitions for the callable tools, in name order.
    pub fn definitions(&self) -> Vec<Value> {
        self.callable().map(|(_, tool)| tool.definition()).collect()
    }

    /// The one dispatch path. Every caller — `kennel tool run`, `kennel ask`
    /// and, from T-v03-04, the agent loop — comes through here with the run's
    /// context, so a local tool and an MCP proxy are called the same way.
    pub fn run(
        &self,
        name: &str,
        ctx: &ExecutionContext,
        args: &Value,
    ) -> Result<String, ToolError> {
        self.get(name)?.run(ctx, args)
    }

    /// The number of registrations, allowlisted or not. The callable count is
    /// [`ToolRegistry::list`]'s length, which is a different question.
    pub fn len(&self) -> usize {
        self.tools.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// `BTreeMap::iter` is already in name order; the filter is the allowlist.
    fn callable(&self) -> impl Iterator<Item = (&String, &Box<dyn Tool>)> {
        self.tools.iter().filter(|(name, _)| match &self.allowlist {
            Some(allowlist) => allowlist.contains(name.as_str()),
            None => true,
        })
    }

    /// The message names every registration, not just the callable ones: a
    /// name filtered by the allowlist is still registered, and the reader is
    /// told what exists rather than what this run happens to expose.
    fn unknown(&self, name: &str) -> ToolError {
        ToolError::UnknownTool {
            name: name.to_owned(),
            available: self.tools.keys().cloned().collect(),
        }
    }
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}
