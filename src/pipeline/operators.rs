//! Pipeline operators for composing agent workflows
//!
//! This module provides operators for building complex agent pipelines:
//! - `Sequential`: Run agents one after another
//! - `Parallel`: Run agents concurrently
//! - `IfElse`: Conditional branching
//! - `Loop`: Repeat until condition
//! - `Branch`: Multi-way branching
//! - `ForEach`: Apply to multiple inputs

use async_trait::async_trait;
use futures::future::join_all;
use std::sync::Arc;
use tokio::sync::RwLock;

use crate::agent::Agent;
use crate::error::{Error, Result};
use crate::message::Message;

/// Trait for pipeline operators
#[async_trait]
pub trait PipelineOperator: Send + Sync {
    /// Execute the pipeline with an input message
    async fn execute(&self, input: Message) -> Result<Message>;

    /// Get a description of the operator
    fn describe(&self) -> String;
}

/// A complete pipeline that can be executed
pub struct Pipeline {
    /// Pipeline name
    pub name: String,
    /// The root operator
    operator: Box<dyn PipelineOperator>,
}

impl Pipeline {
    /// Create a new pipeline
    pub fn new(name: impl Into<String>, operator: impl PipelineOperator + 'static) -> Self {
        Self {
            name: name.into(),
            operator: Box::new(operator),
        }
    }

    /// Execute the pipeline
    pub async fn execute(&self, input: Message) -> Result<Message> {
        self.operator.execute(input).await
    }

    /// Get pipeline description
    pub fn describe(&self) -> String {
        format!("Pipeline '{}': {}", self.name, self.operator.describe())
    }
}

/// Sequential operator - runs agents one after another
///
/// The output of each agent becomes the input to the next.
pub struct Sequential {
    /// Name of this sequence
    name: String,
    /// Agents to run in sequence
    agents: Vec<Arc<RwLock<Box<dyn Agent>>>>,
    /// Agent names for description
    names: Vec<String>,
}

impl Sequential {
    /// Create a new sequential operator
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            agents: Vec::new(),
            names: Vec::new(),
        }
    }

    /// Add an agent to the sequence
    pub fn then(mut self, name: impl Into<String>, agent: Box<dyn Agent>) -> Self {
        self.names.push(name.into());
        self.agents.push(Arc::new(RwLock::new(agent)));
        self
    }

    /// Add multiple agents
    pub fn then_all(mut self, agents: Vec<(String, Box<dyn Agent>)>) -> Self {
        for (name, agent) in agents {
            self.names.push(name);
            self.agents.push(Arc::new(RwLock::new(agent)));
        }
        self
    }
}

#[async_trait]
impl PipelineOperator for Sequential {
    async fn execute(&self, input: Message) -> Result<Message> {
        let mut current = input;

        for (i, agent) in self.agents.iter().enumerate() {
            let mut agent_guard = agent.write().await;
            current = agent_guard.run(current).await.map_err(|e| {
                Error::Agent(format!("Sequential step {} ({}) failed: {}", i, self.names[i], e))
            })?;
        }

        Ok(current)
    }

    fn describe(&self) -> String {
        format!("Sequential[{}]: {}", self.name, self.names.join(" -> "))
    }
}

/// Parallel operator - runs agents concurrently
///
/// All agents receive the same input and produce separate outputs.
pub struct Parallel {
    /// Name of this parallel group
    name: String,
    /// Agents to run in parallel
    agents: Vec<Arc<RwLock<Box<dyn Agent>>>>,
    /// Agent names
    names: Vec<String>,
    /// How to combine results
    combiner: Combiner,
}

/// How to combine parallel results
#[derive(Debug, Clone, Copy)]
pub enum Combiner {
    /// Return all results concatenated
    Concat,
    /// Return first successful result
    First,
    /// Return all results as JSON array
    JsonArray,
    /// Return results with agent names
    Named,
}

impl Parallel {
    /// Create a new parallel operator
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            agents: Vec::new(),
            names: Vec::new(),
            combiner: Combiner::Concat,
        }
    }

    /// Add an agent to run in parallel
    pub fn add(mut self, name: impl Into<String>, agent: Box<dyn Agent>) -> Self {
        self.names.push(name.into());
        self.agents.push(Arc::new(RwLock::new(agent)));
        self
    }

    /// Set the combiner
    pub fn with_combiner(mut self, combiner: Combiner) -> Self {
        self.combiner = combiner;
        self
    }

    /// Combine results based on combiner type
    fn combine_results(&self, results: Vec<(String, Result<Message>)>) -> Result<Message> {
        let successful: Vec<(String, Message)> = results
            .into_iter()
            .filter_map(|(name, r)| r.ok().map(|m| (name, m)))
            .collect();

        if successful.is_empty() {
            return Err(Error::Agent("All parallel agents failed".to_string()));
        }

        match self.combiner {
            Combiner::First => Ok(successful.into_iter().next().unwrap().1),
            Combiner::Concat => {
                let combined: String = successful
                    .iter()
                    .map(|(_, m)| m.text())
                    .collect::<Vec<_>>()
                    .join("\n\n");
                Ok(Message::assistant(combined))
            }
            Combiner::JsonArray => {
                let array: Vec<serde_json::Value> = successful
                    .iter()
                    .map(|(_, m)| serde_json::json!({"content": m.text()}))
                    .collect();
                Ok(Message::assistant(serde_json::to_string_pretty(&array).unwrap()))
            }
            Combiner::Named => {
                let combined: String = successful
                    .iter()
                    .map(|(name, m)| format!("[{}]: {}", name, m.text()))
                    .collect::<Vec<_>>()
                    .join("\n\n");
                Ok(Message::assistant(combined))
            }
        }
    }
}

#[async_trait]
impl PipelineOperator for Parallel {
    async fn execute(&self, input: Message) -> Result<Message> {
        let futures: Vec<_> = self
            .agents
            .iter()
            .zip(self.names.iter())
            .map(|(agent, name)| {
                let agent = agent.clone();
                let input = input.clone();
                let name = name.clone();
                async move {
                    let mut agent_guard = agent.write().await;
                    let result = agent_guard.run(input).await;
                    (name, result)
                }
            })
            .collect();

        let results = join_all(futures).await;
        self.combine_results(results)
    }

    fn describe(&self) -> String {
        format!("Parallel[{}]: [{}]", self.name, self.names.join(", "))
    }
}

/// Condition function type for IfElse
pub type BranchCondition = Box<dyn Fn(&Message) -> bool + Send + Sync>;

/// Conditional branching operator
pub struct IfElse {
    /// Name
    name: String,
    /// Condition to evaluate
    condition: BranchCondition,
    /// Agent to run if condition is true
    if_true: Arc<RwLock<Box<dyn Agent>>>,
    /// Agent to run if condition is false
    if_false: Option<Arc<RwLock<Box<dyn Agent>>>>,
}

impl IfElse {
    /// Create a new conditional operator
    pub fn new(
        name: impl Into<String>,
        condition: impl Fn(&Message) -> bool + Send + Sync + 'static,
        if_true: Box<dyn Agent>,
    ) -> Self {
        Self {
            name: name.into(),
            condition: Box::new(condition),
            if_true: Arc::new(RwLock::new(if_true)),
            if_false: None,
        }
    }

    /// Add an else branch
    pub fn otherwise(mut self, agent: Box<dyn Agent>) -> Self {
        self.if_false = Some(Arc::new(RwLock::new(agent)));
        self
    }
}

#[async_trait]
impl PipelineOperator for IfElse {
    async fn execute(&self, input: Message) -> Result<Message> {
        if (self.condition)(&input) {
            let mut agent = self.if_true.write().await;
            agent.run(input).await
        } else if let Some(ref if_false) = self.if_false {
            let mut agent = if_false.write().await;
            agent.run(input).await
        } else {
            // No else branch, pass through
            Ok(input)
        }
    }

    fn describe(&self) -> String {
        format!("IfElse[{}]", self.name)
    }
}

/// Loop condition function type
pub type LoopCondition = Box<dyn Fn(&Message, usize) -> bool + Send + Sync>;

/// Loop operator - repeats until condition is false
pub struct Loop {
    /// Name
    name: String,
    /// Agent to run in the loop
    agent: Arc<RwLock<Box<dyn Agent>>>,
    /// Continue condition (message, iteration) -> should_continue
    condition: LoopCondition,
    /// Maximum iterations
    max_iterations: usize,
}

impl Loop {
    /// Create a new loop operator
    pub fn new(
        name: impl Into<String>,
        agent: Box<dyn Agent>,
        condition: impl Fn(&Message, usize) -> bool + Send + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            agent: Arc::new(RwLock::new(agent)),
            condition: Box::new(condition),
            max_iterations: 10,
        }
    }

    /// Create a loop that runs a fixed number of times
    pub fn times(name: impl Into<String>, agent: Box<dyn Agent>, count: usize) -> Self {
        Self::new(name, agent, move |_, i| i < count)
    }

    /// Set maximum iterations
    pub fn with_max_iterations(mut self, max: usize) -> Self {
        self.max_iterations = max;
        self
    }
}

#[async_trait]
impl PipelineOperator for Loop {
    async fn execute(&self, input: Message) -> Result<Message> {
        let mut current = input;
        let mut iteration = 0;

        while iteration < self.max_iterations && (self.condition)(&current, iteration) {
            let mut agent = self.agent.write().await;
            current = agent.run(current).await?;
            iteration += 1;
        }

        Ok(current)
    }

    fn describe(&self) -> String {
        format!("Loop[{}] (max {})", self.name, self.max_iterations)
    }
}

/// Multi-way branch condition
pub type MultiBranchCondition = Box<dyn Fn(&Message) -> usize + Send + Sync>;

/// Multi-way branching operator
pub struct Branch {
    /// Name
    name: String,
    /// Selector function returns index of branch to take
    selector: MultiBranchCondition,
    /// Branch agents
    branches: Vec<Arc<RwLock<Box<dyn Agent>>>>,
    /// Branch names
    branch_names: Vec<String>,
    /// Default branch index
    default: Option<usize>,
}

impl Branch {
    /// Create a new branch operator
    pub fn new(
        name: impl Into<String>,
        selector: impl Fn(&Message) -> usize + Send + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            selector: Box::new(selector),
            branches: Vec::new(),
            branch_names: Vec::new(),
            default: None,
        }
    }

    /// Add a branch
    pub fn branch(mut self, name: impl Into<String>, agent: Box<dyn Agent>) -> Self {
        self.branch_names.push(name.into());
        self.branches.push(Arc::new(RwLock::new(agent)));
        self
    }

    /// Set default branch index
    pub fn with_default(mut self, index: usize) -> Self {
        self.default = Some(index);
        self
    }
}

#[async_trait]
impl PipelineOperator for Branch {
    async fn execute(&self, input: Message) -> Result<Message> {
        let index = (self.selector)(&input);

        let branch_index = if index < self.branches.len() {
            index
        } else if let Some(default) = self.default {
            default
        } else {
            return Err(Error::Agent(format!(
                "Branch index {} out of range, no default set",
                index
            )));
        };

        let mut agent = self.branches[branch_index].write().await;
        agent.run(input).await
    }

    fn describe(&self) -> String {
        format!("Branch[{}]: [{}]", self.name, self.branch_names.join(", "))
    }
}

/// ForEach operator - applies an agent to multiple inputs
pub struct ForEach {
    /// Name
    name: String,
    /// Agent to apply
    agent: Arc<RwLock<Box<dyn Agent>>>,
    /// Whether to run in parallel
    parallel: bool,
}

impl ForEach {
    /// Create a new ForEach operator
    pub fn new(name: impl Into<String>, agent: Box<dyn Agent>) -> Self {
        Self {
            name: name.into(),
            agent: Arc::new(RwLock::new(agent)),
            parallel: false,
        }
    }

    /// Enable parallel execution
    pub fn parallel(mut self) -> Self {
        self.parallel = true;
        self
    }

    /// Execute on multiple inputs
    pub async fn execute_many(&self, inputs: Vec<Message>) -> Result<Vec<Message>> {
        if self.parallel {
            let futures: Vec<_> = inputs
                .into_iter()
                .map(|input| {
                    let agent = self.agent.clone();
                    async move {
                        let mut agent_guard = agent.write().await;
                        agent_guard.run(input).await
                    }
                })
                .collect();

            let results = join_all(futures).await;
            results.into_iter().collect()
        } else {
            let mut outputs = Vec::with_capacity(inputs.len());
            for input in inputs {
                let mut agent = self.agent.write().await;
                outputs.push(agent.run(input).await?);
            }
            Ok(outputs)
        }
    }
}

#[async_trait]
impl PipelineOperator for ForEach {
    async fn execute(&self, input: Message) -> Result<Message> {
        // For single input, just run once
        let mut agent = self.agent.write().await;
        agent.run(input).await
    }

    fn describe(&self) -> String {
        format!(
            "ForEach[{}] ({})",
            self.name,
            if self.parallel { "parallel" } else { "sequential" }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Tests would require mock agents
}
