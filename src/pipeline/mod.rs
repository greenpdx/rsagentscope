//! Pipeline module for multi-agent orchestration
//!
//! This module provides:
//! - `MsgHub` for message routing between agents
//! - Pipeline operators for composing agent workflows
//! - Support for sequential, parallel, and conditional execution

mod hub;
mod operators;

pub use hub::{MsgHub, MsgHubBuilder, Participant};
pub use operators::{
    Branch, BranchCondition, Combiner, ForEach, IfElse, Loop, LoopCondition, Parallel, Pipeline,
    PipelineOperator, Sequential,
};
