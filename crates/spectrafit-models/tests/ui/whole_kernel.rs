//! `kernel()` as it stands in the crate: it compiles outside too, so the failure of
//! `missing_arm.rs` comes from the missing arm.
#![allow(dead_code)]
use spectrafit_models::{KernelArgs, Model};
use spectrafit_types::{CoreError, ModelTypeStr};

// @kernel

fn main() {}
