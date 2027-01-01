//! Small helpers for reading `STRATA_*` / `NEMO_*` environment toggles and numeric knobs.
//! Values are read on demand rather than cached globally so tests and per-request checks see live updates.

use std::str::FromStr;

/// True when `name` is set to `"1"` (default OFF).
#[inline]
pub fn flag(name: &str) -> bool {
    std::env::var(name).as_deref() == Ok("1")
}

/// True unless `name` is set to `"0"` (default ON).
#[inline]
pub fn flag_on(name: &str) -> bool {
    std::env::var(name).as_deref() != Ok("0")
}

/// True when `name` is present in the environment (regardless of value).
#[inline]
pub fn is_set(name: &str) -> bool {
    std::env::var_os(name).is_some()
}

/// Parse `name` into `T`, returning `None` if unset or unparseable.
#[inline]
pub fn parse<T: FromStr>(name: &str) -> Option<T> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

/// Parse `name` into `T`, falling back to `default` if unset or unparseable.
#[inline]
pub fn parse_or<T: FromStr>(name: &str, default: T) -> T {
    parse(name).unwrap_or(default)
}
