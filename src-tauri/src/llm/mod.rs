pub mod anthropic;
#[cfg(test)]
mod antigravity_cli_probe;
pub mod anthropic_usage;
pub mod chat_completions;
pub mod citations;
pub mod claude_code_cli;
pub mod codex;
pub mod codex_models;
pub mod codex_usage;
pub mod debug;
pub mod openai_reasoning;
pub mod openrouter;
pub mod responses;
pub mod retry;
pub mod streaming;
pub mod think_tag_filter;
pub mod tool_references;
pub mod utf8_stream;
pub(crate) mod upstream_model;
pub mod web_search;

// Codex subscription endpoints use the CLI/app-server version.
// This stable baseline supports GPT-6.2 when automatic tracking is unavailable.
pub(crate) const CODEX_CLIENT_VERSION: &str = "0.172.0";

/// Normalize historical tool call arguments before replaying them to an
/// OpenAI-shaped endpoint. Strict servers (vLLM-based providers such as
/// MiMo) run `json.loads` on `function.arguments` and reject the whole
/// request when it is not valid JSON, so empty or malformed strings are
/// replaced with `{}`. Valid JSON is returned as-is, byte for byte.
pub(crate) fn normalize_tool_call_arguments<'a>(tool_name: &str, arguments: &'a str) -> &'a str {
    if arguments.trim().is_empty() {
        return "{}";
    }
    if serde_json::from_str::<serde_json::Value>(arguments).is_ok() {
        return arguments;
    }
    eprintln!(
        "[LLM] Replacing malformed tool call arguments for '{}' with {{}} before replay",
        tool_name
    );
    "{}"
}

#[cfg(test)]
mod tests {
    use super::{normalize_tool_call_arguments, CODEX_CLIENT_VERSION};

    #[test]
    fn codex_baseline_supports_gpt_6_2() {
        let baseline = semver::Version::parse(CODEX_CLIENT_VERSION).unwrap();
        assert!(baseline >= semver::Version::new(0, 166, 0));
    }

    #[test]
    fn empty_arguments_normalize_to_empty_object() {
        assert_eq!(normalize_tool_call_arguments("read", ""), "{}");
    }

    #[test]
    fn whitespace_arguments_normalize_to_empty_object() {
        assert_eq!(normalize_tool_call_arguments("read", " \n\t "), "{}");
    }

    #[test]
    fn valid_json_arguments_pass_through_unchanged() {
        let arguments = "{\"b\": 1,  \"a\":\t\"x\"}";
        let normalized = normalize_tool_call_arguments("read", arguments);
        assert_eq!(normalized, arguments);
        assert!(std::ptr::eq(normalized, arguments));
    }

    #[test]
    fn malformed_arguments_normalize_to_empty_object() {
        assert_eq!(normalize_tool_call_arguments("read", "{\"path\":"), "{}");
    }
}
