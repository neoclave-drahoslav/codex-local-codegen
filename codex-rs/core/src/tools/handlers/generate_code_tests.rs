use super::*;
use pretty_assertions::assert_eq;
use serde_json::json;
use wiremock::Mock;
use wiremock::MockServer;
use wiremock::ResponseTemplate;
use wiremock::matchers::body_json;
use wiremock::matchers::header;
use wiremock::matchers::method;
use wiremock::matchers::path;

#[test]
fn env_value_configured_requires_non_empty_value() {
    assert!(!env_value_configured(None));
    assert!(!env_value_configured(Some("")));
    assert!(!env_value_configured(Some("  \t\n")));
    assert!(env_value_configured(Some("http://localhost:11434/v1")));
}

#[test]
fn build_user_prompt_includes_optional_context_and_language() {
    let prompt = build_user_prompt(&GenerateCodeArgs {
        instructions: "Create parse_csv(input: &str) -> Vec<Row>.".to_string(),
        context: Some("struct Row { cells: Vec<String> }".to_string()),
        language: Some("rust".to_string()),
    });

    assert_eq!(
        prompt,
        "Target language: rust\n\n\
Relevant existing context:\n\
struct Row { cells: Vec<String> }\n\n\
Instructions:\n\
Create parse_csv(input: &str) -> Vec<Row>.\n\n\
/no_think"
    );
}

#[test]
fn build_user_prompt_omits_absent_optional_fields() {
    let prompt = build_user_prompt(&GenerateCodeArgs {
        instructions: "Write a helper.".to_string(),
        context: None,
        language: None,
    });

    assert_eq!(prompt, "Instructions:\nWrite a helper.\n\n/no_think");
}

#[tokio::test]
async fn generate_code_posts_chat_completion_request_to_local_server() {
    let server = MockServer::start().await;
    let args = GenerateCodeArgs {
        instructions: "Return a function named add.".to_string(),
        context: Some("pub fn existing() {}".to_string()),
        language: Some("rust".to_string()),
    };

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(header("authorization", "Bearer local-token"))
        .and(body_json(json!({
            "model": "qwen2.5-coder:7b",
            "messages": [
                { "role": "system", "content": SYSTEM_PROMPT },
                {
                    "role": "user",
                    "content": "Target language: rust\n\n\
Relevant existing context:\n\
pub fn existing() {}\n\n\
Instructions:\n\
Return a function named add.\n\n\
/no_think",
                },
            ],
            "stream": false,
            "temperature": 0.2,
            "chat_template_kwargs": { "enable_thinking": false },
            "reasoning_effort": "none",
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [
                {
                    "message": {
                        "content": "```rust\npub fn add(a: i32, b: i32) -> i32 { a + b }\n```"
                    }
                }
            ]
        })))
        .expect(1)
        .mount(&server)
        .await;

    let generated = generate_code(
        &format!("{}/v1/", server.uri()),
        "qwen2.5-coder:7b",
        Some("local-token"),
        &args,
    )
    .await
    .expect("local codegen request should succeed");

    assert_eq!(
        generated,
        "```rust\npub fn add(a: i32, b: i32) -> i32 { a + b }\n```"
    );
}
