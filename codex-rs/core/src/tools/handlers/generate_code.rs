use crate::function_tool::FunctionCallError;
use crate::tools::context::FunctionToolOutput;
use crate::tools::context::ToolInvocation;
use crate::tools::context::ToolOutput;
use crate::tools::context::ToolPayload;
use crate::tools::context::boxed_tool_output;
use crate::tools::handlers::generate_code_spec::create_generate_code_tool;
use crate::tools::registry::CoreToolRuntime;
use crate::tools::registry::ToolExecutor;
use codex_tools::ToolName;
use codex_tools::ToolSpec;
use serde::Deserialize;
use serde_json::json;
use std::time::Instant;
use tracing::info;
use tracing::warn;

/// Env var holding the base URL of the local OpenAI-compatible server,
/// e.g. `http://localhost:11434/v1` (Ollama) or `http://localhost:1234/v1` (LM Studio).
pub const LOCAL_CODEGEN_BASE_URL_ENV: &str = "CODEX_LOCAL_CODEGEN_BASE_URL";
/// Env var holding the model name to request, e.g. `qwen2.5-coder:7b`.
pub const LOCAL_CODEGEN_MODEL_ENV: &str = "CODEX_LOCAL_CODEGEN_MODEL";
/// Optional bearer token for servers that require one. Most local servers don't.
pub const LOCAL_CODEGEN_API_KEY_ENV: &str = "CODEX_LOCAL_CODEGEN_API_KEY";

const SYSTEM_PROMPT: &str = "You are a strict code-generation engine. Output ONLY the \
code that the instructions explicitly ask for, inside a single fenced code block, and \
nothing else.\n\
\n\
Hard rules:\n\
- Emit ONLY the requested definitions (the functions, classes, or types named in the \
instructions). Do not add anything that was not asked for.\n\
- NO usage examples, NO demo code, NO `__main__`/driver block, NO test harness, NO \
sample data, NO print statements.\n\
- NO explanations, commentary, or prose before or after the code block.\n\
- Keep docstrings and comments to at most one short line; omit them entirely when the \
behavior is obvious. Do not restate the instructions back as comments.\n\
- Do not repeat, pad, or generate variations of the same code. Write each definition \
once, then stop.\n\
- Stop generating as soon as the requested code is complete.";

/// Qwen3's soft switch that disables "thinking" for a turn. It must appear in the
/// final user message (the chat template only scans the last user turn — placing it
/// in the system prompt is ignored), so it is appended to the user prompt below.
const NO_THINK_SUFFIX: &str = "/no_think";

/// Policy appended to the cloud model's base instructions when local code
/// generation is configured. It steers the cloud model to delegate substantial
/// code writing to the `generate_code` tool and to prefer applying the returned
/// draft over re-emitting code itself (which is what preserves the token savings).
pub const LOCAL_CODEGEN_POLICY: &str = "\
## Local code generation is enabled

A `generate_code` tool is available that delegates code writing to a fast local model. \
Follow this policy:

- For any SUBSTANTIAL new code (new functions, files, modules, large blocks, or filling in \
implementation bodies), delegate the writing to `generate_code` instead of producing the code \
yourself. For tiny, surgical edits (a few lines), edit directly without the tool.
- The local model cannot see this conversation or the repository. Write EXTREMELY detailed, \
self-contained `instructions`: exact function/type signatures, precise behavior, inputs and \
outputs, edge cases, constraints, target language, and any surrounding code it must match \
(via the `context` field). Ambiguity causes wrong output and wasted rounds.
- When `generate_code` returns a draft, evaluate it and choose ONE of three paths:
  1. USABLE (correct or close): apply it with `apply_patch`, then fix any remaining issues \
with small, targeted follow-up patches. Do NOT rewrite or re-emit the whole implementation.
  2. SALVAGEABLE BUT FLAWED (the overall approach is right, but the bugs are too large for a \
quick patch): do ONE corrective `generate_code` round. Put the previous draft verbatim in \
`context`, and in `instructions` state precisely WHAT is wrong and HOW to fix it — the specific \
bugs, the correct behavior, and the edge cases it missed. Then evaluate the second draft the \
same way.
  3. UNUSABLE (wrong approach, or still broken after the one retry): write the code yourself.
- Retry AT MOST ONCE: never call `generate_code` more than twice for the same piece of code. \
If the second draft is still not usable, stop delegating and write it yourself.
- Prefer the corrective round (path 2) over writing the code yourself whenever the file is \
SUBSTANTIAL: describing the fix is far cheaper than re-emitting the whole implementation, which \
is what preserves the token savings. For SMALL pieces of code, skip the retry and just write it \
yourself — the extra round is not worth it.";

/// Returns true when the local codegen endpoint is configured, in which case the
/// `generate_code` tool should be exposed to the model.
pub fn local_codegen_configured() -> bool {
    env_value_configured(std::env::var(LOCAL_CODEGEN_BASE_URL_ENV).ok().as_deref())
}

fn env_value_configured(value: Option<&str>) -> bool {
    value.is_some_and(|v| !v.trim().is_empty())
}

#[derive(Deserialize)]
struct GenerateCodeArgs {
    instructions: String,
    #[serde(default)]
    context: Option<String>,
    #[serde(default)]
    language: Option<String>,
}

#[derive(Deserialize)]
struct ChatCompletionsResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: ChoiceMessage,
}

#[derive(Deserialize)]
struct ChoiceMessage {
    content: Option<String>,
}

pub struct GenerateCodeHandler;

#[async_trait::async_trait]
impl ToolExecutor<ToolInvocation> for GenerateCodeHandler {
    fn tool_name(&self) -> ToolName {
        ToolName::plain("generate_code")
    }

    fn spec(&self) -> ToolSpec {
        create_generate_code_tool()
    }

    async fn handle(
        &self,
        invocation: ToolInvocation,
    ) -> Result<Box<dyn ToolOutput>, FunctionCallError> {
        let ToolInvocation { payload, .. } = invocation;

        let arguments = match payload {
            ToolPayload::Function { arguments } => arguments,
            _ => {
                return Err(FunctionCallError::RespondToModel(
                    "generate_code handler received unsupported payload".to_string(),
                ));
            }
        };

        let args: GenerateCodeArgs = serde_json::from_str(&arguments).map_err(|e| {
            FunctionCallError::RespondToModel(format!("failed to parse function arguments: {e}"))
        })?;

        let base_url = env_required(LOCAL_CODEGEN_BASE_URL_ENV)?;
        let model = env_required(LOCAL_CODEGEN_MODEL_ENV)?;
        let api_key = std::env::var(LOCAL_CODEGEN_API_KEY_ENV)
            .ok()
            .filter(|v| !v.trim().is_empty());

        info!(
            base_url = %base_url,
            model = %model,
            instructions_len = args.instructions.len(),
            has_context = args.context.is_some(),
            language = args.language.as_deref().unwrap_or("unspecified"),
            "generate_code: delegating code generation to local model"
        );

        let started = Instant::now();
        let code = match generate_code(&base_url, &model, api_key.as_deref(), &args).await {
            Ok(code) => code,
            Err(err) => {
                warn!(
                    base_url = %base_url,
                    model = %model,
                    elapsed_ms = started.elapsed().as_millis(),
                    error = %err,
                    "generate_code: local model request failed"
                );
                return Err(err);
            }
        };

        info!(
            model = %model,
            elapsed_ms = started.elapsed().as_millis(),
            output_len = code.len(),
            "generate_code: received draft from local model"
        );

        Ok(boxed_tool_output(FunctionToolOutput::from_text(
            code,
            Some(true),
        )))
    }
}

impl CoreToolRuntime for GenerateCodeHandler {}

fn env_required(name: &str) -> Result<String, FunctionCallError> {
    std::env::var(name)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| {
            FunctionCallError::RespondToModel(format!(
                "local code generation is not configured: set the {name} environment variable"
            ))
        })
}

fn build_user_prompt(args: &GenerateCodeArgs) -> String {
    let mut prompt = String::new();
    if let Some(language) = &args.language {
        prompt.push_str(&format!("Target language: {language}\n\n"));
    }
    if let Some(context) = &args.context {
        prompt.push_str("Relevant existing context:\n");
        prompt.push_str(context);
        prompt.push_str("\n\n");
    }
    prompt.push_str("Instructions:\n");
    prompt.push_str(&args.instructions);
    // Append Qwen3's `/no_think` soft switch to the final user message to disable
    // server-side reasoning. Harmless to models that don't recognize it.
    prompt.push_str("\n\n");
    prompt.push_str(NO_THINK_SUFFIX);
    prompt
}

async fn generate_code(
    base_url: &str,
    model: &str,
    api_key: Option<&str>,
    args: &GenerateCodeArgs,
) -> Result<String, FunctionCallError> {
    let endpoint = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let body = json!({
        "model": model,
        "messages": [
            { "role": "system", "content": SYSTEM_PROMPT },
            { "role": "user", "content": build_user_prompt(args) },
        ],
        "stream": false,
        "temperature": 0.2,
        // Disable Qwen3 "thinking" for codegen requests. Reasoning adds large
        // server-side latency with no benefit here: the local model just needs
        // to emit a draft. `enable_thinking: false` is honored by llama-server's
        // Qwen3 chat template; `reasoning_effort: "none"` covers builds that key
        // off that field instead. Both are ignored by servers/models that don't
        // recognize them, so this stays safe across Ollama / LM Studio / llama.cpp.
        "chat_template_kwargs": { "enable_thinking": false },
        "reasoning_effort": "none",
    });

    let client = reqwest::Client::new();
    let mut request = client.post(&endpoint).json(&body);
    if let Some(api_key) = api_key {
        request = request.bearer_auth(api_key);
    }

    let response = request.send().await.map_err(|e| {
        FunctionCallError::RespondToModel(format!(
            "failed to reach local code generation server at {endpoint}: {e}"
        ))
    })?;

    let status = response.status();
    if !status.is_success() {
        let detail = response.text().await.unwrap_or_default();
        return Err(FunctionCallError::RespondToModel(format!(
            "local code generation server returned {status}: {detail}"
        )));
    }

    let parsed: ChatCompletionsResponse = response.json().await.map_err(|e| {
        FunctionCallError::RespondToModel(format!(
            "failed to parse local code generation response: {e}"
        ))
    })?;

    parsed
        .choices
        .into_iter()
        .next()
        .and_then(|choice| choice.message.content)
        .filter(|content| !content.trim().is_empty())
        .ok_or_else(|| {
            FunctionCallError::RespondToModel(
                "local code generation server returned no content".to_string(),
            )
        })
}

#[cfg(test)]
#[path = "generate_code_tests.rs"]
mod tests;
