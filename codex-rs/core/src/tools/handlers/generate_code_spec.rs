use codex_tools::JsonSchema;
use codex_tools::ResponsesApiTool;
use codex_tools::ToolSpec;
use std::collections::BTreeMap;

pub fn create_generate_code_tool() -> ToolSpec {
    let properties = BTreeMap::from([
        (
            "instructions".to_string(),
            JsonSchema::string(Some(
                "Detailed, self-contained specification of the code to generate. \
Be explicit: describe the desired behavior, exact function/type signatures, \
inputs and outputs, edge cases to handle, and any constraints. The local model \
has no access to the conversation or the wider codebase, so include everything \
it needs."
                    .to_string(),
            )),
        ),
        (
            "context".to_string(),
            JsonSchema::string(Some(
                "Optional relevant existing code: surrounding code, signatures the \
new code must match, imports, types, or interfaces it depends on. Paste the \
minimal context needed for the generated code to fit."
                    .to_string(),
            )),
        ),
        (
            "language".to_string(),
            JsonSchema::string(Some(
                "Optional target programming language (e.g. \"rust\", \"python\", \
\"typescript\"). Helps the local model produce idiomatic code.".to_string(),
            )),
        ),
    ]);

    ToolSpec::Function(ResponsesApiTool {
        name: "generate_code".to_string(),
        description: r#"Delegates a code-generation task to a fast local model and returns the generated code.

Use this for SUBSTANTIAL, well-specified code generation where writing a precise
spec is cheaper than emitting the code yourself: new functions, modules, large
boilerplate, or filling in implementation bodies from a clear signature.

Do NOT use it for small surgical edits (a few lines) — write those yourself, since
a spec detailed enough to delegate would be as long as the edit.

The local model has no access to this conversation or the repository. It only sees
the `instructions` (and optional `context`) you pass, so make them complete and
unambiguous. The returned code is a draft: review it, then apply it yourself via
apply_patch. Send only short corrections back rather than re-emitting whole files.
"#
        .to_string(),
        strict: false,
        defer_loading: None,
        parameters: JsonSchema::object(
            properties,
            Some(vec!["instructions".to_string()]),
            Some(false.into()),
        ),
        output_schema: None,
    })
}
