// Expected prompts come from the checkpoint's Hugging Face Jinja template;
// token IDs were recorded with llama.cpp b12651's vocabulary-only tokenizer.
use std::{fs::File, io::BufReader};
use tule_rust::{gguf, runtime::Runtime, tokenizer::Tokenizer};

#[test]
#[ignore = "requires TULEELK_INKLING_GGUF for the Inkling-2-Mini checkpoint vocabulary and template"]
fn checkpoint_history_matches_reference_prompt_bytes_and_ids() {
    let path = std::env::var("TULEELK_INKLING_GGUF").unwrap();
    let catalog = gguf::read(BufReader::new(File::open(path).unwrap())).unwrap();
    let tokenizer = Tokenizer::from_metadata(&catalog.metadata).unwrap();
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/inkling-chat-parity.json")).unwrap();
    for (name, case) in cases.as_object().unwrap() {
        let tools = case["tools"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default();
        let rendered = Runtime::render_checkpoint_chat(
            &catalog,
            &tokenizer,
            case["messages"].as_array().unwrap(),
            tools,
        )
        .unwrap();
        assert_eq!(rendered, case["prompt"].as_str().unwrap(), "{name}");
        let expected: Vec<u32> = serde_json::from_value(case["token_ids"].clone()).unwrap();
        assert_eq!(
            tokenizer.encode_special(&rendered, false).unwrap(),
            expected,
            "{name}"
        );
    }
    // A terminal reply can still look up a previous tool result by call ID
    // when its caller withdraws the current declarations.
    let turns = &cases["turns"];
    let history = turns["messages"].as_array().unwrap();
    let end = history.iter().position(|message| message["role"] == "tool").unwrap();
    let terminal = Runtime::render_checkpoint_chat(&catalog, &tokenizer, &history[..=end], &[]).unwrap();
    let declared = Runtime::render_checkpoint_chat(&catalog, &tokenizer, &history[..=end],
        turns["tools"].as_array().unwrap()).unwrap();
    assert!(declared.starts_with("<|message_system|>tool_declare<|content_xml|>"));
    let (_, without_declaration) = declared.split_once("<|end_message|>").unwrap();
    assert_eq!(terminal, without_declaration);
    assert!(terminal.contains("<|message_model|>read<|content_invoke_tool_json|>"));
    assert!(terminal.ends_with("<|message_tool|>read<|content_text|>done<|end_message|>"));
    assert!(tokenizer.is_eog(199999) && tokenizer.is_eog(200006));
    assert!(!tokenizer.is_eog(200010));
    let messages = serde_json::json!([
        {"role":"user","content":"one"},
        {"role":"assistant","content":"two","_tule_inkling_turn_continues":true},
        {"role":"assistant","content":"","reasoning_content":"three","_tule_inkling_turn_continues":true},
        {"role":"assistant","content":"four"},
        {"role":"user","content":"five"}
    ]);
    let rendered =
        Runtime::render_checkpoint_chat(&catalog, &tokenizer, messages.as_array().unwrap(), &[])
            .unwrap();
    assert_eq!(
        rendered,
        concat!(
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
            "<|message_user|><|content_text|>one<|end_message|>",
            "<|message_model|><|content_text|>two<|end_message|>",
            "<|message_model|><|content_thinking|>three<|end_message|>",
            "<|message_model|><|content_text|>four<|end_message|><|content_model_end_sampling|>",
            "<|message_user|><|content_text|>five<|end_message|>"
        )
    );
    let schema = serde_json::json!({"type":"object","properties":{
        "name":{"const":"lookup"},"args":{"type":"object","properties":{"key":{"const":"vault"}},
            "required":["key"],"additionalProperties":false}},"required":["name","args"],"additionalProperties":false});
    let mut constraint = tule_rust::constraint::JsonConstraint::new(&tokenizer, schema).unwrap();
    let call_ids = tokenizer
        .encode_ordinary(r#"{"name":"lookup","args":{"key":"vault"}}"#)
        .unwrap();
    for id in call_ids.into_iter().chain(tokenizer.eos_token_id()) {
        let mut logits = vec![0.0; tokenizer.vocab_size()];
        constraint.mask_logits(&mut logits).unwrap();
        assert!(
            logits[id as usize].is_finite(),
            "native JSON tool token {id} was masked"
        );
        constraint.accept(id).unwrap();
    }
}
