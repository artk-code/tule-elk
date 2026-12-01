use tule_rust::runtime::Runtime;
#[test]
#[ignore = "requires TULEELK_LLAMA3_GGUF pointing to the exact local Llama 3.2 1B checkpoint"]
fn native_chat_template_matches_recorded_llama_jinja_prompt_and_tokens() {
    let model = std::env::var("TULEELK_LLAMA3_GGUF").expect("set TULEELK_LLAMA3_GGUF");
    let runtime = Runtime::load(std::path::Path::new(&model), 1024, "parity".into()).unwrap();
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/llama3-chat-parity.json")).unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let mut request = serde_json::json!({"tools":case.get("tools").cloned().unwrap_or_else(||serde_json::json!([]))});
        if let Some(choice) = case.get("tool_choice") {
            request["tool_choice"] = choice.clone();
        }
        let tooling = tule_rust::tool_calls::Tooling::from_request(&request, false).unwrap();
        let messages =
            tule_rust::tool_calls::messages(case["messages"].as_array().unwrap(), &tooling).unwrap();
        let prompt = runtime
            .render_chat(&messages, tooling.render_definitions())
            .unwrap();
        assert_eq!(
            prompt,
            format!(
                "<|begin_of_text|>{}",
                case["reference_prompt_without_bos"].as_str().unwrap()
            )
        );
        assert_eq!(prompt.matches("<|begin_of_text|>").count(), 1);
        if tooling.definitions.is_empty() {
            assert!(!prompt.contains("Environment: ipython"));
            assert!(!prompt.contains("You have access to the following functions"));
        }
        let expected: Vec<u32> = serde_json::from_value(case["token_ids"].clone()).unwrap();
        assert_eq!(
            runtime.tokenizer.encode_special(&prompt, false).unwrap(),
            expected
        );
    }
}
