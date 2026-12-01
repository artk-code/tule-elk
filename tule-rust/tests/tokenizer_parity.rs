//! Recorded llama.cpp token IDs, evaluated by the native Rust tokenizer.
use std::{fs::File, io::BufReader};
use tule_rust::{gguf, tokenizer::Tokenizer};

#[test]
#[ignore = "set TULEELK_LLAMA3_GGUF to the exact Llama 3.2 1B GGUF named in the fixture"]
fn llama3_tokenizer_matches_recorded_reference() {
    let path = std::env::var("TULEELK_LLAMA3_GGUF").expect("set TULEELK_LLAMA3_GGUF");
    let catalog = gguf::read(BufReader::new(File::open(path).unwrap())).unwrap();
    let tokenizer = Tokenizer::from_metadata(&catalog.metadata).unwrap();
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/llama3-tokenizer-parity.json")).unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let bos = case["add_special"].as_bool().unwrap();
        let tokens = if case["parse_special"].as_bool().unwrap() {
            tokenizer.encode_special(text, bos).unwrap()
        } else {
            tokenizer.encode(text, bos).unwrap()
        };
        let expected: Vec<u32> = serde_json::from_value(case["tokens"].clone()).unwrap();
        assert_eq!(tokens, expected, "token IDs differ for {case}");
    }
}
