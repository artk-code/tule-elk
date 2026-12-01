//! Render/tokenize a chat fixture using checkpoint metadata only.
use std::{fs::File, io::{BufReader, Read}};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let c = tule_rust::gguf::read(BufReader::new(File::open(&args[1])?))?;
    let t = tule_rust::tokenizer::Tokenizer::from_metadata(&c.metadata)?;
    let mut input = String::new(); std::io::stdin().read_to_string(&mut input)?;
    let requests: Vec<serde_json::Value> = serde_json::from_str(&input)?;
    let mut results = Vec::new();
    for request in requests {
        let tooling = tule_rust::tool_calls::Tooling::from_request(&request, false)?;
        let messages = tule_rust::tool_calls::messages(request["messages"].as_array().ok_or("messages array required")?, &tooling)?;
        let prompt = tule_rust::runtime::Runtime::render_checkpoint_chat(&c,&t,&messages,tooling.render_definitions())?;
        results.push(serde_json::json!({"tokens":t.encode_special(&prompt,false)?,"prompt":prompt}));
    }
    println!("{}", serde_json::to_string(&results)?); Ok(())
}
