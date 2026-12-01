//! Tokenizer inspection loads GGUF metadata only, never model weights.
use std::{fs::File, io::{BufReader, Read}, path::Path};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let catalog = tule_rust::gguf::read(BufReader::new(File::open(Path::new(&args[1]))?))?;
    let tokenizer = tule_rust::tokenizer::Tokenizer::from_metadata(&catalog.metadata)?;
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let requests: Vec<serde_json::Value> = serde_json::from_str(&input)?;
    let mut results = Vec::new();
    for request in requests {
        let text = request["content"].as_str().ok_or("content string required")?;
        let add = request["add_special"].as_bool().unwrap_or(false);
        let tokens = if request["parse_special"].as_bool().unwrap_or(false) {
            tokenizer.encode_special(text, add)?
        } else { tokenizer.encode(text, add)? };
        results.push(serde_json::json!({"tokens":tokens}));
    }
    println!("{}", serde_json::to_string(&results)?);
    Ok(())
}
