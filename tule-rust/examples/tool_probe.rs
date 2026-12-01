//! Inspect native tool prompt/output without executing a tool or changing model output.
use serde_json::json;
use std::{path::Path, sync::atomic::AtomicBool};
use tule_rust::runtime::{Generation, Runtime};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build_global()?;
    let r = Runtime::load(Path::new(&a[1]), 1024, "probe".into())?;
    let tool = json!({"type":"function","function":{"name":"get_weather","description":"Get the current weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}});
    let tooling = tule_rust::tool_calls::Tooling::from_request(
        &json!({"tools":[tool],"tool_choice":"required"}),
        false,
    )?;
    let prompt = r.render_chat(
        &[json!({"role":"user","content":a[2]})],
        tooling.render_definitions(),
    )?;
    let tokens = r.tokenizer.encode_special(&prompt, false)?;
    let g = r.generate(
        &tokens,
        &Generation {
            temperature: 0.,
            max_tokens: 96,
            ..Default::default()
        },
        &AtomicBool::new(false),
        |_| true,
    )?;
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"prompt":prompt,"generated":g,"parsed":format!("{:?}",tooling.parse_output(&g.text))})
        )?
    );
    Ok(())
}
