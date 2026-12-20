#[cfg(target_arch = "wasm32")]
#[path = "support/binding_replay.rs"]
mod shared;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn run_replay(input: &str) -> Result<String, JsError> {
    shared::run(input).map_err(|error| JsError::new(&error))
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    eprintln!("binding_replay_wasm is a wasm32 wrapper; use binding_replay for native runs");
}
