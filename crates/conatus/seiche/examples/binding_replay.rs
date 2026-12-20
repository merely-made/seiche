#[path = "support/binding_replay.rs"]
mod shared;

use std::io::{self, Read};

fn main() {
    let mut input = String::new();
    if let Err(error) = io::stdin().read_to_string(&mut input) {
        eprintln!("read replay input: {error}");
        std::process::exit(2);
    }
    match shared::run(&input) {
        Ok(output) => println!("{output}"),
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        },
    }
}
