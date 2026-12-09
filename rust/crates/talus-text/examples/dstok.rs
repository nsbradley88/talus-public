// dstok GGUF (enc TEXT OUT.json | dec IDS.json N): tokenize a text file (special tokens parsed) / decode the first N ids
use std::io::Read;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = talus_text::tokenizer::Tokenizer::from_gguf(&a[1]).expect("tokenizer");
    if a[2] == "enc" {
        let mut s = String::new();
        std::fs::File::open(&a[3])
            .unwrap()
            .read_to_string(&mut s)
            .unwrap();
        let ids = t.encode(&s, true);
        let v: Vec<String> = ids.iter().map(|x| x.to_string()).collect();
        std::fs::write(&a[4], format!("{{\"prompt\": [{}]}}", v.join(", "))).unwrap();
        eprintln!("{} tokens", ids.len());
    } else {
        let j: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&a[3]).unwrap()).unwrap();
        let n: usize = a[4].parse().unwrap();
        let ids: Vec<u32> = j["prompt"]
            .as_array()
            .unwrap()
            .iter()
            .take(n)
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        println!("{}", t.decode(&ids, false));
    }
}
