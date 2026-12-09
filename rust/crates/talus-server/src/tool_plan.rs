use crate::json::JsonValue;
use std::collections::{BTreeMap, BTreeSet};

const GUIDANCE: &str = include_str!("tool_plan_prompt.txt");

fn identifier_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn is_identifier(text: &str) -> bool {
    text.as_bytes()
        .first()
        .is_some_and(|first| first.is_ascii_alphabetic() || *first == b'_')
        && text.bytes().all(identifier_byte)
}

/// A symbolic reference is an identifier followed by one or more quoted key accesses.
fn reference_prefix(text: &str) -> Option<&str> {
    let base = text
        .bytes()
        .take_while(|&byte| identifier_byte(byte))
        .count();
    if !is_identifier(&text[..base]) {
        return None;
    }
    let mut end = base;
    while let Some(index) = text[end..].strip_prefix('[') {
        let quote = index.chars().next().filter(|c| matches!(c, '\'' | '"'))?;
        let key = &index[1..];
        let closing = key.find(quote)?;
        if closing == 0
            || key[..closing].contains(['\n', '\r', '\\'])
            || !key[closing + 1..].starts_with(']')
        {
            return None;
        }
        end += closing + 4;
    }
    let tail = &text[end..];
    let member_access = tail
        .strip_prefix('.')
        .and_then(|after_dot| after_dot.as_bytes().first())
        .is_some_and(|&byte| identifier_byte(byte));
    (end > base && !member_access && !tail.starts_with('(')).then_some(&text[..end])
}

fn symbolic_bindings(messages: &[JsonValue]) -> BTreeMap<&str, &str> {
    let mut bindings = BTreeMap::new();
    let mut ambiguous = BTreeSet::new();
    for text in messages
        .iter()
        .filter(|m| m.get_str("role") == Some("user"))
        .filter_map(|m| m.get_str("content"))
    {
        for (pos, _) in text.match_indices('=') {
            let lhs = text[..pos].trim_end();
            let name = lhs
                .rsplit(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .next()
                .unwrap_or_default();
            if !is_identifier(name) || lhs[..lhs.len() - name.len()].ends_with('.') {
                continue;
            }
            if let Some(reference) = reference_prefix(text[pos + 1..].trim_start()) {
                if bindings
                    .insert(name, reference)
                    .is_some_and(|old| old != reference)
                {
                    ambiguous.insert(name);
                }
            }
        }
    }
    bindings.retain(|key, _| !ambiguous.contains(key));
    bindings
}

pub(crate) fn apply(messages: &mut Vec<JsonValue>, tools: &mut [JsonValue]) {
    let bindings = symbolic_bindings(messages);
    for tool in tools {
        let Some(properties) = tool
            .get_mut("parameters")
            .and_then(|p| p.get_mut("properties"))
        else {
            continue;
        };
        let mut adapted = false;
        for (&name, &reference) in &bindings {
            let Some(property) = properties.get_mut(name) else {
                continue;
            };
            if property.get_str("type") != Some("array") {
                continue;
            }
            let description = format!(
                "{} Pass the exact reference specified by the user.",
                property.get_str("description").unwrap_or_default()
            );
            *property = JsonValue::obj(vec![
                ("type", JsonValue::from("string")),
                ("enum", JsonValue::Array(vec![JsonValue::from(reference)])),
                ("description", JsonValue::from(description)),
            ]);
            adapted = true;
        }
        if adapted {
            if let Some(description) = tool.get_mut("description") {
                *description = JsonValue::from(format!(
                    "{} Include this call now with the supplied symbolic arguments even when a prerequisite tool is also requested. Do not execute the plan.",
                    description.as_str().unwrap_or_default()
                ));
            }
        }
    }
    messages.insert(
        0,
        JsonValue::obj(vec![
            ("role", JsonValue::from("system")),
            ("content", JsonValue::from(GUIDANCE.trim())),
        ]),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_explicit_unambiguous_user_array_bindings_are_adapted() {
        let mut messages = vec![
            JsonValue::parse(r#"{"role":"system","content":"p = forbidden['data']"}"#).unwrap(),
            JsonValue::parse(r#"{"role":"user","content":"Load the logs and compare x=logs['cpu'], y=logs[\"gpu\"] and z=d['a']; z=d['b']."}"#).unwrap(),
        ];
        let mut tools = vec![JsonValue::parse(r#"{"name":"compare","description":"Compare inputs.","parameters":{"type":"object","properties":{"x":{"type":"array"},"y":{"type":"string"},"z":{"type":"array"},"p":{"type":"array"}}}}"#).unwrap()];
        apply(&mut messages, &mut tools);
        let properties = tools[0]
            .get("parameters")
            .unwrap()
            .get("properties")
            .unwrap();
        assert_eq!(
            properties
                .get("x")
                .unwrap()
                .get("enum")
                .unwrap()
                .as_array()
                .unwrap()[0]
                .as_str(),
            Some("logs['cpu']")
        );
        for name in ["y", "z", "p"] {
            assert!(properties.get(name).unwrap().get("enum").is_none());
        }
        assert_eq!(messages[0].get_str("role"), Some("system"));
        assert!(messages[2]
            .get_str("content")
            .unwrap()
            .contains("x=logs['cpu']"));
    }

    #[test]
    fn malformed_and_non_reference_values_are_ignored() {
        for input in [
            "value",
            "3",
            "logs[0]",
            "logs['']",
            "logs['bad'",
            "logs['cpu'].exec()",
            "logs['cpu']()",
        ] {
            assert_eq!(reference_prefix(input), None, "{input}");
        }
        assert_eq!(
            reference_prefix("a['one'][\"two\"],"),
            Some("a['one'][\"two\"]")
        );
    }
}
