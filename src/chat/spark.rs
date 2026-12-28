use super::{Json, Msg};

const START: &str = "<｜start▁of▁sentence｜>";
const END: &str = "<｜end▁of▁sentence｜>";

pub(super) fn render(msgs: &[Msg], tools: &[Json], think: bool, generate: bool) -> String {
    let mut s = format!("{START}<|System|>\nyou are a helpful assistant.");
    if think {
        s += "\n`thinking_effort` guides on how much to think in your thinking channel (not including the response channel), supported values include `low` and `high`.\nNow the system is invoked with `thinking_effort=high`.";
    }
    if !tools.is_empty() {
        s += "\n\n## Tools\nYou have access to the following functions:\n<tools>";
        for tool in tools {
            s += "\n";
            tool.get("function").write_with_separators(&mut s, super::num, ",", ":");
        }
        s += "\n</tools>";
    }
    if let Some(m) = msgs
        .first()
        .filter(|m| m.role == "system" && !m.content.is_empty())
    {
        s += "\n\n";
        s += &m.content;
    }
    s += END;
    for (i, m) in msgs.iter().enumerate() {
        match m.role.as_str() {
            "system" if i == 0 => continue,
            "system" => s += &format!("{START}<|System|>\n{}", m.content),
            "user" => s += &format!("{START}<|User|>{}", m.content),
            "assistant" => {
                s += START;
                s += "<|Bot|>";
                if let Some(r) = m.reasoning.as_deref().filter(|r| !r.is_empty()) {
                    s += "<think>";
                    s += r;
                }
                s += "</think>";
                s += &m.content;
                for call in &m.calls {
                    s += "<tool_call>";
                    s += &call.name;
                    if let Json::Obj(args) = &call.args {
                        for (key, value) in args {
                            s += &format!("<arg_key>{key}</arg_key><arg_value>");
                            match value {
                                Json::Str(x) => s += x,
                                _ => s += &value.dump(),
                            }
                            s += "</arg_value>";
                        }
                    }
                    s += "</tool_call>";
                }
            }
            "tool" => {
                if i == 0 || msgs[i - 1].role != "tool" {
                    s += START;
                    s += "<|Tool|>";
                }
                s += &format!("<tool_response>{}</tool_response>", m.content);
                if msgs.get(i + 1).is_some_and(|m| m.role == "tool") {
                    continue;
                }
            }
            _ => continue,
        }
        s += END;
    }
    if generate {
        s += START;
        s += "<|Bot|>";
        s += if think { "<think>" } else { "</think>" };
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::Template;

    #[test]
    fn spark_tool_round_trip() {
        let tpl = Template::detect(Some("<|User|><|Bot|>"));
        assert_eq!(tpl, Template::Spark);
        let tool: Json =
            serde_json::from_str(r#"{"function":{"name":"click","parameters":{"type":"object"}}}"#)
                .unwrap();
        let messages = [Msg::new("user", "保存")];
        let prompt = tpl.render(&messages, &[tool], false, false, true);
        assert!(prompt.contains("<tools>\n{\"name\":\"click\""));
        assert!(prompt.ends_with("<|Bot|></think>"));
        assert!(
            tpl.render(&messages, &[], true, false, true)
                .ends_with("<|Bot|><think>")
        );
        let text = "<tool_call>click<arg_key>name</arg_key><arg_value>保存</arg_value></tool_call>";
        let (_, calls) = tpl.parse_calls(text, &[]).unwrap();
        assert_eq!(calls, vec![("click".into(), r#"{"name":"保存"}"#.into())]);
        assert!(tpl.parse_calls("<tool_call>click<arg_key>", &[]).is_none());
    }
}
