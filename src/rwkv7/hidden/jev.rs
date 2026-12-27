//! JEV protocol 1. A process caches one immutable set per task. No paths cross HTTP.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Deserialize)]
pub(super) struct Request {
    pub task: String,
    pub payload: String,
    pub generation: Option<u64>,
    pub heads: Option<BTreeMap<String, Head>>,
    #[serde(default)]
    pub include_hidden: bool,
}

impl Request {
    pub fn prompt(&self) -> Result<String> {
        ensure!(self.payload.len() <= 16384, "oversized JEV payload");
        let (instruction, field) = match self.task.as_str() {
            "intent" => (
                "Classify the user's request for the desktop assistant. Use any supplied context.",
                "label",
            ),
            "emotion" => (
                "Classify the assistant reply's emotional tone for the desktop avatar. Labels: neutral, happy, excited, curious, thinking, concerned, sad, surprised. Choose the closest one.",
                "emotion",
            ),
            _ => anyhow::bail!("unknown JEV task"),
        };
        Ok(format!(
            "System: {instruction}\n\nUser: {}\n\nAssistant: {{\"{field}\": \"",
            self.payload
        ))
    }
}

#[derive(Deserialize)]
pub(super) struct Head {
    labels: Vec<String>,
    weight: Vec<Vec<f32>>,
    bias: Vec<f32>,
}

#[derive(Serialize)]
struct Dimension {
    label: String,
    confidence: f32,
    probabilities: BTreeMap<String, f32>,
}

impl Head {
    fn validate(&self) -> Result<()> {
        let n = self.labels.len();
        ensure!(
            (2..=32).contains(&n) && self.weight.len() == n && self.bias.len() == n,
            "invalid JEV head shape"
        );
        for (i, label) in self.labels.iter().enumerate() {
            ensure!(
                !label.is_empty() && label.len() <= 64 && !self.labels[..i].contains(label),
                "invalid JEV labels"
            );
        }
        ensure!(
            self.weight
                .iter()
                .all(|r| r.len() == 768 && r.iter().all(|x| x.is_finite()))
                && self.bias.iter().all(|x| x.is_finite()),
            "invalid JEV weights"
        );
        Ok(())
    }

    fn infer(&self, hidden: &[f32], legacy: bool) -> Result<Dimension> {
        let mut scores: Vec<_> = self
            .weight
            .iter()
            .zip(&self.bias)
            .map(|(row, bias)| bias + row.iter().zip(hidden).map(|(w, h)| w * h).sum::<f32>())
            .collect();
        ensure!(scores.iter().all(|v| v.is_finite()), "non-finite JEV score");
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for value in &mut scores {
            *value = (*value - max).exp();
            sum += *value;
        }
        for value in &mut scores {
            *value /= sum;
        }
        let mut labels = self.labels.clone();
        if legacy
            && labels
                == [
                    "qa", "vision", "desktop", "navigate", "delegate", "followup", "projects",
                    "tasks", "clarify",
                ]
        {
            labels.remove(1);
            let vision = scores.remove(1);
            scores[0] += vision;
        }
        let (top, &confidence) = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .context("empty head")?;
        Ok(Dimension {
            label: labels[top].clone(),
            confidence,
            probabilities: labels.into_iter().zip(scores).collect(),
        })
    }
}

#[derive(Default)]
pub(super) struct Cache {
    generation: u64,
    slots: BTreeMap<String, Set>,
}

/// Batch installation probe. Use the same scorer as the online endpoint.
pub(super) fn probe(heads: Value, hidden: &[f32]) -> Result<Value> {
    let heads: BTreeMap<String, Head> = serde_json::from_value(heads)?;
    ensure!(
        (1..=16).contains(&heads.len()) && hidden.len() == 768,
        "invalid probe shape"
    );
    let mut results = BTreeMap::new();
    for (name, head) in heads {
        head.validate()?;
        results.insert(name, head.infer(hidden, false)?);
    }
    Ok(serde_json::to_value(results)?)
}

pub(super) struct Set {
    pub generation: u64,
    heads: BTreeMap<String, Head>,
}

impl Cache {
    pub fn resolve(&mut self, req: &mut Request) -> Result<Option<&Set>> {
        if let Some(heads) = req.heads.take() {
            ensure!(
                req.generation.is_none() && !heads.is_empty() && heads.len() <= 10,
                "invalid JEV head set"
            );
            for (name, head) in &heads {
                let allowed = match req.task.as_str() {
                    "emotion" => name == "emotion",
                    "intent" => matches!(
                        name.as_str(),
                        "legacy"
                            | "route"
                            | "semantic"
                            | "workbench"
                            | "continuation"
                            | "completeness"
                            | "lookup"
                            | "cua_route"
                            | "cua_action"
                            | "cua_args"
                    ),
                    _ => false,
                };
                ensure!(allowed, "invalid JEV head name");
                head.validate()?;
            }
            ensure!(
                heads.contains_key("route")
                    || heads.contains_key("legacy")
                    || heads.contains_key("emotion"),
                "missing primary head"
            );
            self.generation += 1;
            req.generation = Some(self.generation);
            self.slots.insert(
                req.task.clone(),
                Set {
                    generation: self.generation,
                    heads,
                },
            );
        }
        Ok(self
            .slots
            .get(&req.task)
            .filter(|s| Some(s.generation) == req.generation))
    }
}

impl Set {
    pub fn infer(&self, hidden: &[f32]) -> Result<Value> {
        ensure!(
            hidden.len() == 768 && hidden.iter().all(|x| x.is_finite()),
            "expected 768 JEV features"
        );
        let score = |name: &str| {
            self.heads
                .get(name)
                .map(|head| head.infer(hidden, name == "legacy"))
                .transpose()
        };
        if let Some(emotion) = score("emotion")? {
            return Ok(serde_json::to_value(emotion)?);
        }
        let legacy = score("legacy")?;
        let route = score("route")?;
        let semantic = score("semantic")?;
        let (primary, head) = match route.as_ref() {
            Some(r) if r.confidence >= 0.5 || legacy.is_none() => (r, "route-v1"),
            _ => (
                legacy.as_ref().context("missing primary JEV prediction")?,
                "legacy-v1",
            ),
        };
        let sub = if primary.label == "workbench"
            || semantic.as_ref().is_some_and(|s| s.label == "delegate")
        {
            score("workbench")?
        } else {
            None
        };
        let selected = if primary.label == "action"
            && !semantic.as_ref().is_some_and(|s| s.label == "delegate")
        {
            legacy
                .as_ref()
                .filter(|d| matches!(d.label.as_str(), "desktop" | "navigate"))
        } else {
            sub.as_ref()
        };
        Ok(json!({
            "label":primary.label,"probabilities":primary.probabilities,"head":head,
            "sub_label":selected.map(|s|&s.label),"sub_probabilities":selected.map(|s|&s.probabilities),
            "legacy_probabilities":legacy.as_ref().map(|s|&s.probabilities),
            "semantic":semantic,"continuation":score("continuation")?,"completeness":score("completeness")?,
            "lookup":score("lookup")?,"cua_route":score("cua_route")?,"cua_action":score("cua_action")?,
            "cua_args":score("cua_args")?
        }))
    }
}
