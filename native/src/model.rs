use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    pub width: usize,
    pub height: usize,
    pub classes: usize,
    pub pixel_max: f32,
}

impl Spec {
    pub fn valid(self) -> Result<Self, String> {
        if self.width == 0
            || self.height == 0
            || self.width > 128
            || self.height > 128
            || self.width * self.height > 4096
            || !(2..=128).contains(&self.classes)
            || !self.pixel_max.is_finite()
            || !(1e-6..=1e12).contains(&self.pixel_max)
        {
            return Err("invalid image shape, class count, or pixel_max".into());
        }
        Ok(self)
    }

    pub fn inputs(self) -> usize {
        self.width * self.height
    }

    pub fn normalize(self, value: f32) -> Result<f32, String> {
        if !value.is_finite() || !(0.0..=self.pixel_max).contains(&value) {
            return Err(format!("pixel must be in [0, {}]", self.pixel_max));
        }
        Ok(value / self.pixel_max)
    }
}

pub struct Data {
    pub spec: Spec,
    pub pixels: Vec<f32>,
    pub labels: Vec<usize>,
}

impl Data {
    pub fn image(&self, index: usize) -> &[f32] {
        let n = self.spec.inputs();
        &self.pixels[index * n..(index + 1) * n]
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // SplitMix64. This is a deterministic initializer/shuffler, not cryptographic RNG.
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let x = self.0;
        let x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        let x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
        x ^ (x >> 31)
    }

    fn symmetric(&mut self, max: f32) -> f32 {
        let unit = (self.next() >> 40) as f32 / (1 << 24) as f32;
        (2.0 * unit - 1.0) * max
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub format: String,
    pub spec: Spec,
    pub units: usize,
    pub trained_epochs: usize,
    weights: Vec<f32>,
}

struct Layers<'a> {
    w1: &'a [f32],
    b1: &'a [f32],
    w2: &'a [f32],
    b2: &'a [f32],
}

fn lengths(spec: Spec, units: usize) -> (usize, usize, usize, usize) {
    (
        spec.inputs() * units,
        units,
        spec.classes * units,
        spec.classes,
    )
}

impl Model {
    pub fn new(spec: Spec, units: usize, seed: u64) -> Result<Self, String> {
        let spec = spec.valid()?;
        if !(1..=512).contains(&units) {
            return Err("hidden layer must have 1–512 units".into());
        }
        let (w1_len, b1_len, w2_len, b2_len) = lengths(spec, units);
        let mut rng = Rng(seed);
        let mut weights = vec![0.0; w1_len + b1_len + w2_len + b2_len];
        let bound1 = (6.0 / spec.inputs() as f32).sqrt();
        let bound2 = (6.0 / (units + spec.classes) as f32).sqrt();
        for w in &mut weights[..w1_len] {
            *w = rng.symmetric(bound1);
        }
        for w in &mut weights[w1_len + b1_len..w1_len + b1_len + w2_len] {
            *w = rng.symmetric(bound2);
        }
        Ok(Self {
            format: "jvision-mlp-v1".into(),
            spec,
            units,
            trained_epochs: 0,
            weights,
        })
    }

    pub fn validate(self) -> Result<Self, String> {
        self.spec.valid()?;
        if self.format != "jvision-mlp-v1" || !(1..=512).contains(&self.units) {
            return Err("unsupported checkpoint format or invalid hidden layer".into());
        }
        let (a, b, c, d) = lengths(self.spec, self.units);
        if self.weights.len() != a + b + c + d
            || self.weights.iter().any(|w| !w.is_finite() || w.abs() > 1e6)
        {
            return Err("checkpoint weights have invalid count or value".into());
        }
        Ok(self)
    }

    fn layers(&self) -> Layers<'_> {
        let (w1_len, b1_len, w2_len, _) = lengths(self.spec, self.units);
        let (w1, remaining) = self.weights.split_at(w1_len);
        let (b1, remaining) = remaining.split_at(b1_len);
        let (w2, b2) = remaining.split_at(w2_len);
        Layers { w1, b1, w2, b2 }
    }

    fn forward(&self, x: &[f32], hidden: &mut [f32], out: &mut [f32]) {
        let layers = self.layers();
        for ((target, weights), &bias) in hidden
            .iter_mut()
            .zip(layers.w1.chunks_exact(x.len()))
            .zip(layers.b1)
        {
            let weighted = x.iter().zip(weights).map(|(&a, &b)| a * b).sum::<f32>();
            *target = (bias + weighted).max(0.0);
        }
        for ((target, weights), &bias) in out
            .iter_mut()
            .zip(layers.w2.chunks_exact(hidden.len()))
            .zip(layers.b2)
        {
            *target = bias
                + hidden
                    .iter()
                    .zip(weights)
                    .map(|(&a, &b)| a * b)
                    .sum::<f32>();
        }
    }

    pub fn predict(&self, pixels: &[f32]) -> Value {
        let mut hidden = vec![0.0; self.units];
        let mut logits = vec![0.0; self.spec.classes];
        self.forward(pixels, &mut hidden, &mut logits);
        let label = argmax(&logits);
        softmax(&mut logits);
        json!({"label": label, "probabilities": logits})
    }

    fn check_data(&self, data: &Data) -> Result<(), String> {
        if self.spec != data.spec {
            return Err(
                "dataset and model must have the same width, height, classes and pixel_max".into(),
            );
        }
        Ok(())
    }

    pub fn evaluate(&self, data: &Data) -> Result<Value, String> {
        self.check_data(data)?;
        let mut hidden = vec![0.0; self.units];
        let mut logits = vec![0.0; self.spec.classes];
        let mut confusion = vec![vec![0usize; self.spec.classes]; self.spec.classes];
        let mut correct = 0;
        let mut loss = 0.0_f64;
        for (i, &label) in data.labels.iter().enumerate() {
            self.forward(data.image(i), &mut hidden, &mut logits);
            let prediction = argmax(&logits);
            confusion[label][prediction] += 1;
            correct += usize::from(label == prediction);
            let target = logits[label];
            let normalizer = softmax(&mut logits);
            loss += f64::from(normalizer - target);
        }
        Ok(json!({
            "samples": data.labels.len(),
            "correct": correct,
            "accuracy": correct as f64 / data.labels.len() as f64,
            "mean_loss": loss / data.labels.len() as f64,
            "confusion": confusion
        }))
    }

    pub fn fit(
        &mut self,
        data: &Data,
        epochs: usize,
        batch: usize,
        rate: f32,
        seed: u64,
    ) -> Result<Value, String> {
        self.check_data(data)?;
        if !(1..=1000).contains(&epochs)
            || !(1..=4096).contains(&batch)
            || !rate.is_finite()
            || !(1e-6..=0.1).contains(&rate)
        {
            return Err("epochs must be 1–1000, batch size 1–4096 and rate 0.000001–0.1".into());
        }
        let work = (self.weights.len() as u128) * (data.labels.len() as u128) * (epochs as u128);
        if work > 20_000_000_000 {
            return Err("requested training is too large for one call; reduce epochs, hidden units or dataset size".into());
        }

        let (w1_len, b1_len, w2_len, _) = lengths(self.spec, self.units);
        let w2_offset = w1_len + b1_len;
        let b2_offset = w2_offset + w2_len;
        let n = self.spec.inputs();
        let mut rng = Rng(seed);
        let mut order: Vec<_> = (0..data.labels.len()).collect();
        let mut state = Adam::new(self.weights.len());
        let mut gradient = vec![0.0; self.weights.len()];
        let mut hidden = vec![0.0; self.units];
        let mut hidden_delta = vec![0.0; self.units];
        let mut logits = vec![0.0; self.spec.classes];
        let mut history = Vec::with_capacity(epochs);

        for epoch in 1..=epochs {
            for i in (1..order.len()).rev() {
                let j = (rng.next() % (i as u64 + 1)) as usize;
                order.swap(i, j);
            }
            let mut rolling_loss = 0.0_f64;
            for batch_indices in order.chunks(batch) {
                gradient.fill(0.0);
                for &index in batch_indices {
                    let x = data.image(index);
                    let y = data.labels[index];
                    self.forward(x, &mut hidden, &mut logits);
                    let target = logits[y];
                    let normalizer = softmax(&mut logits);
                    rolling_loss += f64::from(normalizer - target);
                    logits[y] -= 1.0;
                    hidden_delta.fill(0.0);
                    for (k, &delta) in logits.iter().enumerate() {
                        gradient[b2_offset + k] += delta;
                        let offset = w2_offset + k * self.units;
                        for (j, &activation) in hidden.iter().enumerate() {
                            gradient[offset + j] += delta * activation;
                            hidden_delta[j] += delta * self.weights[offset + j];
                        }
                    }
                    for (j, &activation) in hidden.iter().enumerate() {
                        if activation <= 0.0 {
                            continue;
                        }
                        let delta = hidden_delta[j];
                        gradient[w1_len + j] += delta;
                        for (&feature, target) in x.iter().zip(&mut gradient[j * n..(j + 1) * n]) {
                            *target += delta * feature;
                        }
                    }
                }
                state.step(&mut self.weights, &gradient, batch_indices.len(), rate);
            }
            if !rolling_loss.is_finite()
                || self.weights.iter().any(|w| !w.is_finite() || w.abs() > 1e6)
            {
                return Err("training diverged; lower the learning rate".into());
            }
            let epoch_number = self.trained_epochs.saturating_add(epoch);
            history.push(json!({"epoch": epoch_number, "training_loss": rolling_loss / data.labels.len() as f64}));
        }
        self.trained_epochs = self.trained_epochs.saturating_add(epochs);
        Ok(json!({"history": history, "trained_epochs": self.trained_epochs}))
    }
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..values.len() {
        if values[i] > values[best] {
            best = i;
        }
    }
    best
}

// In-place probability normalization; also return logsumexp for stable cross entropy.
fn softmax(values: &mut [f32]) -> f32 {
    let max = values[argmax(values)];
    let mut sum = 0.0;
    for v in values.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in values {
        *v /= sum;
    }
    max + sum.ln()
}

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    b1: f32,
    b2: f32,
}

impl Adam {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
            b1: 1.0,
            b2: 1.0,
        }
    }

    fn step(&mut self, weights: &mut [f32], gradient: &[f32], count: usize, rate: f32) {
        self.b1 *= 0.9;
        self.b2 *= 0.999;
        for (i, &g) in gradient.iter().enumerate() {
            let avg = g / count as f32;
            self.m[i] = 0.9 * self.m[i] + 0.1 * avg;
            self.v[i] = 0.999 * self.v[i] + 0.001 * avg * avg;
            let m_hat = self.m[i] / (1.0 - self.b1);
            let v_hat = self.v[i] / (1.0 - self.b2);
            weights[i] -= rate * m_hat / (v_hat.sqrt() + 1e-8);
        }
    }
}
