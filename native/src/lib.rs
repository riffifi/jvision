mod model;

use model::{Data, Model, Spec};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::sync::{Arc, Mutex, OnceLock};

const DATA: &str = "jvision_dataset";
const MODEL: &str = "jvision_model";
const MAX_PIXELS: usize = 8_000_000;
const MAX_ROWS: usize = 100_000;
const MAX_FILE: u64 = 64 * 1024 * 1024;

enum Item {
    Dataset(Arc<Data>),
    Model(Model),
}

#[derive(Default)]
struct Store {
    last: u64,
    values: HashMap<u64, Item>,
}

static ITEMS: OnceLock<Mutex<Store>> = OnceLock::new();

fn store() -> Result<std::sync::MutexGuard<'static, Store>, String> {
    ITEMS
        .get_or_init(|| Mutex::new(Store::default()))
        .lock()
        .map_err(|_| "jvision state poisoned".into())
}

fn add(item: Item, kind: &str) -> Result<Value, String> {
    let mut store = store()?;
    let id = store
        .last
        .checked_add(1)
        .ok_or("too many jvision handles")?;
    store.last = id;
    store.values.insert(id, item);
    Ok(ject_native::resource(id, kind))
}

fn as_id(value: Option<&Value>, kind: Option<&str>) -> Result<u64, String> {
    value
        .and_then(|v| v.get("$ject_resource"))
        .filter(|v| {
            let actual = v.get("type").and_then(Value::as_str);
            if let Some(expected) = kind {
                actual == Some(expected)
            } else {
                matches!(actual, Some(DATA) | Some(MODEL))
            }
        })
        .and_then(|v| v.get("id").and_then(Value::as_u64))
        .ok_or_else(|| format!("expected {}", kind.unwrap_or("a jvision dataset or model")))
}

fn int(args: &[Value], i: usize, name: &str) -> Result<u64, String> {
    args.get(i)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{name} must be a nonnegative integer"))
}

fn size(args: &[Value], i: usize, name: &str) -> Result<usize, String> {
    usize::try_from(int(args, i, name)?).map_err(|_| format!("{name} is too large"))
}

fn number(args: &[Value], i: usize, name: &str) -> Result<f32, String> {
    args.get(i)
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("{name} must be a finite number"))
}

fn string<'a>(args: &'a [Value], i: usize, name: &str) -> Result<&'a str, String> {
    args.get(i)
        .and_then(Value::as_str)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| format!("{name} must be a nonempty string"))
}

fn spec(args: &[Value], i: usize, scale_i: usize) -> Result<Spec, String> {
    Spec {
        width: size(args, i, "width")?,
        height: size(args, i + 1, "height")?,
        classes: size(args, i + 2, "classes")?,
        pixel_max: number(args, scale_i, "pixel_max")?,
    }
    .valid()
}

fn labels_count(spec: Spec, count: usize) -> Result<(), String> {
    if count == 0 || count > MAX_ROWS || count.saturating_mul(spec.inputs()) > MAX_PIXELS {
        return Err("dataset is empty or exceeds the jvision row/pixel budget".into());
    }
    Ok(())
}

fn read_text(path: &str) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("cannot open {path}: {e}"))?;
    if !file
        .metadata()
        .map_err(|e| format!("cannot inspect {path}: {e}"))?
        .is_file()
    {
        return Err("input must be a regular file".into());
    }
    let mut source = String::new();
    (&mut file)
        .take(MAX_FILE + 1)
        .read_to_string(&mut source)
        .map_err(|e| format!("cannot read {path}: {e}"))?;
    if source.len() as u64 > MAX_FILE {
        return Err("input exceeds 64 MiB".into());
    }
    Ok(source)
}

fn pixels(spec: Spec, arg: Option<&Value>) -> Result<Vec<f32>, String> {
    let values = arg
        .and_then(Value::as_array)
        .ok_or("image requires a flat, row-major pixel array")?;
    if values.len() != spec.inputs() {
        return Err(format!(
            "expected {} grayscale pixels, got {}",
            spec.inputs(),
            values.len()
        ));
    }
    values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let v = v
                .as_f64()
                .ok_or_else(|| format!("pixel {i} must be a number"))?;
            spec.normalize(v as f32)
                .map_err(|e| format!("pixel {i}: {e}"))
        })
        .collect()
}

fn parse_csv(spec: Spec, csv: &str) -> Result<Data, String> {
    let mut data = Data {
        spec,
        pixels: Vec::new(),
        labels: Vec::new(),
    };
    for (i, line) in csv.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let line_num = i + 1;
        labels_count(spec, data.labels.len() + 1)?;
        let mut fields = line.split(',').map(str::trim);
        for col in 1..=spec.inputs() {
            let value = fields
                .next()
                .and_then(|v| v.parse::<f32>().ok())
                .ok_or_else(|| format!("CSV row {line_num}, column {col}: expected a pixel"))?;
            data.pixels.push(
                spec.normalize(value)
                    .map_err(|e| format!("CSV row {line_num}, column {col}: {e}"))?,
            );
        }
        let label = fields
            .next()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v < spec.classes)
            .ok_or_else(|| {
                format!(
                    "CSV row {line_num}: class must be an integer from 0 to {}",
                    spec.classes - 1
                )
            })?;
        if fields.next().is_some() {
            return Err(format!(
                "CSV row {line_num}: expected {} fields",
                spec.inputs() + 1
            ));
        }
        data.labels.push(label);
    }
    labels_count(spec, data.labels.len())?;
    Ok(data)
}

fn dataset(args: &[Value]) -> Result<Value, String> {
    let spec = spec(args, 2, 5)?;
    let images = args
        .first()
        .and_then(Value::as_array)
        .ok_or("images must be an array")?;
    let labels = args
        .get(1)
        .and_then(Value::as_array)
        .ok_or("labels must be an array")?;
    labels_count(spec, images.len())?;
    if images.len() != labels.len() {
        return Err("images and labels must have the same length".into());
    }
    let mut data = Data {
        spec,
        pixels: Vec::with_capacity(images.len() * spec.inputs()),
        labels: Vec::with_capacity(labels.len()),
    };
    for (i, (image, label)) in images.iter().zip(labels).enumerate() {
        data.pixels
            .extend(pixels(spec, Some(image)).map_err(|e| format!("image {i}: {e}"))?);
        let label = label
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&v| v < spec.classes)
            .ok_or_else(|| {
                format!(
                    "label {i} must be an integer from 0 to {}",
                    spec.classes - 1
                )
            })?;
        data.labels.push(label);
    }
    add(Item::Dataset(Arc::new(data)), DATA)
}

fn save(model: &Model, path: &str) -> Result<Value, String> {
    // Refuse to overwrite any existing path, including a symlink.
    let file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .map_err(|e| format!("cannot create {path}: {e}"))?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer(&mut writer, model)
        .map_err(|e| format!("cannot encode checkpoint: {e}"))?;
    writer
        .flush()
        .map_err(|e| format!("cannot finish checkpoint: {e}"))?;
    Ok(Value::Null)
}

fn call(function: &str, args: Vec<Value>) -> Result<Value, String> {
    match function {
        "dataset" => dataset(&args),
        "load_csv" => {
            let spec = spec(&args, 1, 4)?;
            let source = read_text(string(&args, 0, "CSV path")?)?;
            let data = parse_csv(spec, &source)?;
            add(Item::Dataset(Arc::new(data)), DATA)
        }
        "classifier" => {
            let model = Model::new(
                spec(&args, 0, 4)?,
                size(&args, 3, "hidden")?,
                int(&args, 5, "seed")?,
            )?;
            add(Item::Model(model), MODEL)
        }
        "load" => {
            let source = read_text(string(&args, 0, "checkpoint path")?)?;
            let model: Model =
                serde_json::from_str(&source).map_err(|e| format!("invalid checkpoint: {e}"))?;
            add(Item::Model(model.validate()?), MODEL)
        }
        "__drop_resource" => {
            store()?.values.remove(&int(&args, 0, "resource id")?);
            Ok(Value::Null)
        }
        "info" => {
            let id = as_id(args.first(), None)?;
            match store()?.values.get(&id).ok_or("invalid jvision handle")? {
                Item::Model(model) => Ok(
                    json!({"spec": model.spec, "hidden": model.units, "trained_epochs": model.trained_epochs}),
                ),
                Item::Dataset(data) => Ok(json!({"spec": data.spec, "samples": data.labels.len()})),
            }
        }
        "sample" => {
            let id = as_id(args.first(), Some(DATA))?;
            let index = size(&args, 1, "sample index")?;
            let store = store()?;
            let Some(Item::Dataset(data)) = store.values.get(&id) else {
                return Err("invalid jvision dataset".into());
            };
            let label = data.labels.get(index).ok_or("sample index out of bounds")?;
            let pixels = data
                .image(index)
                .iter()
                .map(|v| v * data.spec.pixel_max)
                .collect::<Vec<_>>();
            Ok(json!({"pixels": pixels, "label": label}))
        }
        "predict" | "save" | "evaluate" | "fit" => {
            let model_id = as_id(args.first(), Some(MODEL))?;
            let mut store = store()?;
            let data = if matches!(function, "evaluate" | "fit") {
                let id = as_id(args.get(1), Some(DATA))?;
                let Some(Item::Dataset(data)) = store.values.get(&id) else {
                    return Err("invalid jvision dataset".into());
                };
                Some(Arc::clone(data))
            } else {
                None
            };
            let Some(Item::Model(model)) = store.values.get_mut(&model_id) else {
                return Err("invalid jvision model".into());
            };
            match function {
                "predict" => Ok(model.predict(&pixels(model.spec, args.get(1))?)),
                "save" => save(model, string(&args, 1, "checkpoint path")?),
                "evaluate" => model.evaluate(data.as_deref().ok_or("missing dataset")?),
                "fit" => {
                    let mut candidate = model.clone();
                    let report = candidate.fit(
                        data.as_deref().ok_or("missing dataset")?,
                        size(&args, 2, "epochs")?,
                        size(&args, 3, "batch size")?,
                        number(&args, 4, "rate")?,
                        int(&args, 5, "seed")?,
                    )?;
                    *model = candidate;
                    Ok(report)
                }
                _ => unreachable!(),
            }
        }
        _ => Err(format!("unknown jvision export: {function}")),
    }
}

ject_native::ject_plugin!(
    "jvision",
    [
        "dataset",
        "load_csv",
        "classifier",
        "fit",
        "evaluate",
        "predict",
        "sample",
        "info",
        "save",
        "load"
    ],
    call
);
