use super::*;
use std::{collections::BTreeMap, fs, process::Command};

pub type Bytes = BTreeMap<String, Vec<u8>>;

// Batch all fields into a single system shasum invocation. No new dependency.
pub fn hashes<'a>(fields: impl IntoIterator<Item = &'a [u8]>) -> Vec<String> {
    let dir = tempfile::tempdir().unwrap();
    let mut command = Command::new("/usr/bin/shasum");
    command.args(["-a", "256"]).current_dir(dir.path());
    let mut n = 0;
    for field in fields {
        let file = n.to_string();
        fs::write(dir.path().join(&file), field).unwrap();
        command.arg(file);
        n += 1;
    }
    let out = command.output().unwrap();
    assert!(out.status.success());
    let values: Vec<_> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .enumerate()
        .map(|(i, line)| {
            let (hash, name) = line.split_at(64);
            assert_eq!(name.trim(), i.to_string());
            hash.to_owned()
        })
        .collect();
    assert_eq!(values.len(), n);
    values
}

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn words(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn rates(r: pensieve_engine::LearningRates) -> Vec<u8> {
    r.named()
        .into_iter()
        .flat_map(|(_, x)| x.to_le_bytes())
        .collect()
}

pub fn blocks(s: &Snapshot) -> Bytes {
    use Field::*;
    let m = &s.manifest;
    let c = &m.contract;
    let binding = &c.binding;
    let mut bytes = Bytes::new();
    for field in &m.fields {
        let value = match field {
            Version => m.version.to_le_bytes().to_vec(),
            Engine => c.engine.as_bytes().to_vec(),
            Backend => c.backend.as_bytes().to_vec(),
            Dataset => binding.dataset.to_vec(),
            Branch => {
                let mut v = words(&[binding.run, binding.asset]);
                v.push(binding.lineage.is_some() as u8);
                if let Some(l) = &binding.lineage {
                    v.extend(l.source_run.to_le_bytes());
                    v.extend(l.source_step.to_le_bytes());
                    v.extend(l.record);
                }
                v
            }
            Split => words(&c.split),
            Seed => c.seed.unwrap().to_le_bytes().to_vec(),
            AdamCount => m.adam_count.to_le_bytes().to_vec(),
            SplitParent => m.split_parent.unwrap_or_default().to_le_bytes().to_vec(),
            Cursor => m.cursor.to_le_bytes().to_vec(),
            Schedule => {
                let mut v = rates(c.schedule.initial);
                v.extend(c.schedule.position_end.to_le_bytes());
                v.extend(c.schedule.steps.to_le_bytes());
                v
            }
            Path => {
                let mut v = vec![c.path as u8];
                v.extend(c.split_step.unwrap_or_default().to_le_bytes());
                v
            }
            Degree => c.degree.to_le_bytes().to_vec(),
            Dtype => vec![m.dtype as u8],
            InitialCount => c.initial_count.to_le_bytes().to_vec(),
            Bounds => c
                .bounds
                .into_iter()
                .flatten()
                .flat_map(f64::to_le_bytes)
                .collect(),
            Step => m.step.to_le_bytes().to_vec(),
            Generation => words(&[m.topology, m.data]),
            Ids => words(&m.ids),
            LastIssued => m.last_issued.to_le_bytes().to_vec(),
            Transform => floats(s.model.transforms()),
            Sh => floats(s.model.sh()),
            Opacity => floats(s.model.opacity_logits()),
            MeanTransform => floats(&s.adam.first[0].values),
            MeanSh => floats(&s.adam.first[1].values),
            MeanOpacity => floats(&s.adam.first[2].values),
            VarianceTransform => floats(&s.adam.second[0].values),
            VarianceSh => floats(&s.adam.second[1].values),
            VarianceOpacity => floats(&s.adam.second[2].values),
            Weight => floats(&s.statistics.as_ref().unwrap()[0].values),
            Visibility => floats(&s.statistics.as_ref().unwrap()[1].values),
            Radius => floats(&s.statistics.as_ref().unwrap()[2].values),
            _ => panic!("unexpected persisted field {field:?}"),
        };
        assert!(!value.is_empty());
        bytes.insert(format!("{field:?}"), value);
    }
    assert_eq!(m.fields, c.fields());
    bytes
}

pub fn record(s: &Snapshot, report: StepReport, input: Vec<Plane>) -> Bytes {
    let mut bytes = blocks(s);
    let m = &s.manifest;
    bytes.insert(
        "EpochOrder".into(),
        words(&m.contract.epoch_order(m.cursor)),
    );
    bytes.insert("Sample".into(), report.sample.0.to_le_bytes().to_vec());
    bytes.insert("Rates".into(), rates(report.rates));
    bytes.insert("Loss".into(), report.loss.to_le_bytes().to_vec());
    bytes.insert("Visible".into(), report.visible.to_le_bytes().to_vec());
    for (i, p) in input.iter().enumerate() {
        bytes.insert(format!("Backward{i}"), floats(&p.values));
    }
    bytes
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::new(), |mut s, x| {
        write!(s, "{x:02x}").unwrap();
        s
    })
}

pub fn compare(path: &str, a: &[Bytes], b: &[Bytes]) {
    assert_eq!(a.len(), b.len());
    let digest = |run: &[Bytes]| hashes(run.iter().flat_map(|r| r.values().map(Vec::as_slice)));
    let mut hashes = digest(a).into_iter().zip(digest(b));
    let mut total = 0;
    let mut differences = 0;
    let mut unexpected = vec![];
    for (i, (left, right)) in a.iter().zip(b).enumerate() {
        let step = i + 1;
        assert!(left.keys().eq(right.keys()));
        for (name, x) in left {
            let y = &right[name];
            assert_eq!(x.len(), y.len());
            let (ha, hb) = hashes.next().unwrap();
            assert_eq!(ha == hb, x == y);
            total += 1;
            let mut offset = None;
            let mut changed = 0;
            let mut max = 0f64;
            if x != y {
                if differences == 0 {
                    println!("FIRST {path} {step} {name}");
                    // Only admit drift observed at the raster backward boundary,
                    // with identical incoming state and forward loss.
                    if !name.starts_with("Backward") || left["Loss"] != right["Loss"] {
                        unexpected.push((step, name));
                    }
                }
                differences += 1;
                if !matches!(
                    name.as_str(),
                    "Transform"
                        | "Sh"
                        | "Opacity"
                        | "MeanTransform"
                        | "MeanSh"
                        | "MeanOpacity"
                        | "VarianceTransform"
                        | "VarianceSh"
                        | "VarianceOpacity"
                        | "Weight"
                        | "Radius"
                        | "Loss"
                ) && !name.starts_with("Backward")
                {
                    unexpected.push((step, name));
                }
                for (j, (p, q)) in x
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(y.as_chunks::<4>().0)
                    .enumerate()
                {
                    if p != q {
                        offset.get_or_insert(j);
                        changed += 1;
                        max = max.max(
                            (f64::from(f32::from_le_bytes(*p)) - f64::from(f32::from_le_bytes(*q)))
                                .abs(),
                        );
                    }
                }
                println!("RAW {path} {step} {name} {} {}", hex(x), hex(y));
            }
            println!(
                "PAIR {path} {step} {name} {} {ha} {hb} {changed} {offset:?} {max:e}",
                x.len()
            );
        }
    }
    assert!(hashes.next().is_none());
    println!(
        "SUMMARY {path} steps={} pairs={total} differences={differences}",
        a.len()
    );
    assert!(unexpected.is_empty(), "{unexpected:?}");
}
