use super::*;

fn parse(name: &str) -> Option<u32> {
    let n = name.strip_prefix("step_")?.parse::<u32>().ok()?;
    (n > 0 && name == format!("step_{n}")).then_some(n)
}
fn base(p: &Project, run: &str) -> Result<PathBuf> {
    Ok(p.record(records::RUNS, run)?.join("checkpoints"))
}
fn directory(path: &Path) -> Result<bool> {
    match path.symlink_metadata() {
        Ok(m) if m.is_dir() => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
        _ => Err(Invalid("checkpoint directory")),
    }
}
pub(super) fn steps(p: &Project, run: &str) -> Result<Vec<u32>> {
    let root = base(p, run)?;
    if !directory(&root)? {
        return Ok(vec![]);
    }
    let mut steps = vec![];
    for item in fs::read_dir(root)? {
        let e = item?;
        if !e.file_type()?.is_dir() {
            return Err(Invalid("checkpoint directory"));
        }
        steps.push(
            e.file_name()
                .to_str()
                .and_then(parse)
                .ok_or(Invalid("checkpoint name"))?,
        );
    }
    steps.sort_unstable();
    Ok(steps)
}

impl Identity {
    // Offline structural checks only. Loading also requires an identical
    // binding rederived from the live target, project, Run and media.
    pub(super) fn contract(&self, config: &RunConfig) -> Result<Contract> {
        let l = &self.layout;
        let path = match l.path {
            0 => TrainingPath::Photo,
            1 => TrainingPath::Fixed,
            2 => TrainingPath::Internal,
            3 => TrainingPath::Replacement,
            _ => return Err(Invalid("checkpoint training path")),
        };
        Ok(Contract {
            engine: self.engine.clone(),
            backend: self.backend.clone(),
            binding: Binding {
                dataset: self.fingerprint,
                run: self.run.parse().map_err(|_| Invalid("checkpoint run"))?,
                asset: self.asset,
                lineage: self
                    .source
                    .map(|(source_run, source_step, record)| Lineage {
                        source_run,
                        source_step,
                        record,
                    }),
            },
            split: config.sample_to_image.iter().map(|i| i.0).collect(),
            seed: l.seed,
            schedule: Schedule {
                initial: config.rates,
                position_end: f64::from_bits(l.end_bits),
                steps: config.max_steps,
            },
            path,
            split_step: l.split_step,
            degree: l.degree,
            initial_count: l.initial_count,
            bounds: l.bounds_bits.map(|v| v.map(f64::from_bits)),
        })
    }

    pub(super) fn matches(&self, expected: &Self) -> Result<()> {
        if self.version != expected.version {
            return Err(Invalid("checkpoint version"));
        }
        if self.engine != expected.engine {
            return Err(Invalid("checkpoint engine"));
        }
        if self.backend != expected.backend {
            return Err(Invalid("checkpoint backend"));
        }
        if self.project != expected.project || self.run != expected.run {
            return Err(Invalid("checkpoint run"));
        }
        if self.dataset != expected.dataset || self.fingerprint != expected.fingerprint {
            return Err(Invalid("checkpoint dataset"));
        }
        if self.parent != expected.parent || self.source != expected.source {
            return Err(Invalid("checkpoint lineage"));
        }
        if self.branch != expected.branch || self.asset != expected.asset {
            return Err(Invalid("checkpoint branch"));
        }
        if self != expected {
            return Err(Invalid("checkpoint configuration"));
        }
        Ok(())
    }
}

pub(super) fn read(p: &Project, config: &RunConfig, step: u32) -> Result<Checkpoint> {
    let path = base(p, &config.run_id)?.join(format!("step_{step}"));
    if !directory(&path)? {
        return Err(Invalid("missing checkpoint"));
    }
    let mut names = Vec::new();
    for entry in fs::read_dir(&path)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            return Err(Invalid("checkpoint file type"));
        }
        names.push(entry.file_name());
    }
    let mut expected = [FILES[0], FILES[1], FILES[2], MANIFEST, SEAL];
    expected.sort();
    names.sort();
    if names != expected {
        return Err(Invalid("checkpoint file set"));
    }
    let raw = records::file_bytes(&path.join(MANIFEST))?;
    if records::file_bytes(&path.join(SEAL))? != Sha256::digest(&raw)[..] {
        return Err(Invalid("checkpoint manifest checksum"));
    }
    let index: Index = records::decode(&raw)?;
    if encode(&index)? != raw {
        return Err(Invalid("checkpoint manifest encoding"));
    }
    let id = &index.identity;
    if id.version != VERSION {
        return Err(Invalid("checkpoint version"));
    }
    if id.engine != ENGINE {
        return Err(Invalid("checkpoint engine"));
    }
    if index.step != step || step > config.max_steps {
        return Err(Invalid("checkpoint step"));
    }
    if id.project != p.metadata.project_id || id.run != config.run_id {
        return Err(Invalid("checkpoint run"));
    }
    if id.dataset != config.dataset_id {
        return Err(Invalid("checkpoint dataset"));
    }
    if id.branch != config.branch {
        return Err(Invalid("checkpoint branch"));
    }
    if id.parent != config.parent_run || id.source.map(|s| s.0.to_string()) != id.parent {
        return Err(Invalid("checkpoint lineage"));
    }
    if id.run_sha256 != digest(config)? {
        return Err(Invalid("checkpoint configuration"));
    }
    let mut bytes = vec![];
    for (block, file) in index.blocks.iter().zip(FILES) {
        // Never use the manifest as a path or allocation hint.
        if block.file != file {
            return Err(Invalid("checkpoint path"));
        }
        let start = bytes.len();
        let mut input = File::open(path.join(file))?;
        if input.metadata()?.len() != block.length {
            return Err(Invalid("checkpoint length"));
        }
        let length = io::copy(&mut input, &mut bytes)?;
        if length != block.length {
            return Err(Invalid("checkpoint length"));
        }
        if Sha256::digest(&bytes[start..])[..] != block.sha256 {
            return Err(Invalid("checkpoint checksum"));
        }
    }
    if index.blocks != check_payload(&id.contract(config)?, step, &bytes, None)? {
        return Err(Invalid("checkpoint block boundary"));
    }
    Ok(Checkpoint { index, bytes })
}

impl Checkpoint {
    pub(crate) fn write(
        &self,
        p: &Project,
        mut progress: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let run = &self.index.identity.run;
        let root = base(p, run)?;
        if !directory(&root)? {
            fs::create_dir(&root)?;
        }
        let dir = root.join(format!("step_{}", self.index.step));
        fs::create_dir(&dir)?;
        let mut write = |file: &str, bytes: &[u8]| -> Result<()> {
            let mut f = File::create_new(dir.join(file))?;
            f.write_all(bytes)?;
            f.sync_all()?;
            progress()
        };
        let mut tail = &self.bytes[..];
        for block in &self.index.blocks {
            let (part, next) = tail.split_at(block.length as usize);
            write(&block.file, part)?;
            tail = next;
        }
        let raw = encode(&self.index)?;
        write(MANIFEST, &raw)?;
        write(SEAL, &Sha256::digest(raw))?;
        for path in [&*dir, &*root, root.parent().unwrap()] {
            File::open(path)?.sync_all()?;
        }
        let saved = read(p, &p.run(run)?.config, self.index.step)?;
        if saved.index != self.index || saved.bytes != self.bytes {
            return Err(ProjectError::Changed);
        }
        progress()
    }
}

// Catalog pins must be checkable with the media volume disconnected.
// The generation inventory covers the manifest and seal as well as each block.
pub(crate) fn pin(p: &Project, files: &mut BTreeMap<String, Hash>) -> Result<()> {
    for run in p.run_ids()? {
        let steps = steps(p, &run)?;
        if steps.is_empty() {
            continue;
        }
        let config = p.run(&run)?.config;
        let mut first: Option<Identity> = None;
        for step in steps {
            let path = base(p, &run)?.join(format!("step_{step}"));
            let checkpoint = match read(p, &config, step) {
                Ok(checkpoint) => checkpoint,
                Err(_) => {
                    // Preserve a damaged sibling byte-for-byte so a later
                    // healthy checkpoint can still be published and inspected.
                    for name in [FILES[0], FILES[1], FILES[2], MANIFEST, SEAL] {
                        let file = path.join(name);
                        if !file.is_file() {
                            return Err(Invalid("checkpoint file set"));
                        }
                        files.insert(
                            format!("training/runs/{run}/checkpoints/step_{step}/{name}"),
                            records::hash_file(&file)?,
                        );
                    }
                    continue;
                }
            };
            if let Some(id) = &first {
                id.matches(&checkpoint.index.identity)?;
            }
            let prefix = format!("training/runs/{run}/checkpoints/step_{step}");
            for block in checkpoint.index.blocks {
                files.insert(format!("{prefix}/{}", block.file), block.sha256);
            }
            for name in [MANIFEST, SEAL] {
                let key = format!("{prefix}/{name}");
                files.insert(key.clone(), records::hash_file(&p.root.join(key))?);
            }
            first = Some(checkpoint.index.identity);
        }
    }
    Ok(())
}

// Sealed #169 manifests already retain every block owner. Include the
// independent initial versions in #173's training roots as well. Retrain
// sources are pinned by Workspace::protected and their baked asset is
// verified by RunStore, outside the generation collector.
pub(crate) fn initial_versions(p: &Project) -> Result<Vec<PointVersion>> {
    let mut roots = Vec::new();
    for run in p.run_ids()? {
        if let Some(&step) = steps(p, &run)?.first() {
            let identity = read(p, &p.run(&run)?.config, step)?.index.identity;
            if identity.parent.is_none() {
                let version = PointVersion {
                    asset: AssetId(identity.asset),
                    topology: 0,
                    data: 0,
                };
                crate::gaussian::manifest(&p.root, version)?;
                roots.push(version);
            }
        }
    }
    Ok(roots)
}

/// #173 only removes interrupted writes in the exact private layout.
/// Run replacement can transiently copy its extensions to a record stage.
pub(crate) fn stage_entry(relative: &Path, file: bool) -> Option<bool> {
    let parts = relative
        .iter()
        .map(|s| s.to_str())
        .collect::<Option<Vec<_>>>()?;
    let tail = match parts.as_slice() {
        [
            "snapshot.pensieve",
            "training",
            "runs",
            id,
            "checkpoints",
            tail @ ..,
        ] if records::check_id(id).is_ok() => tail,
        [stage, "checkpoints", tail @ ..] if stage.starts_with(".pensieve-stage-") => tail,
        _ => return None,
    };
    Some(match tail {
        [] => !file,
        [step] => !file && parse(step).is_some(),
        [step, name] => {
            file && parse(step).is_some()
                && (FILES.contains(name) || [MANIFEST, SEAL].contains(name))
        }
        _ => false,
    })
}
