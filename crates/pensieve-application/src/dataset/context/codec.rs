//! Ordered, tagged little-endian blocks. Tags and lengths must match the
//! local schema exactly. No file-provided length ever drives allocation.
use super::*;

struct Writer(Vec<u8>);
impl Writer {
    fn header(&mut self, tag: &[u8; 4], n: usize) {
        self.0.extend(tag);
        self.0.extend((n as u64).to_le_bytes());
    }
    fn put(&mut self, tag: &[u8; 4], bytes: &[u8]) {
        self.header(tag, bytes.len());
        self.0.extend(bytes);
    }
    fn floats(&mut self, tag: &[u8; 4], values: &[f32]) {
        self.header(tag, std::mem::size_of_val(values));
        self.0.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    }
    fn model(&mut self, tags: [&[u8; 4]; 3], m: &PackedGaussians) {
        self.floats(tags[0], m.transforms());
        self.floats(tags[1], m.sh());
        self.floats(tags[2], m.opacity_logits());
    }
}

const CURRENT: [&[u8; 4]; 3] = [b"TRNS", b"COEF", b"OPAC"];
const BEFORE: [&[u8; 4]; 3] = [b"PRET", b"PREC", b"PREO"];
const AFTER: [&[u8; 4]; 3] = [b"POST", b"POSC", b"POSO"];
const MEAN: [&[u8; 4]; 3] = [b"MEAT", b"MEAC", b"MEAO"];
const VAR: [&[u8; 4]; 3] = [b"VART", b"VARC", b"VARO"];
const STATS: [&[u8; 4]; 3] = [b"WGHT", b"VISA", b"RADI"];

pub(super) fn encode(
    views: &[View],
    s: &Snapshot,
    r: StepReport,
    h: Option<SplitHistory>,
) -> Vec<u8> {
    let m = &s.manifest;
    let c = &m.contract;
    let mut w = Writer(b"PCTX".to_vec());
    w.0.extend(VERSION.to_le_bytes());
    w.0.extend(0u64.to_le_bytes());
    for (tag, data, _) in binding(c, views) {
        w.put(tag, &data);
    }
    w.put(b"STEP", &m.step.to_le_bytes());
    w.put(b"CURS", &m.cursor.to_le_bytes());
    w.put(b"ADAM", &m.adam_count.to_le_bytes());
    w.put(b"PARN", &m.split_parent.unwrap_or_default().to_le_bytes());
    for (tag, data, _) in progress(c, m.step, m.split_parent) {
        w.put(tag, &data);
    }
    let mut order: Vec<_> = (0..views.len()).collect();
    if let Some(seed) = c.seed {
        permutation(&mut order, seed, m.cursor / views.len() as u64);
    }
    w.put(b"PERM", &words(order.into_iter().map(|i| i as u64)));
    w.put(b"GENS", &words([m.topology, m.data, m.last_issued]));
    w.put(b"PIDS", &words(m.ids.iter().copied()));
    if c.path == Path::Replacement && m.split_parent.is_some() {
        // The validated endpoint comes from the actual tagged device rows.
        let retired = (1..=c.initial_count).filter(|id| !m.ids.contains(id));
        w.put(b"RETI", &words(retired));
    }
    w.put(b"SAMP", &r.sample.0.to_le_bytes());
    w.put(b"LOSS", &r.loss.to_le_bytes());
    w.put(b"SEEN", &r.visible.to_le_bytes());
    w.model(CURRENT, &s.model);
    for (tags, planes) in [
        (MEAN, Some(&s.adam.first)),
        (VAR, Some(&s.adam.second)),
        (STATS, s.statistics.as_ref()),
    ] {
        if let Some(planes) = planes {
            for (tag, p) in tags.into_iter().zip(planes) {
                w.floats(tag, &p.values);
            }
        }
    }
    if let Some(h) = h {
        w.model(BEFORE, &h.before);
        w.model(AFTER, &h.after);
    }
    let len = w.0.len() as u64;
    w.0[8..16].copy_from_slice(&len.to_le_bytes());
    w.0.extend(Sha256::digest(&w.0));
    w.0
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let (value, tail) = self.0.split_at_checked(n).ok_or(Error::Truncated)?;
        self.0 = tail;
        Ok(value)
    }
    fn block(&mut self, tag: &[u8; 4], len: usize) -> Result<&'a [u8], Error> {
        if self.take(4)? != tag {
            return Err(Error::Layout);
        }
        if self.take(8)? != (len as u64).to_le_bytes() {
            return Err(Rejection::Dimensions.into());
        }
        self.take(len)
    }
    fn check(&mut self, expected: Vec<Block>) -> Result<(), Error> {
        for (tag, bytes, e) in expected {
            if self.block(tag, bytes.len())? != bytes {
                return Err(e);
            }
        }
        Ok(())
    }
    fn u32(&mut self, tag: &[u8; 4]) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(
            self.block(tag, 4)?.try_into().map_err(|_| Error::Layout)?,
        ))
    }
    fn u64(&mut self, tag: &[u8; 4]) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(
            self.block(tag, 8)?.try_into().map_err(|_| Error::Layout)?,
        ))
    }
    fn words(&mut self, tag: &[u8; 4], count: usize) -> Result<Vec<u64>, Error> {
        let bytes = self.block(tag, count.checked_mul(8).ok_or(Error::Layout)?)?;
        Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(u64::from_le_bytes)
            .collect())
    }
    fn floats(&mut self, tag: &[u8; 4], n: usize) -> Result<Vec<f32>, Error> {
        let bytes = self.block(tag, n.checked_mul(4).ok_or(Error::Layout)?)?;
        let v: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        Ok(v)
    }
    fn model(&mut self, tags: [&[u8; 4]; 3], n: usize, k: usize) -> Result<PackedGaussians, Error> {
        PackedGaussians::from_parts(
            n,
            k,
            self.floats(tags[0], n * 10)?,
            self.floats(tags[1], n * k * 3)?,
            self.floats(tags[2], n)?,
        )
        .map_err(|_| Rejection::Dimensions.into())
    }
    fn plane(&mut self, tag: &[u8; 4], shape: &[usize]) -> Result<Plane, Error> {
        Ok(Plane {
            shape: shape.to_vec(),
            values: self.floats(tag, shape.iter().product())?,
        })
    }
}

pub(super) fn decode(views: &[View], c: &Contract, bytes: &[u8]) -> Result<Decoded, Error> {
    let mut r = Reader(bytes);
    if r.take(4)? != b"PCTX" || r.take(4)? != VERSION.to_le_bytes() {
        return Err(Rejection::Version.into());
    }
    let length = u64::from_le_bytes(r.take(8)?.try_into().map_err(|_| Error::Layout)?);
    let total = length.checked_add(32).ok_or(Error::Layout)?;
    if total > bytes.len() as u64 {
        return Err(Error::Truncated);
    }
    if total != bytes.len() as u64 || length < 16 {
        return Err(Error::Layout);
    }
    let (body, digest) = bytes.split_at(length as usize);
    if Sha256::digest(body)[..] != *digest {
        return Err(Error::Integrity);
    }
    let mut r = Reader(&body[16..]);
    r.check(binding(c, views))?;
    let step = r.u32(b"STEP")?;
    if step == 0 || step > c.schedule.steps {
        return Err(Rejection::Step.into());
    }
    let cursor = r.u64(b"CURS")?;
    if cursor != u64::from(step) {
        return Err(Rejection::Cursor.into());
    }
    let adam_count = r.u32(b"ADAM")?;
    let parent = r.u64(b"PARN")?;
    let split_parent = (parent != 0).then_some(parent);
    let grown = c.split_step.is_some_and(|t| t <= step);
    if grown != split_parent.is_some() || parent > c.initial_count {
        return Err(Rejection::Identity.into());
    }
    r.check(progress(c, step, split_parent))?;
    let order: Vec<_> = r
        .words(b"PERM", views.len())?
        .into_iter()
        .map(|x| usize::try_from(x).map_err(|_| Error::Permutation))
        .collect::<Result<_, _>>()?;
    let mut expected: Vec<_> = (0..views.len()).collect();
    if let Some(seed) = c.seed {
        permutation(&mut expected, seed, cursor / views.len() as u64);
    }
    if order != expected {
        return Err(Error::Permutation);
    }
    // The local gate was validated when bound. N <= u32::MAX, K <= 25.
    let n = c.rows_at(step) as usize;
    let k = (c.degree as usize + 1).pow(2);
    let gens = r.words(b"GENS", 3)?;
    let manifest = Manifest {
        version: VERSION,
        contract: c.clone(),
        fields: c.fields(),
        dtype: Dtype::F32,
        step,
        cursor,
        adam_count,
        split_parent,
        topology: gens[0],
        data: gens[1],
        last_issued: gens[2],
        ids: r.words(b"PIDS", n)?,
    };
    if c.path == Path::Replacement && grown && r.u64(b"RETI")? != 2 {
        return Err(Rejection::Identity.into());
    }
    let report = StepReport {
        step,
        sample: TrainingSample(r.u64(b"SAMP")?),
        loss: f32::from_bits(r.u32(b"LOSS")?),
        visible: r.u32(b"SEEN")?,
        rates: c.schedule.rates(step - 1).map_err(|_| Error::Report)?,
    };
    let model = r.model(CURRENT, n, k)?;
    let adam = AdamState {
        first: [
            r.plane(MEAN[0], &[n, 10])?,
            r.plane(MEAN[1], &[n, k, 3])?,
            r.plane(MEAN[2], &[n])?,
        ],
        second: [
            r.plane(VAR[0], &[n, 10])?,
            r.plane(VAR[1], &[n, 1, 1])?,
            r.plane(VAR[2], &[n])?,
        ],
    };
    let statistics = if c.path == Path::Photo {
        None
    } else {
        Some([
            r.plane(STATS[0], &[n])?,
            r.plane(STATS[1], &[n])?,
            r.plane(STATS[2], &[n])?,
        ])
    };
    let split = if grown {
        Some(SplitHistory {
            before: r.model(BEFORE, 4, 4)?,
            after: r.model(AFTER, n, 4)?,
        })
    } else {
        None
    };
    if !r.0.is_empty() {
        return Err(Error::Layout);
    }
    let state = Snapshot {
        manifest,
        model,
        adam,
        statistics,
    };
    c.validate(&state)?;
    Ok(Decoded {
        state,
        report,
        split,
        order,
    })
}
