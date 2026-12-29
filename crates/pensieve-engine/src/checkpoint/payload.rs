//! Inspect the v1 PCTX envelope before a step can be selected. In particular,
//! the adapter accepts *any* compatible step, while a directory selects one.
//! Keep the original byte stream intact for the adapter's semantic checks,
//! private upload and consumer swap. No allocation uses a file length.
use super::*;

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Rejection> {
        let (value, rest) = self.0.split_at_checked(n).ok_or(Rejection::Dimensions)?;
        self.0 = rest;
        Ok(value)
    }
    fn block(&mut self, tag: &[u8; 4], len: usize) -> Result<&'a [u8], Rejection> {
        if self.take(4)? != tag || self.take(8)? != (len as u64).to_le_bytes() {
            return Err(Rejection::Dimensions);
        }
        self.take(len)
    }
    fn expect(&mut self, tag: &[u8; 4], bytes: &[u8], why: Rejection) -> Result<(), Rejection> {
        if self.block(tag, bytes.len())? != bytes {
            return Err(why);
        }
        Ok(())
    }
}

fn words(values: impl IntoIterator<Item = u64>) -> Vec<u8> {
    values.into_iter().flat_map(u64::to_le_bytes).collect()
}

impl Contract {
    /// Return the exact context, parameter, and optimizer/refinement ranges.
    /// The storage layer verifies the trailing SHA-256. On publication compare
    /// the device readback too, including signed zero and reduced SH variance.
    pub fn payload_blocks<'a>(
        &self,
        step: u32,
        bytes: &'a [u8],
        capture: Option<&Snapshot>,
    ) -> Result<[&'a [u8]; 3], Rejection> {
        use Rejection::*;
        self.check()?;
        if step == 0 || step > self.schedule.steps {
            return Err(Step);
        }
        if let Some(s) = capture {
            self.validate(s)?;
            if s.manifest.step != step {
                return Err(Step);
            }
        }
        let mut r = Reader(bytes);
        if r.take(4)? != b"PCTX" || r.take(4)? != VERSION.to_le_bytes() {
            return Err(Version);
        }
        if r.take(8)? != (bytes.len() as u64).saturating_sub(32).to_le_bytes() {
            return Err(Dimensions);
        }
        r.expect(b"ENGN", self.engine.as_bytes(), Engine)?;
        r.expect(b"BACK", self.backend.as_bytes(), Backend)?;
        let b = &self.binding;
        r.expect(b"DATA", &b.dataset, Dataset)?;
        let mut branch = words([b.run, b.asset]);
        branch.push(b.lineage.is_some() as u8);
        if let Some(l) = &b.lineage {
            branch.extend(l.source_run.to_le_bytes());
            branch.extend(l.source_step.to_le_bytes());
            branch.extend(l.record);
        }
        r.expect(b"RUNS", &branch, Branch)?;
        let len = self.split.len();
        r.expect(b"VIEW", &words(self.split.iter().copied()), Dataset)?;
        let mut config = words(self.schedule.initial.named().map(|(_, v)| v.to_bits()));
        config.extend(self.schedule.position_end.to_le_bytes());
        config.extend(self.schedule.steps.to_le_bytes());
        config.push(self.path as u8);
        config.extend(self.split_step.unwrap_or_default().to_le_bytes());
        r.expect(b"CONF", &config, Configuration)?;
        r.expect(b"SIZE", &self.initial_count.to_le_bytes(), Dimensions)?;
        r.expect(b"TYPE", &[super::Dtype::F32 as u8], Dtype)?;
        r.expect(
            b"BBOX",
            &words(self.bounds.into_iter().flatten().map(f64::to_bits)),
            Bounds,
        )?;
        r.block(b"CAMS", len * 145)?;
        r.expect(b"FILT", &[0; 3], Filter)?;
        let degree = u64::from(self.degree);
        r.expect(b"SHLV", &words([degree, degree, 0, 0]), Degree)?;
        r.expect(b"STEP", &step.to_le_bytes(), Step)?;
        let pos = u64::from(step);
        r.expect(b"CURS", &pos.to_le_bytes(), Cursor)?;
        r.expect(b"ADAM", &step.to_le_bytes(), AdamCount)?;
        let grown = self.split_step.is_some_and(|s| s <= step);
        let parent = u64::from_le_bytes(r.block(b"PARN", 8)?.try_into().unwrap());
        if (parent != 0) != grown
            || parent > self.initial_count
            || capture.is_some_and(|s| s.manifest.split_parent.unwrap_or_default() != parent)
        {
            return Err(Identity);
        }
        let n = self.initial_count + u64::from(grown);
        let trigger = u64::from(self.split_step.unwrap_or_default());
        let last = if grown { trigger } else { 0 };
        let phase = match (self.split_step, grown) {
            (None, _) => 0,
            (_, false) => 1,
            (_, true) if last == pos => 2,
            _ => 3,
        };
        r.expect(
            b"REFN",
            &words([
                phase,
                trigger,
                last,
                pos - last,
                0,
                0,
                grown as u64,
                grown as u64,
                0,
                0,
                parent,
                if grown { 5 } else { 0 },
                if trigger == 0 {
                    0
                } else {
                    0.1f32.to_bits().into()
                },
                if trigger == 0 {
                    0
                } else {
                    self.initial_count + 1
                },
            ]),
            Refinement,
        )?;
        let size = len as u64;
        let (epoch, slot) = (pos / size, pos % size);
        r.expect(b"EPCH", &words([epoch, slot]), Cursor)?;
        let mut order = (0..len).collect::<Vec<_>>();
        if let Some(seed) = self.seed {
            let state = (seed ^ epoch.wrapping_mul(0xd1342543de82ef95))
                .wrapping_add((size - 1).wrapping_mul(0x9e3779b97f4a7c15));
            r.expect(b"RNGS", &words([seed, size - 1, state]), Configuration)?;
            r.expect(b"HEAD", &words([pos, slot]), Cursor)?;
            permutation(&mut order, seed, epoch);
        }
        r.expect(
            b"NATV",
            &words([if trigger == 0 { 0 } else { 128 }, grown as u64, 0, 0]),
            Configuration,
        )?;
        r.expect(b"PERM", &words(order.into_iter().map(|i| i as u64)), Cursor)?;
        r.expect(
            b"GENS",
            &words([2 * grown as u64, pos + 3 * grown as u64, n]),
            Generation,
        )?;
        let ids = r.block(b"PIDS", n as usize * 8)?;
        for (i, id) in ids.as_chunks::<8>().0.iter().enumerate() {
            let index = i as u64;
            let expected = if grown {
                if i == 0 { n } else { index }
            } else {
                index + 1
            };
            if *id != expected.to_le_bytes() {
                return Err(Identity);
            }
        }
        let sample = self.epoch_order(pos - 1)[(step - 1) as usize % len];
        r.expect(b"SAMP", &sample.to_le_bytes(), Cursor)?;
        let loss = f32::from_le_bytes(r.block(b"LOSS", 4)?.try_into().unwrap());
        let seen = u32::from_le_bytes(r.block(b"SEEN", 4)?.try_into().unwrap());
        if !loss.is_finite()
            || loss < 0.
            || u64::from(seen) > n - u64::from(self.split_step == Some(step))
        {
            return Err(OutOfSync);
        }
        let context = bytes.len() - r.0.len();
        let n = n as usize;
        let k = (self.degree as usize + 1).pow(2) * 3;
        let model = capture.map(|s| &s.model);
        for (tag, width, expected) in [
            (b"TRNS", 10, model.map(|p| p.transforms())),
            (b"COEF", k, model.map(|p| p.sh())),
            (b"OPAC", 1, model.map(|p| p.opacity_logits())),
        ] {
            r.plane(tag, n * width, expected, false)?;
        }
        let optimizer = bytes.len() - r.0.len();
        for (tags, widths, planes, positive) in [
            (
                [b"MEAT", b"MEAC", b"MEAO"],
                [10, k, 1],
                capture.map(|s| &s.adam.first),
                false,
            ),
            (
                [b"VART", b"VARC", b"VARO"],
                [10, 1, 1],
                capture.map(|s| &s.adam.second),
                true,
            ),
            (
                [b"WGHT", b"VISA", b"RADI"],
                [1, 1, 1],
                capture.and_then(|s| s.statistics.as_ref()),
                true,
            ),
        ] {
            if self.path == Path::Photo && tags[0] == b"WGHT" {
                break;
            }
            for i in 0..3 {
                r.plane(
                    tags[i],
                    n * widths[i],
                    planes.map(|p| p[i].values.as_slice()),
                    positive,
                )?;
            }
        }
        if grown {
            for (rows, tags) in [
                (4, [b"PRET", b"PREC", b"PREO"]),
                (5, [b"POST", b"POSC", b"POSO"]),
            ] {
                for (tag, width) in tags.into_iter().zip([10, k, 1]) {
                    r.plane(tag, rows * width, None, false)?;
                }
            }
        }
        if r.0.len() != 32 {
            return Err(Dimensions);
        }
        Ok([
            &bytes[..context],
            &bytes[context..optimizer],
            &bytes[optimizer..],
        ])
    }
}
impl Reader<'_> {
    fn plane(
        &mut self,
        tag: &[u8; 4],
        count: usize,
        expected: Option<&[f32]>,
        positive: bool,
    ) -> Result<(), Rejection> {
        let bytes = self.block(tag, count * 4)?;
        for (i, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
            let v = f32::from_le_bytes(*word);
            if !v.is_finite()
                || (positive && v < 0.)
                || expected.is_some_and(|p| p[i].to_bits() != v.to_bits())
            {
                return Err(Rejection::OutOfSync);
            }
        }
        Ok(())
    }
}
