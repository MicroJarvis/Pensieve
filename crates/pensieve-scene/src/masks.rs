//! Independent point masks for one ordering of a Gaussian asset.
//! Offsets are local to this ordering, never persistent point identities.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mask {
    Selection,
    Visibility,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaskError {
    WrongWordCount(Mask),
    NonzeroTail(Mask),
    OutOfBounds(usize),
    AllocationFailed,
}

/// Point i is bit i % 32 (LSB first) of word i / 32. One means selected
/// or visible. The two masks always have the same logical length.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EditMasks {
    len: usize,
    selection: Vec<u32>,
    visibility: Vec<u32>,
}

fn last_mask(len: usize) -> u32 {
    match len % 32 {
        0 => u32::MAX,
        bits => (1 << bits) - 1,
    }
}

impl EditMasks {
    /// Initially nothing is selected and every point is visible.
    pub fn new(len: usize) -> Result<Self, MaskError> {
        let words = len.div_ceil(32);
        let mut selection = Vec::new();
        let mut visibility = Vec::new();
        for buffer in [&mut selection, &mut visibility] {
            buffer
                .try_reserve_exact(words)
                .map_err(|_| MaskError::AllocationFailed)?;
            buffer.resize(words, 0);
        }
        let mut masks = Self {
            len,
            selection,
            visibility,
        };
        masks.fill(Mask::Visibility, true);
        Ok(masks)
    }

    pub fn from_words(
        len: usize,
        selection: Vec<u32>,
        visibility: Vec<u32>,
    ) -> Result<Self, MaskError> {
        let masks = Self {
            len,
            selection,
            visibility,
        };
        for mask in [Mask::Selection, Mask::Visibility] {
            let words = masks.words(mask);
            if words.len() != len.div_ceil(32) {
                return Err(MaskError::WrongWordCount(mask));
            }
            if words.last().is_some_and(|word| word & !last_mask(len) != 0) {
                return Err(MaskError::NonzeroTail(mask));
            }
        }
        Ok(masks)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn words(&self, mask: Mask) -> &[u32] {
        match mask {
            Mask::Selection => &self.selection,
            Mask::Visibility => &self.visibility,
        }
    }

    fn words_mut(&mut self, mask: Mask) -> &mut [u32] {
        match mask {
            Mask::Selection => &mut self.selection,
            Mask::Visibility => &mut self.visibility,
        }
    }

    pub fn get(&self, mask: Mask, index: usize) -> Result<bool, MaskError> {
        if index >= self.len {
            return Err(MaskError::OutOfBounds(index));
        }
        Ok(self.words(mask)[index / 32] & (1 << (index % 32)) != 0)
    }

    pub fn set(&mut self, mask: Mask, index: usize, value: bool) -> Result<(), MaskError> {
        self.set_many(mask, &[index], value)
    }

    /// Validate the whole batch before writing. Duplicate indices are idempotent.
    pub fn set_many(
        &mut self,
        mask: Mask,
        indices: &[usize],
        value: bool,
    ) -> Result<(), MaskError> {
        if let Some(&bad) = indices.iter().find(|&&i| i >= self.len) {
            return Err(MaskError::OutOfBounds(bad));
        }
        let words = self.words_mut(mask);
        for &i in indices {
            let bit = 1 << (i % 32);
            if value {
                words[i / 32] |= bit;
            } else {
                words[i / 32] &= !bit;
            }
        }
        Ok(())
    }

    fn clear_tail(&mut self, mask: Mask) {
        let valid = last_mask(self.len);
        if let Some(last) = self.words_mut(mask).last_mut() {
            *last &= valid;
        }
    }

    pub fn fill(&mut self, mask: Mask, value: bool) {
        self.words_mut(mask).fill(if value { u32::MAX } else { 0 });
        self.clear_tail(mask);
    }

    pub fn invert(&mut self, mask: Mask) {
        for word in self.words_mut(mask) {
            *word = !*word;
        }
        self.clear_tail(mask);
    }

    /// Both rows have already been checked by the owning asset.
    pub(crate) fn swap(&mut self, a: usize, b: usize) {
        for mask in [Mask::Selection, Mask::Visibility] {
            let words = self.words_mut(mask);
            let left = 1 << (a % 32);
            let right = 1 << (b % 32);
            if (words[a / 32] & left != 0) != (words[b / 32] & right != 0) {
                words[a / 32] ^= left;
                words[b / 32] ^= right;
            }
        }
    }

    /// Preserve the old prefix, including a partial word, and leave the
    /// appended range at the same defaults as a newly constructed mask.
    pub(crate) fn extended(&self, additional: usize) -> Result<Self, MaskError> {
        let len = self
            .len
            .checked_add(additional)
            .ok_or(MaskError::AllocationFailed)?;
        let mut result = Self::new(len)?;
        for mask in [Mask::Selection, Mask::Visibility] {
            let src = self.words(mask);
            let dst = result.words_mut(mask);
            let full = self.len / 32;
            dst[..full].copy_from_slice(&src[..full]);
            if let Some(&partial) = src.get(full) {
                dst[full] = (dst[full] & !last_mask(self.len)) | partial;
            }
        }
        Ok(result)
    }

    /// Retain the same prefix in both masks. Growing is an error.
    pub fn truncate(&mut self, len: usize) -> Result<(), MaskError> {
        if len > self.len {
            return Err(MaskError::OutOfBounds(len));
        }
        self.len = len;
        self.selection.truncate(len.div_ceil(32));
        self.visibility.truncate(len.div_ceil(32));
        self.clear_tail(Mask::Selection);
        self.clear_tail(Mask::Visibility);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
