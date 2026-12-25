use super::{EditMasks, Mask::*, MaskError::*};

fn verify(masks: &EditMasks, reference: &[Vec<bool>; 2]) {
    assert_eq!(masks.len(), reference[0].len());
    assert_eq!(masks.is_empty(), reference[0].is_empty());
    for (mask, bits) in [Selection, Visibility].into_iter().zip(reference) {
        let words: Vec<u32> = bits
            .chunks(32)
            .map(|chunk| {
                chunk
                    .iter()
                    .rev()
                    .fold(0, |word, &bit| (word << 1) | u32::from(bit))
            })
            .collect();
        // Full word equality includes every unused tail bit.
        assert_eq!(masks.words(mask), words);
        for (i, &bit) in bits.iter().enumerate() {
            assert_eq!(masks.get(mask, i), Ok(bit));
        }
        assert_eq!(masks.get(mask, bits.len()), Err(OutOfBounds(bits.len())));
    }
    assert_eq!(
        EditMasks::from_words(
            masks.len(),
            masks.words(Selection).to_vec(),
            masks.words(Visibility).to_vec()
        )
        .unwrap(),
        *masks
    );
}

#[test]
fn both_masks_match_boolean_reference_after_every_operation() {
    for n in 0..=65 {
        let mut masks = EditMasks::new(n).unwrap();
        let mut reference = [vec![false; n], vec![true; n]];
        verify(&masks, &reference);
        for (m, mask) in [Selection, Visibility].into_iter().enumerate() {
            for i in 0..n {
                let bit = !reference[m][i];
                masks.set(mask, i, bit).unwrap();
                reference[m][i] = bit;
                verify(&masks, &reference);
            }
            for value in [false, true] {
                masks.fill(mask, value);
                reference[m].fill(value);
                verify(&masks, &reference);
                masks.invert(mask);
                reference[m].fill(!value);
                verify(&masks, &reference);
                let indices: Vec<_> = (0..n)
                    .rev()
                    .filter(|i| i % 3 != 0)
                    .chain([0, 31, 32, 31, 63, 64].into_iter().filter(|&i| i < n))
                    .collect();
                masks.set_many(mask, &indices, value).unwrap();
                for i in indices {
                    reference[m][i] = value;
                }
                verify(&masks, &reference);
                masks.invert(mask);
                for bit in &mut reference[m] {
                    *bit = !*bit;
                }
                verify(&masks, &reference);
            }
            for bad in [n, usize::MAX] {
                assert_eq!(masks.set(mask, bad, true), Err(OutOfBounds(bad)));
                verify(&masks, &reference);
                let mut batch: Vec<_> = (0..n).collect();
                batch.push(bad);
                for bit in [true, false] {
                    assert_eq!(masks.set_many(mask, &batch, bit), Err(OutOfBounds(bad)));
                    verify(&masks, &reference);
                }
                assert_eq!(masks.get(mask, bad), Err(OutOfBounds(bad)));
            }
        }
        assert_eq!(masks.truncate(n + 1), Err(OutOfBounds(n + 1)));
        verify(&masks, &reference);
        // Force distinct patterns before trimming within and across words.
        masks.fill(Selection, true);
        reference[0].fill(true);
        verify(&masks, &reference);
        for len in (0..=n).rev() {
            masks.truncate(len).unwrap();
            for bits in &mut reference {
                bits.truncate(len);
            }
            verify(&masks, &reference);
        }
    }
}

#[test]
fn reject_malformed_masks_in_either_slot() {
    for (m, mask) in [Selection, Visibility].into_iter().enumerate() {
        for n in 0usize..=65 {
            let count = n.div_ceil(32);
            let import = |words| {
                let mut pair = [vec![0; count], vec![0; count]];
                pair[m] = words;
                let [selection, visibility] = pair;
                EditMasks::from_words(n, selection, visibility)
            };
            assert_eq!(import(vec![0; count + 1]), Err(WrongWordCount(mask)));
            if count != 0 {
                assert_eq!(import(vec![0; count - 1]), Err(WrongWordCount(mask)));
            }
            for i in n..count * 32 {
                let mut words = vec![0; count];
                words[i / 32] = 1 << (i % 32);
                assert_eq!(import(words), Err(NonzeroTail(mask)));
            }
        }
    }
}
