// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Adapted from LLVM libc++ non-arithmetic sort/heap algorithms. See
// native_remainder_sort.LICENSE.txt. Restricted to DataManager tail fragments;
// matching equal-length permutations is part of the pinned sampling profile.
use spirula_core::{CancelToken, DomainError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Remainder {
    pub begin: usize,
    pub end: usize,
}
impl Remainder {
    pub fn len(self) -> usize {
        self.end - self.begin
    }
}
fn before(a: Remainder, b: Remainder) -> bool {
    a.len() > b.len()
}

struct Work<'a> {
    cancel: &'a CancelToken,
    ticks: usize,
    #[cfg(test)]
    cancel_at: Option<usize>,
}
impl<'a> Work<'a> {
    fn new(cancel: &'a CancelToken) -> Self {
        Self {
            cancel,
            ticks: 0,
            #[cfg(test)]
            cancel_at: None,
        }
    }
    fn poll(&mut self) -> Result<(), DomainError> {
        #[cfg(test)]
        if self.cancel_at == Some(self.ticks) {
            self.cancel.request(spirula_core::CancelReason::User);
        }
        if self.ticks.is_multiple_of(256) {
            self.cancel.check()?;
        }
        self.ticks = self.ticks.wrapping_add(1);
        Ok(())
    }
}
fn sort3(a: &mut [Remainder], x: usize, y: usize, z: usize) {
    if !before(a[y], a[x]) {
        if !before(a[z], a[y]) {
            return;
        }
        a.swap(y, z);
        if before(a[y], a[x]) {
            a.swap(x, y);
        }
    } else if before(a[z], a[y]) {
        a.swap(x, z);
    } else {
        a.swap(x, y);
        if before(a[z], a[y]) {
            a.swap(y, z);
        }
    }
}
fn insert(a: &mut [Remainder], lo: usize, i: usize, w: &mut Work<'_>) -> Result<bool, DomainError> {
    if !before(a[i], a[i - 1]) {
        return Ok(false);
    }
    let value = a[i];
    let mut j = i;
    while j > lo && before(value, a[j - 1]) {
        w.poll()?;
        a[j] = a[j - 1];
        j -= 1;
    }
    a[j] = value;
    Ok(true)
}
fn small(a: &mut [Remainder], lo: usize, hi: usize, w: &mut Work<'_>) -> Result<(), DomainError> {
    let n = hi - lo;
    if n >= 3 {
        sort3(a, lo, lo + 1, lo + 2);
    }
    let start = if n >= 3 { lo + 3 } else { lo + 1 };
    for i in start..hi {
        w.poll()?;
        insert(a, lo, i, w)?;
    }
    Ok(())
}
fn incomplete(
    a: &mut [Remainder],
    lo: usize,
    hi: usize,
    w: &mut Work<'_>,
) -> Result<bool, DomainError> {
    if hi - lo <= 5 {
        small(a, lo, hi, w)?;
        return Ok(true);
    }
    sort3(a, lo, lo + 1, lo + 2);
    let mut changes = 0;
    for i in lo + 3..hi {
        w.poll()?;
        if insert(a, lo, i, w)? {
            changes += 1;
            if changes == 8 {
                return Ok(i + 1 == hi);
            }
        }
    }
    Ok(true)
}
fn right(
    a: &mut [Remainder],
    lo: usize,
    hi: usize,
    w: &mut Work<'_>,
) -> Result<(usize, bool), DomainError> {
    let pivot = a[lo];
    let mut l = lo + 1;
    let mut r = hi;
    while before(a[l], pivot) {
        w.poll()?;
        l += 1;
    }
    if l == lo + 1 {
        while l < r {
            r -= 1;
            w.poll()?;
            if before(a[r], pivot) {
                break;
            }
        }
    } else {
        r -= 1;
        while !before(a[r], pivot) {
            w.poll()?;
            r -= 1;
        }
    }
    let already = l >= r;
    while l < r {
        w.poll()?;
        a.swap(l, r);
        l += 1;
        while before(a[l], pivot) {
            w.poll()?;
            l += 1;
        }
        r -= 1;
        while !before(a[r], pivot) {
            w.poll()?;
            r -= 1;
        }
    }
    let pos = l - 1;
    a[lo] = a[pos];
    a[pos] = pivot;
    Ok((pos, already))
}
fn left(a: &mut [Remainder], lo: usize, hi: usize, w: &mut Work<'_>) -> Result<usize, DomainError> {
    let pivot = a[lo];
    let mut l = lo + 1;
    let mut r = hi;
    if before(pivot, a[hi - 1]) {
        while !before(pivot, a[l]) {
            w.poll()?;
            l += 1;
        }
    } else {
        while l < r && !before(pivot, a[l]) {
            w.poll()?;
            l += 1;
        }
    }
    if l < r {
        r -= 1;
        while before(pivot, a[r]) {
            w.poll()?;
            r -= 1;
        }
    }
    while l < r {
        w.poll()?;
        a.swap(l, r);
        l += 1;
        while !before(pivot, a[l]) {
            w.poll()?;
            l += 1;
        }
        r -= 1;
        while before(pivot, a[r]) {
            w.poll()?;
            r -= 1;
        }
    }
    let pos = l - 1;
    a[lo] = a[pos];
    a[pos] = pivot;
    Ok(l)
}
fn heap(a: &mut [Remainder], lo: usize, hi: usize, w: &mut Work<'_>) -> Result<(), DomainError> {
    let a = &mut a[lo..hi];
    let len = a.len();
    if len < 2 {
        return Ok(());
    }
    // make_heap's non-arithmetic sift-down, including equal-child moves.
    for start in (0..=(len - 2) / 2).rev() {
        w.poll()?;
        let mut child = 2 * start + 1;
        if child + 1 < len && before(a[child], a[child + 1]) {
            child += 1;
        }
        if before(a[child], a[start]) {
            continue;
        }
        let top = a[start];
        let mut pos = start;
        loop {
            w.poll()?;
            a[pos] = a[child];
            pos = child;
            if child > (len - 2) / 2 {
                break;
            }
            child = 2 * child + 1;
            if child + 1 < len && before(a[child], a[child + 1]) {
                child += 1;
            }
            if before(a[child], top) {
                break;
            }
        }
        a[pos] = top;
    }
    // sort_heap uses Floyd's hole descent followed by sift-up, rather than a
    // root/last swap. The different equal-key permutation matters here.
    for len in (2..=len).rev() {
        w.poll()?;
        let top = a[0];
        let mut hole = 0;
        loop {
            let mut child = 2 * hole + 1;
            if child + 1 < len && before(a[child], a[child + 1]) {
                child += 1;
            }
            a[hole] = a[child];
            hole = child;
            if hole > (len - 2) / 2 {
                break;
            }
        }
        if hole == len - 1 {
            a[hole] = top;
        } else {
            let value = a[len - 1];
            a[len - 1] = top;
            while hole > 0 && before(a[(hole - 1) / 2], value) {
                let parent = (hole - 1) / 2;
                a[hole] = a[parent];
                hole = parent;
            }
            a[hole] = value;
        }
    }
    Ok(())
}
fn intro(
    a: &mut [Remainder],
    mut lo: usize,
    mut hi: usize,
    mut depth: u32,
    mut leftmost: bool,
    w: &mut Work<'_>,
) -> Result<(), DomainError> {
    loop {
        w.poll()?;
        let n = hi - lo;
        if n < 24 {
            return small(a, lo, hi, w);
        }
        if depth == 0 {
            return heap(a, lo, hi, w);
        }
        depth -= 1;
        let mid = lo + n / 2;
        if n > 128 {
            sort3(a, lo, mid, hi - 1);
            sort3(a, lo + 1, mid - 1, hi - 2);
            sort3(a, lo + 2, mid + 1, hi - 3);
            sort3(a, mid - 1, mid, mid + 1);
            a.swap(lo, mid);
        } else {
            sort3(a, mid, lo, hi - 1);
        }
        if !leftmost && !before(a[lo - 1], a[lo]) {
            lo = left(a, lo, hi, w)?;
            continue;
        }
        let (pivot, already) = right(a, lo, hi, w)?;
        if already {
            let first = incomplete(a, lo, pivot, w)?;
            if incomplete(a, pivot + 1, hi, w)? {
                if first {
                    return Ok(());
                }
                hi = pivot;
                continue;
            } else if first {
                lo = pivot + 1;
                continue;
            }
        }
        intro(a, lo, pivot, depth, leftmost, w)?;
        lo = pivot + 1;
        leftmost = false;
    }
}

pub(crate) fn sort_remainders(
    a: &mut [Remainder],
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    cancel.check()?;
    if !a.is_empty() {
        let depth = 2 * (usize::BITS - 1 - a.len().leading_zeros());
        intro(a, 0, a.len(), depth, true, &mut Work::new(cancel))?;
    }
    cancel.check()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn long_sort_cancel_is_checked_during_work() {
        let mut values: Vec<_> = (0..10_000)
            .map(|i| Remainder {
                begin: i,
                end: i + 1 + (i * 179 + 17) % 997,
            })
            .collect();
        let cancel = CancelToken::new();
        let mut work = Work::new(&cancel);
        work.cancel_at = Some(513);
        let n = values.len();
        let depth = 2 * (usize::BITS - 1 - n.leading_zeros());
        let error = intro(&mut values, 0, n, depth, true, &mut work).unwrap_err();
        assert_eq!(error.code(), spirula_core::ErrorCode::Canceled);
        assert_eq!(work.ticks, 768, "cancel checked within 256 operations");
        assert!(
            values.iter().enumerate().any(|(i, v)| v.begin != i),
            "must cancel after sorting starts"
        );
    }

    #[test]
    fn actual_libcpp_equal_fragment_permutations_and_heap_fallback() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../fixtures/train-optim/native-heterogeneous-schedule.json"
        ))
        .unwrap();
        for (case, v) in fixture["capture"]["sort_cases"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let input: Vec<_> = v["weights"]
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
                .map(|(i, v)| Remainder {
                    begin: i,
                    end: i + v.as_u64().unwrap() as usize,
                })
                .collect();
            let cancel = CancelToken::new();
            let mut sorted = input.clone();
            sort_remainders(&mut sorted, &cancel).unwrap();
            let expected: Vec<_> = v["order"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(
                sorted.iter().map(|r| r.begin).collect::<Vec<_>>(),
                expected,
                "sort case{case}"
            );
            sorted = input;
            let n = sorted.len();
            intro(&mut sorted, 0, n, 0, true, &mut Work::new(&cancel)).unwrap();
            // Small ranges take the insertion path before checking depth.
            if n >= 24 {
                let expected: Vec<_> = v["heap_order"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .collect();
                assert_eq!(
                    sorted.iter().map(|r| r.begin).collect::<Vec<_>>(),
                    expected,
                    "heap case{case}"
                );
            }
        }
    }
}
