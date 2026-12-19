//! Read the predeclared, aligned element ceiling and physical slot count.
//! This helper runs only in the isolated ABI tests outside the measured window.
pub(super) fn measure<T>(name: &str, slots: usize) {
    let mut rows = include_str!("objects.tsv")
        .lines()
        .skip(1)
        .filter(|line| line.split_ascii_whitespace().nth(1) == Some(name));
    let mut fields = rows
        .next()
        .expect("missing object")
        .split_ascii_whitespace()
        .skip(2);
    let stride = fields.next().unwrap().parse::<usize>().unwrap();
    let limit = fields.next().unwrap().parse::<usize>().unwrap();
    assert!(rows.next().is_none());
    let size = size_of::<T>();
    let align = align_of::<T>();
    let bytes = size.checked_mul(slots).unwrap();
    println!(
        "object={name} size={size} align={align} slots={slots} bytes={bytes} stride={stride} limit={limit}"
    );
    assert!(
        size <= stride && size.is_multiple_of(align) && slots <= limit,
        "{name}"
    );
    assert!(bytes <= stride.checked_mul(limit).unwrap());
}
