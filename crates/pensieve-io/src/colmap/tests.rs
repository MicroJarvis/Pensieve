use super::*;
use std::fs;

#[test]
fn every_proper_prefix_of_each_table_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir(root.join("images")).unwrap();
    image::GrayImage::new(8, 6)
        .save(root.join("images/a.png"))
        .unwrap();

    let mut camera = 1_u64.to_le_bytes().to_vec();
    camera.extend(11_u32.to_le_bytes());
    camera.extend(0_i32.to_le_bytes());
    camera.extend(8_u64.to_le_bytes());
    camera.extend(6_u64.to_le_bytes());
    camera.extend([8.0, 4.0, 3.0].into_iter().flat_map(f64::to_le_bytes));

    let mut image = 1_u64.to_le_bytes().to_vec();
    image.extend(2_u32.to_le_bytes());
    image.extend(1_f64.to_le_bytes());
    image.extend([0; 48]);
    image.extend(11_u32.to_le_bytes());
    image.extend(b"a.png\0");
    image.extend(1_u64.to_le_bytes());
    image.extend([4.0, 3.0].into_iter().flat_map(f64::to_le_bytes));
    image.extend(9_u64.to_le_bytes());

    let mut point = 1_u64.to_le_bytes().to_vec();
    point.extend(9_u64.to_le_bytes());
    point.extend([0; 35]);
    point.extend(1_u64.to_le_bytes());
    point.extend(2_u32.to_le_bytes());
    point.extend(0_u32.to_le_bytes());

    let tables = [
        ("cameras.bin", camera),
        ("images.bin", image),
        ("points3D.bin", point),
    ];
    for (name, bytes) in &tables {
        fs::write(root.join(name), bytes).unwrap();
    }
    let import = || {
        read(
            root,
            root,
            Masks::None,
            "synthetic",
            Scale::Unknown,
            ScalePolicy::AllowUnknown,
        )
    };
    assert_eq!(import().unwrap().manifest().points[0].id, PointId(9));
    for (name, bytes) in tables {
        for end in 0..bytes.len() {
            fs::write(root.join(name), &bytes[..end]).unwrap();
            assert!(
                matches!(import(), Err(Error::Table { name: file, cause: Failure::Truncated, .. }) if file == name),
                "{name} prefix {end}"
            );
        }
        fs::write(root.join(name), bytes).unwrap();
    }
}
