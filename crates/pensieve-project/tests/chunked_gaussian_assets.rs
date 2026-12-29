#![cfg(unix)]

use pensieve_engine::PackedGaussians;
use pensieve_project::{AssetIndex, AssetLineage, AssetSource, Project, ProjectError};
use pensieve_scene::{
    AssetId, AssetPoints, EditMasks, Mask, PointAttributes, PointError, PointVersion, SceneNodeId,
    StablePointId,
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    os::unix::fs::{MetadataExt, symlink},
    path::{Path, PathBuf},
};

const HIGH: u64 = (1 << 60) + 41;

fn model(n: usize, k: usize) -> PackedGaussians {
    let values = |width, seed: u32| {
        (0..n * width)
            .map(|i| {
                f32::from_bits(match i % 11 {
                    0 => 0x80000000,
                    1 => 0x7fc12345,
                    2 => 0x7f800000,
                    3 => 1,
                    _ => seed.wrapping_add(i as u32).wrapping_mul(0x9e3779b9),
                })
            })
            .collect()
    };
    PackedGaussians::from_parts(n, k, values(10, 5), values(k * 3, 11), values(1, 19)).unwrap()
}

fn fixture(k: usize) -> AssetPoints {
    let mut points =
        AssetPoints::new(AssetId(9), model(28, k), EditMasks::new(28).unwrap(), HIGH).unwrap();
    let keep: Vec<_> = (0..27).rev().filter(|i| i % 7 != 0).collect();
    points.compact(points.version(), &keep).unwrap();
    for i in [0, 7, 13, 21] {
        let point = points.point_at(points.version(), i).unwrap();
        points.set_mask(point, Mask::Visibility, false).unwrap();
        let point = points.point_at(points.version(), i + 1).unwrap();
        points.set_mask(point, Mask::Selection, true).unwrap();
        let point = points.point_at(points.version(), i).unwrap();
        points
            .set_attributes(
                point,
                PointAttributes {
                    local: -(i as i64) - 100,
                    overrides: BTreeMap::from([
                        (SceneNodeId(5), i64::MIN),
                        (SceneNodeId(u64::MAX), i64::MAX),
                    ]),
                },
            )
            .unwrap();
    }
    // A retired point can remain the parent of a live one.
    let mut snapshot = points.snapshot_at(points.version()).unwrap();
    snapshot.parents[0] = Some(StablePointId(HIGH + 1));
    AssetPoints::restore(snapshot).unwrap()
}

fn dir(root: &Path, v: PointVersion) -> PathBuf {
    root.join(format!(
        "assets/gaussian-{}-{}-{}",
        v.asset.0, v.topology, v.data
    ))
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Debug, PartialEq, Eq)]
struct Stamp {
    hash: String,
    size: u64,
    inode: u64,
    mtime: i128,
}

fn stamp(path: &Path) -> Stamp {
    let meta = path.metadata().unwrap();
    Stamp {
        hash: sha(&fs::read(path).unwrap()),
        size: meta.len(),
        inode: meta.ino(),
        mtime: i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec()),
    }
}

fn files(root: &Path) -> BTreeMap<PathBuf, Stamp> {
    let mut out = BTreeMap::new();
    for entry in fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            out.extend(files(&path));
        } else {
            out.insert(path.clone(), stamp(&path));
        }
    }
    out
}

fn equal(expected: &AssetPoints, actual: &AssetPoints, index: &AssetIndex) {
    let v = expected.version();
    assert_eq!(actual.version(), v);
    assert_eq!(actual.last_issued(), expected.last_issued());
    assert_eq!(
        actual.parameters().sh_count(),
        expected.parameters().sh_count()
    );
    assert_eq!(actual.parameters().len(), expected.parameters().len());
    assert_eq!(actual.masks(), expected.masks());
    assert_eq!(actual.attributes(), expected.attributes());
    assert_eq!(actual.parents(), expected.parents());
    assert_eq!(index.point_count, expected.parameters().len());
    for (i, c) in index.chunks.iter().enumerate() {
        for row in c.start..c.start + c.count {
            let point = expected.point_at(v, row).unwrap();
            assert_eq!(actual.point_at(v, row).unwrap(), point);
            assert_eq!(actual.index_of(point).unwrap(), row);
            let a = expected.parameters().point(row).unwrap();
            let b = actual.parameters().point(row).unwrap();
            assert_eq!(a.position.map(f32::to_bits), b.position.map(f32::to_bits));
            assert_eq!(
                a.rotation_wxyz.map(f32::to_bits),
                b.rotation_wxyz.map(f32::to_bits)
            );
            assert_eq!(a.log_scale.map(f32::to_bits), b.log_scale.map(f32::to_bits));
            assert_eq!(a.opacity_logit.to_bits(), b.opacity_logit.to_bits());
            assert_eq!(a.sh.len(), b.sh.len());
            for (a, b) in a.sh.iter().zip(b.sh) {
                assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
            }
        }
        println!(
            "\nROUND {} {} {} {} {} {} {} {} 0 0 0 0 0 0 0 0 0 0",
            index.sh_degree,
            v.asset.0,
            v.data,
            i,
            c.start,
            c.count,
            c.count * actual.parameters().sh_count() * 3,
            c.sha256
        );
    }
}

#[test]
fn all_fields_and_single_dirty_chunk() {
    for degree in 0usize..=4 {
        let k = (degree + 1).pow(2);
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("round.pensieve");
        let mut project = Project::create(&path, "asset", "Round trip").unwrap();
        let source = AssetPoints::fresh(AssetId(3), model(23, k)).unwrap();
        let src = project
            .save_gaussian_asset(&source, Default::default(), 5)
            .unwrap();
        let first = fixture(k);
        let lineage = AssetLineage {
            parent_version: Some(src.version),
            sources: vec![AssetSource {
                version: src.version,
                inherited: (0..23)
                    .map(|i| {
                        (
                            first.point_at(first.version(), i).unwrap().id,
                            StablePointId(23 - i as u64),
                        )
                    })
                    .collect(),
            }],
        };
        let old = project
            .save_gaussian_asset(&first, lineage.clone(), 5)
            .unwrap();
        assert_eq!(old.dirty_chunks, [0, 1, 2, 3, 4]);
        assert_eq!(old.next_stable_id, Some(HIGH + 29));
        assert_eq!(old.sh_degree as usize, degree);
        assert_eq!(old.chunks.last().unwrap().count, 3);
        drop(project);
        let mut project = Project::open(&path).unwrap();
        let restored = project.gaussian_asset(old.version).unwrap();
        assert_eq!(restored.index.lineage, lineage);
        let mut edited = restored.points;
        let mut parameters = edited.parameters().clone();
        parameters.sh_mut()[11 * 3 * k + 2] = f32::from_bits(0x7fc12346);
        edited.replace_parameters(old.version, parameters).unwrap();
        let before = files(&path);
        let new = project
            .save_gaussian_asset(
                &edited,
                AssetLineage {
                    parent_version: Some(old.version),
                    ..Default::default()
                },
                5,
            )
            .unwrap();
        assert_eq!(new.dirty_chunks, [2]);
        let mut added = files(&path);
        for (path, stamp) in &before {
            assert_eq!(added.remove(path).as_ref(), Some(stamp));
        }
        let new_dir = dir(&path, new.version);
        let index_bytes = added.remove(&new_dir.join("manifest.json")).unwrap().size;
        let hash_bytes = added.remove(&new_dir.join("manifest.sha256")).unwrap().size;
        assert_eq!(added.len(), 1);
        let written = added[&new_dir.join("2.bin")].size;
        assert_eq!(written, new.chunks[2].bytes);
        println!(
            "\nWRITE {degree} {} {written} {index_bytes} {hash_bytes} {} 0",
            added.len(),
            before.len()
        );
        for (i, (a, b)) in old.chunks.iter().zip(&new.chunks).enumerate() {
            let pre = &before[&dir(&path, a.owner).join(&a.file)];
            let post = stamp(&dir(&path, b.owner).join(&b.file));
            assert_eq!(pre.hash, a.sha256);
            assert_eq!(post.hash, b.sha256);
            assert_eq!(pre == &post, i != 2);
            assert_eq!(a == b, i != 2);
            println!(
                "CHUNK {degree} {i} {} {} {} {} {} {} {} {} {} {}",
                a.start,
                a.count,
                pre.hash,
                pre.size,
                pre.inode,
                pre.mtime,
                post.hash,
                post.size,
                post.inode,
                post.mtime
            );
        }
        drop(project);
        let mut project = Project::open(&path).unwrap();
        assert_eq!(
            project.gaussian_versions().unwrap(),
            [src.version, old.version, new.version]
        );
        for (index, expected) in [(&src, &source), (&old, &first), (&new, &edited)] {
            let got = project.gaussian_asset(index.version).unwrap();
            assert_eq!(&got.index, index);
            equal(expected, &got.points, index);
        }
        let mut next = project.gaussian_asset(new.version).unwrap().points;
        next.append(next.version(), &model(2, k)).unwrap();
        assert_eq!(next.point_at(next.version(), 23).unwrap().id.0, HIGH + 29);
        let tail = project
            .save_gaussian_asset(
                &next,
                AssetLineage {
                    parent_version: Some(new.version),
                    ..Default::default()
                },
                5,
            )
            .unwrap();
        assert_eq!(tail.dirty_chunks, [4]);
        drop(project);
        let reopened = Project::open(&path).unwrap();
        equal(
            &next,
            &reopened.gaussian_asset(tail.version).unwrap().points,
            &tail,
        );
        println!(
            "ALLOC {degree} retired={} next={} inherited=23 differences=0",
            HIGH + 28,
            HIGH + 29
        );
    }
}

#[test]
fn exhausted_allocator_survives_empty_asset() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("empty.pensieve");
    let mut project = Project::create(&path, "asset", "Empty").unwrap();
    let mut points = AssetPoints::new(
        AssetId(5),
        model(2, 1),
        EditMasks::new(2).unwrap(),
        u64::MAX - 2,
    )
    .unwrap();
    let old = project
        .save_gaussian_asset(&points, Default::default(), 1)
        .unwrap();
    points.compact(points.version(), &[]).unwrap();
    let empty = project
        .save_gaussian_asset(
            &points,
            AssetLineage {
                parent_version: Some(old.version),
                ..Default::default()
            },
            1,
        )
        .unwrap();
    assert!(empty.chunks.is_empty());
    assert_eq!(empty.next_stable_id, None);
    drop(project);
    let mut project = Project::open(&path).unwrap();
    let mut loaded = project.gaussian_asset(empty.version).unwrap().points;
    assert_eq!(
        loaded.append(empty.version, &model(1, 1)),
        Err(PointError::IdExhausted)
    );
    assert_eq!(loaded.version(), empty.version);
    let before = files(&path);
    assert!(
        project
            .save_gaussian_asset(&points, Default::default(), 1)
            .is_err()
    );
    assert!(
        project
            .save_gaussian_asset(&points, Default::default(), 0)
            .is_err()
    );
    assert_eq!(files(&path), before);
    println!(
        "\nEXHAUST last={} rows=0 append=IdExhausted duplicate=refused zero_size=refused differences=0",
        loaded.last_issued()
    );
}

fn seal(root: &Path, bytes: &[u8]) {
    fs::write(root.join("manifest.json"), bytes).unwrap();
    fs::write(root.join("manifest.sha256"), sha(bytes)).unwrap();
}

#[test]
fn corruption_is_rejected_before_mount() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("corrupt.pensieve");
    let mut project = Project::create(&path, "asset", "Damage").unwrap();
    let source = AssetPoints::fresh(AssetId(22), model(5, 1)).unwrap();
    let src = project
        .save_gaussian_asset(&source, Default::default(), 2)
        .unwrap();
    let first = fixture(9);
    let v = first.version();
    let mut lineage = AssetLineage {
        parent_version: Some(src.version),
        sources: vec![AssetSource {
            version: src.version,
            inherited: vec![(first.point_at(v, 0).unwrap().id, StablePointId(1))],
        }],
    };
    let idx = project
        .save_gaussian_asset(&first, lineage.clone(), 5)
        .unwrap();
    let base = dir(&path, v);
    let last = base.join("4.bin");
    let original = fs::read(&last).unwrap();
    let manifest = fs::read(base.join("manifest.json")).unwrap();
    drop(project);
    let outside = tmp.path().join("outside");
    fs::write(&outside, &original).unwrap();
    let mut count = 0;
    let mut reject = |case: &str, why: &str| {
        let before = files(&path);
        let p = Project::open(&path).unwrap();
        let mut mounted = p.gaussian_asset(src.version).unwrap();
        let err = p
            .gaussian_asset(v)
            .map(|asset| mounted = asset)
            .unwrap_err();
        assert!(
            matches!(err,ProjectError::Invalid(s) if s==why),
            "{case}: {err:?}"
        );
        assert_eq!(mounted.index, src);
        assert_eq!(files(&path), before);
        count += 1;
        println!("\nREFUSED {case} | {why} | unchanged");
        drop(p);
        if last.symlink_metadata().is_ok() {
            fs::remove_file(&last).unwrap();
        }
        fs::write(&last, &original).unwrap();
        seal(&base, &manifest);
    };
    fs::remove_file(&last).unwrap();
    reject("missing", "missing Gaussian chunk");
    fs::write(&last, &original[..original.len() - 1]).unwrap();
    reject("truncate", "truncated Gaussian chunk");
    let mut damaged = original.clone();
    damaged[60] ^= 1;
    fs::write(&last, &damaged).unwrap();
    reject("flip", "Gaussian chunk checksum");
    fs::write(&last, [original.as_slice(), &[8]].concat()).unwrap();
    reject("trailing", "oversized Gaussian chunk");
    fs::remove_file(&last).unwrap();
    symlink(&outside, &last).unwrap();
    reject("symlink", "unsafe Gaussian chunk file");
    assert_eq!(fs::read(&outside).unwrap(), original);
    fs::write(base.join("manifest.json"), b"{").unwrap();
    reject("manifest_hash", "Gaussian manifest checksum");
    seal(&base, b"{");
    reject("manifest_json", "invalid record JSON");

    // Recompute both digests, so each mutation actually reaches the decoder.
    for (case, why) in [
        ("magic", "invalid Gaussian chunk magic"),
        ("version", "unsupported Gaussian chunk version"),
        ("start", "Gaussian chunk header range"),
        ("rows", "Gaussian chunk header range"),
        ("degree", "Gaussian chunk SH shape"),
        ("coefficients", "Gaussian chunk SH shape"),
        ("zero", "zero stable ID"),
        ("duplicate", "duplicate stable ID"),
        ("parent", "invalid stable parent"),
        ("mask", "invalid Gaussian mask"),
        ("above", "stable ID above allocator"),
        ("short_row", "truncated Gaussian row"),
        ("extra_row", "trailing Gaussian chunk data"),
    ] {
        let mut bytes = original.clone();
        match case {
            "magic" => bytes[0] ^= 1,
            "version" => bytes[8] += 1,
            "start" => bytes[12] += 1,
            "rows" => bytes[20] += 1,
            "degree" => bytes[28] += 1,
            "coefficients" => bytes[32] += 1,
            "zero" => bytes[36..44].fill(0),
            "duplicate" => {
                bytes[36..44].copy_from_slice(&first.point_at(v, 0).unwrap().id.0.to_le_bytes())
            }
            "parent" => bytes[44..52].fill(255),
            "mask" => bytes[52] = 4,
            "above" => bytes[36..44].fill(255),
            "short_row" => {
                bytes.pop();
            }
            "extra_row" => bytes.push(0),
            _ => unreachable!(),
        }
        let mut changed = idx.clone();
        changed.chunks[4].sha256 = sha(&bytes);
        changed.chunks[4].bytes = bytes.len() as u64;
        fs::write(&last, bytes).unwrap();
        seal(&base, &serde_json::to_vec(&changed).unwrap());
        reject(case, why);
    }
    for (case, why) in [
        ("schema", "unsupported Gaussian manifest version"),
        ("identity", "Gaussian version mismatch"),
        ("sh", "unsupported Gaussian SH degree"),
        ("range", "invalid Gaussian chunk range"),
        ("overflow", "invalid Gaussian chunk range"),
        ("total", "Gaussian point total"),
        ("width", "zero Gaussian chunk size"),
        ("length", "truncated Gaussian chunk"),
        ("relative", "unsafe Gaussian chunk path"),
        ("absolute", "unsafe Gaussian chunk path"),
        ("allocator", "invalid stable ID allocator"),
        ("dirty", "invalid dirty chunk index"),
        ("foreign", "invalid shared Gaussian chunk"),
        ("dangling", "missing Gaussian source version"),
        ("cycle", "cyclic Gaussian lineage"),
        ("source_id", "invalid stable ID inheritance"),
        ("target_id", "invalid stable ID inheritance"),
        ("repeated_target", "invalid stable ID inheritance"),
        ("repeated_source", "duplicate Gaussian source"),
    ] {
        let mut changed = idx.clone();
        match case {
            "schema" => changed.format_version += 1,
            "identity" => changed.version.data += 1,
            "sh" => changed.sh_degree = u32::MAX,
            "range" => changed.chunks[2].start -= 1,
            "overflow" => changed.chunks[2].count = usize::MAX,
            "total" => changed.point_count = 24,
            "width" => changed.chunk_size = 0,
            "length" => changed.chunks[4].bytes += 1,
            "relative" => changed.chunks[4].file = "../../../outside".into(),
            "absolute" => changed.chunks[4].file = outside.to_str().unwrap().into(),
            "allocator" => changed.next_stable_id = Some(1),
            "dirty" => changed.dirty_chunks.clear(),
            "foreign" => {
                changed.chunks[4].owner = src.version;
                changed.dirty_chunks.pop();
            }
            "dangling" => changed.lineage.sources[0].version.data += 1,
            "cycle" => changed.lineage.sources[0].version = v,
            "source_id" => changed.lineage.sources[0].inherited[0].1 = StablePointId(6),
            "target_id" => changed.lineage.sources[0].inherited[0].0 = StablePointId(HIGH + 28),
            "repeated_target" => changed.lineage.sources[0]
                .inherited
                .push((first.point_at(v, 0).unwrap().id, StablePointId(2))),
            "repeated_source" => changed.lineage.sources.push(lineage.sources[0].clone()),
            _ => unreachable!(),
        }
        if case == "total" {
            changed.chunks.pop();
            changed.dirty_chunks.pop();
        }
        seal(&base, &serde_json::to_vec(&changed).unwrap());
        reject(case, why);
    }
    assert_eq!(count, 39);
    let mut project = Project::open(&path).unwrap();
    assert_eq!(project.gaussian_asset(v).unwrap().index, idx);
    // Failure during validation of a fully written stage must leave no files.
    let mut next = project.gaussian_asset(v).unwrap().points;
    next.set_mask(next.point_at(v, 0).unwrap(), Mask::Visibility, true)
        .unwrap();
    let before = files(tmp.path());
    lineage.parent_version = Some(v);
    lineage.sources[0].inherited[0].1 = StablePointId(999);
    assert!(matches!(
        project.save_gaussian_asset(&next, lineage.clone(), 5),
        Err(ProjectError::Invalid("invalid stable ID inheritance"))
    ));
    assert_eq!(files(tmp.path()), before);
    assert_eq!(fs::read_dir(tmp.path()).unwrap().count(), 2);
    lineage.sources[0].inherited[0].1 = StablePointId(1);
    let retried = project.save_gaussian_asset(&next, lineage, 5).unwrap();
    assert_eq!(retried.dirty_chunks, [0]);
    assert_eq!(
        project.gaussian_asset(next.version()).unwrap().index,
        retried
    );
    println!("ROLLBACK after_manifest=invalid_inheritance differences=0 retry=ok");
}

#[test]
fn predecessor_retirement_and_shared_files_are_verified() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("chain.pensieve");
    let mut p = Project::create(&path, "asset", "Chain").unwrap();
    let mut points = fixture(4);
    let old = p
        .save_gaussian_asset(&points, Default::default(), 5)
        .unwrap();
    points.append(old.version, &model(1, 4)).unwrap();
    let lineage = AssetLineage {
        parent_version: Some(old.version),
        ..Default::default()
    };
    let next = p.save_gaussian_asset(&points, lineage, 5).unwrap();
    assert_eq!(next.dirty_chunks, [4]);
    let current = dir(&path, next.version);
    let last = current.join("4.bin");
    let original = fs::read(&last).unwrap();
    let baseline = fs::read(current.join("manifest.json")).unwrap();
    let old_dir = dir(&path, old.version);
    let shared = old_dir.join("1.bin");
    let shared_bytes = fs::read(&shared).unwrap();
    drop(p);
    for (case, reason) in [
        ("resurrection", "retired stable ID reused"),
        ("regression", "stable ID allocator regressed"),
        ("predecessor", "invalid Gaussian predecessor"),
        ("false_origin", "inconsistent stable ID inheritance"),
        ("shared_damage", "Gaussian chunk checksum"),
        ("directory_link", "expected real record directory"),
        ("manifest_link", "expected regular record file"),
    ] {
        let mut changed = next.clone();
        let outside = tmp.path().join("external");
        match case {
            "resurrection" => {
                let mut bytes = original.clone();
                bytes[36..44].copy_from_slice(&(HIGH + 28).to_le_bytes());
                changed.chunks[4].sha256 = sha(&bytes);
                fs::write(&last, bytes).unwrap();
            }
            "regression" => {
                let mut bytes = original.clone();
                // The last point has no overrides. Retire its ID below the old watermark.
                let offset = bytes.len() - (8 + 8 + 1 + 4 * (11 + 12) + 16);
                bytes[offset..offset + 8].copy_from_slice(&(HIGH + 8).to_le_bytes());
                changed.chunks[4].sha256 = sha(&bytes);
                changed.last_issued = HIGH + 27;
                changed.next_stable_id = Some(HIGH + 28);
                fs::write(&last, bytes).unwrap();
            }
            "predecessor" => changed.lineage.parent_version = None,
            "false_origin" => changed.lineage.sources.push(AssetSource {
                version: old.version,
                inherited: vec![(
                    points.point_at(next.version, 0).unwrap().id,
                    points.point_at(next.version, 1).unwrap().id,
                )],
            }),
            "shared_damage" => {
                let mut bytes = shared_bytes.clone();
                bytes[75] ^= 1;
                fs::write(&shared, bytes).unwrap();
            }
            "directory_link" => {
                fs::rename(&old_dir, &outside).unwrap();
                symlink(&outside, &old_dir).unwrap();
            }
            "manifest_link" => {
                let manifest = old_dir.join("manifest.json");
                fs::rename(&manifest, &outside).unwrap();
                symlink(&outside, &manifest).unwrap();
            }
            _ => unreachable!(),
        }
        seal(&current, &serde_json::to_vec(&changed).unwrap());
        let before = files(&path);
        let p = Project::open(&path).unwrap();
        let err = p.gaussian_asset(next.version).unwrap_err();
        assert!(
            matches!(err,ProjectError::Invalid(s) if s==reason),
            "{case}: {err:?}"
        );
        assert_eq!(files(&path), before);
        println!("\nREFUSED {case} | {reason} | unchanged");
        drop(p);
        if outside.exists() {
            let link = if outside.is_dir() {
                old_dir.clone()
            } else {
                old_dir.join("manifest.json")
            };
            fs::remove_file(&link).unwrap();
            fs::rename(&outside, &link).unwrap();
        }
        fs::write(&shared, &shared_bytes).unwrap();
        fs::write(&last, &original).unwrap();
        seal(&current, &baseline);
    }
    let reopened = Project::open(&path).unwrap();
    assert_eq!(reopened.gaussian_asset(next.version).unwrap().index, next);
}

#[test]
fn refinement_children_inherit_stable_ids_across_reordering() {
    use pensieve_engine::refinement::{Model, Operation, Refinement, Version};
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("split.pensieve");
    let mut project = Project::create(&path, "asset", "Refinement").unwrap();
    let mut points = AssetPoints::fresh(AssetId(7), model(6, 4)).unwrap();
    points
        .set_mask(
            points.point_at(points.version(), 2).unwrap(),
            Mask::Selection,
            true,
        )
        .unwrap();
    let old = project
        .save_gaussian_asset(&points, Default::default(), 2)
        .unwrap();
    let before = Model {
        version: Version {
            asset: 7,
            topology: 0,
            data: 1,
        },
        ids: (1..=6).collect(),
        last_issued: 6,
        parameters: points.parameters().clone(),
    };
    let mut params = points.parameters().gather(&[0, 2, 3, 4, 5, 2, 2]).unwrap();
    params.transforms_mut()[10] = 0.5; // Split updates the retained parent in place.
    let order = [5, 0, 2, 4, 3, 1, 6];
    let after = Model {
        version: Version {
            asset: 7,
            topology: 3,
            data: 5,
        },
        ids: vec![7, 1, 4, 6, 5, 3, 8],
        last_issued: 8,
        parameters: params.gather(&order).unwrap(),
    };
    let event = Refinement::capture(
        before,
        Operation {
            kept: &[0, 2, 3, 4, 5],
            parents: &[2, 2],
            parameters: &params,
            order: &order,
        },
        after,
    )
    .unwrap();
    points.apply_refinement(&event).unwrap();
    let inherited = points.mappings()[0]
        .new_to_old
        .iter()
        .enumerate()
        .map(|(row, &source)| {
            (
                points.point_at(points.version(), row).unwrap().id,
                points.history()[1].ids[source],
            )
        })
        .collect();
    let lineage = AssetLineage {
        parent_version: Some(old.version),
        sources: vec![AssetSource {
            version: old.version,
            inherited,
        }],
    };
    let next = project
        .save_gaussian_asset(&points, lineage.clone(), 2)
        .unwrap();
    drop(project);
    let reopened = Project::open(&path).unwrap();
    let got = reopened.gaussian_asset(next.version).unwrap();
    assert_eq!(got.index.lineage, lineage);
    equal(&points, &got.points, &next);
    for row in [0, 6] {
        assert!(got.points.masks().get(Mask::Selection, row).unwrap());
        assert_eq!(got.points.parents()[row], Some(StablePointId(3)));
    }
    println!("REFINEMENT source_rows=6 targets=7 children=2 retired=1 inherited=7 differences=0");
}
