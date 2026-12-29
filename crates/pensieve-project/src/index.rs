//! Only staged copies are ever opened read-write.

use super::{DIRECTORIES, FORMAT_VERSION, Metadata, ProjectError, Result};
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde::Deserialize;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

const JSON: &str = "project.json";
const DB: &str = "project.db";
const V1_TABLE: &str = "CREATE TABLE project (
    singleton INTEGER PRIMARY KEY CHECK (singleton=1),
    project_id TEXT NOT NULL, name TEXT NOT NULL)";
const V2_TABLE: &str = "CREATE TABLE project (
    singleton INTEGER PRIMARY KEY CHECK (singleton=1),
    project_id TEXT NOT NULL, name TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 0 CHECK (revision>=0))";

#[derive(Deserialize)]
struct Header {
    format_version: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Legacy {
    format_version: u64,
    project_id: String,
    name: String,
}

fn supported(version: u64) -> Result<()> {
    match version {
        1 | FORMAT_VERSION => Ok(()),
        other => Err(ProjectError::UnsupportedVersion(other)),
    }
}

fn invalid_json(_: serde_json::Error) -> ProjectError {
    ProjectError::Invalid("invalid project.json")
}

pub(super) fn sqlite(error: rusqlite::Error) -> ProjectError {
    ProjectError::Io(std::io::Error::other(format!("SQLite: {error}")))
}

// The format specifies a small, closed DDL grammar. Compare its tokens, not
// column labels alone. SQLite retains whitespace in sqlite_master after ALTER.
fn ddl_tokens(sql: &str) -> Vec<String> {
    let mut spaced = String::new();
    for ch in sql.chars() {
        if "(),=>".contains(ch) {
            spaced.extend([' ', ch, ' ']);
        } else {
            spaced.push(ch);
        }
    }
    spaced
        .split_ascii_whitespace()
        .map(str::to_ascii_lowercase)
        .collect()
}

fn check_schema(conn: &Connection, version: u64) -> Result<()> {
    let ddl: Option<String> = conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='project' COLLATE NOCASE
            AND NOT EXISTS (SELECT 1 FROM sqlite_master
                            WHERE type='trigger' AND tbl_name='project' COLLATE NOCASE)",
            [],
            |row| row.get(0),
        )
        .optional()
        .map_err(sqlite)?;
    let expected = if version == 1 { V1_TABLE } else { V2_TABLE };
    if !ddl.is_some_and(|sql| ddl_tokens(&sql) == ddl_tokens(expected)) {
        return Err(ProjectError::Invalid("wrong project index schema"));
    }
    Ok(())
}

pub(super) fn standalone(root: &Path, name: &str) -> Result<Connection> {
    let db = root.join(name);
    if !db.symlink_metadata()?.is_file() {
        return Err(ProjectError::Invalid("expected regular SQLite file"));
    }
    // Even a read-only SQLite connection can create WAL sidecars. Require a
    // standalone rollback-mode file before opening it, including on refusal.
    let mut header = [0; 20];
    File::open(&db)?.read_exact(&mut header)?;
    if &header[..16] != b"SQLite format 3\0" || header[18..] != [1, 1] {
        return Err(ProjectError::Invalid("expected standalone SQLite index"));
    }
    for sidecar in ["-wal", "-shm", "-journal"] {
        match root.join(format!("{name}{sidecar}")).symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
            Ok(_) => return Err(ProjectError::Invalid("unexpected SQLite sidecar")),
        }
    }
    let conn = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY).map_err(sqlite)?;
    let check: String = conn
        .query_row("PRAGMA quick_check", [], |row| row.get(0))
        .map_err(sqlite)?;
    if check != "ok" {
        return Err(ProjectError::Invalid("SQLite integrity check failed"));
    }
    Ok(conn)
}

pub(super) fn read(root: &Path) -> Result<Metadata> {
    let manifest = root.join(JSON);

    if !manifest.symlink_metadata()?.is_file() {
        return Err(ProjectError::Invalid("expected regular project.json"));
    }
    read_manifest(root, &fs::read(manifest)?)
}

pub(super) fn read_manifest(root: &Path, bytes: &[u8]) -> Result<Metadata> {
    let json = serde_json::from_slice::<Header>(bytes)
        .map_err(invalid_json)?
        .format_version;
    supported(json)?;
    let conn = standalone(root, DB)?;
    let database: u64 = conn
        .query_row("PRAGMA user_version", [], |row| row.get(0))
        .map_err(sqlite)?;
    supported(database)?;
    if json != database {
        return Err(ProjectError::VersionMismatch { json, database });
    }
    let metadata: Metadata = if json == 1 {
        let old: Legacy = serde_json::from_slice(bytes).map_err(invalid_json)?;
        Metadata {
            format_version: old.format_version,
            project_id: old.project_id,
            name: old.name,
            revision: 0,
        }
    } else {
        serde_json::from_slice(bytes).map_err(invalid_json)?
    };
    metadata.validate()?;
    for name in DIRECTORIES {
        let entry = root.join(name).symlink_metadata();
        if json == FORMAT_VERSION
            && matches!(name, "cache" | "exports")
            && matches!(&entry, Err(e) if e.kind() == std::io::ErrorKind::NotFound)
        {
            continue;
        }
        if !entry?.is_dir() {
            return Err(ProjectError::Invalid("expected real project subdirectory"));
        }
    }
    check_schema(&conn, json)?;
    let mut statement = conn.prepare("SELECT * FROM project").map_err(sqlite)?;
    let columns = ["singleton", "project_id", "name", "revision"];
    if statement.column_names() != columns[..if json == 1 { 3 } else { 4 }] {
        return Err(ProjectError::Invalid("wrong project index schema"));
    }
    let mut rows = statement.query([]).map_err(sqlite)?;
    let row = rows
        .next()
        .map_err(sqlite)?
        .ok_or(ProjectError::Invalid("empty project index"))?;
    if row.get::<_, i64>(0).map_err(sqlite)? != 1
        || row.get::<_, String>(1).map_err(sqlite)? != metadata.project_id
        || row.get::<_, String>(2).map_err(sqlite)? != metadata.name
        || (json == FORMAT_VERSION && row.get::<_, i64>(3).map_err(sqlite)? != metadata.revision)
        || rows.next().map_err(sqlite)?.is_some()
    {
        return Err(ProjectError::Invalid("project.json and index differ"));
    }
    Ok(metadata)
}

pub(super) enum Change {
    Create,
    Migrate,
    Rename,
}

pub(super) fn write(root: &Path, metadata: &Metadata, change: Change) -> Result<()> {
    let path = root.join(DB);
    let mut flags = OpenFlags::SQLITE_OPEN_READ_WRITE;
    if matches!(change, Change::Create) {
        flags |= OpenFlags::SQLITE_OPEN_CREATE;
    }
    let mut conn = Connection::open_with_flags(&path, flags).map_err(sqlite)?;
    let tx = conn.transaction().map_err(sqlite)?;
    match change {
        Change::Create => {
            tx.execute_batch(V2_TABLE).map_err(sqlite)?;
            tx.execute(
                "INSERT INTO project VALUES(1,?1,?2,0)",
                params![metadata.project_id, metadata.name],
            )
            .map_err(sqlite)?;
        }
        Change::Migrate => {
            check_schema(&tx, 1)?;
            tx.execute_batch(
                "ALTER TABLE project ADD COLUMN revision INTEGER NOT NULL DEFAULT 0 CHECK (revision>=0)"
            ).map_err(sqlite)?;
        }
        Change::Rename => {
            check_schema(&tx, FORMAT_VERSION)?;
            tx.execute(
                "UPDATE project SET name=?1, revision=?2 WHERE singleton=1",
                params![metadata.name, metadata.revision],
            )
            .map_err(sqlite)?;
        }
    }
    tx.pragma_update(None, "user_version", FORMAT_VERSION)
        .map_err(sqlite)?;
    tx.commit().map_err(sqlite)?;
    conn.close().map_err(|(_, e)| sqlite(e))?;
    File::open(path)?.sync_all()?;
    #[cfg(test)]
    if super::tests::FAIL_AFTER_DB.take() {
        return Err(ProjectError::Invalid("injected after SQLite commit"));
    }
    let mut file = File::create(root.join(JSON))?;
    file.write_all(&serde_json::to_vec_pretty(metadata).map_err(invalid_json)?)?;
    file.sync_all()?;
    Ok(())
}
