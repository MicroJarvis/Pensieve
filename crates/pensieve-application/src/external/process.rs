use super::*;
use rustix::fs::{OFlags, fcntl_getfl, fcntl_setfl};
use rustix::io::Errno;
use rustix::process::{Pid, Signal, kill_process_group, test_kill_process_group};
use std::fs;
use std::io::Read;
use std::os::fd::AsFd;
use std::os::unix::{
    fs::PermissionsExt,
    process::{CommandExt, ExitStatusExt},
};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread;
use std::time::Instant;

const POLL: Duration = Duration::from_millis(5);
const CLEANUP_TIMEOUT: Duration = Duration::from_secs(2);
const LINE_LIMIT: usize = 8192;
const SOLVER_STDERR_MAX_LINES: usize = 20;
const SOLVER_STDERR_MAX_BYTES: usize = 4 * 1024;

struct Monitor<'a> {
    started: Instant,
    timeout: Duration,
    #[cfg(test)]
    source: Option<&'a Source>,
    cancellation: &'a Cancellation,
    observe: &'a mut dyn FnMut(Event),
    stage: Stage,
    version: Option<String>,
    progress: u8,
}

impl Monitor<'_> {
    fn check(&self) -> Result<(), Problem> {
        if self.cancellation.is_cancelled() {
            Err(Problem::Cancelled)
        } else if self.started.elapsed() >= self.timeout {
            Err(Problem::TimedOut)
        } else {
            Ok(())
        }
    }

    fn line(&mut self, stream: Stream, bytes: &[u8], complete: bool) {
        let text = String::from_utf8_lossy(bytes).into_owned();
        if complete && stream == Stream::Stdout {
            match self.stage {
                Stage::Version if self.version.is_none() && !text.trim().is_empty() => {
                    self.version = Some(text.trim().to_owned());
                }
                Stage::Run
                    if let Some(value) = text
                        .strip_prefix("progress=")
                        .and_then(|s| s.parse::<u8>().ok())
                        && value > self.progress
                        && value < 100 =>
                {
                    self.progress = value;
                    (self.observe)(Event::Progress(value));
                }
                _ => {}
            }
        }
        (self.observe)(Event::Log {
            stage: self.stage,
            stream,
            text,
        });
    }

    fn invoke(&mut self, command: &mut Command) -> Result<(), Problem> {
        self.check()?;
        #[cfg(test)]
        if let Some(Source::Fixture(fixture)) = self.source {
            fixture.verify(Path::new(command.get_program()))?;
        }
        let child = command
            .process_group(0)
            .env_clear()
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(io_problem)?;
        let mut group = Group::new(child);
        let result = self.watch(&mut group);
        // Clean up on every return path, including early exit of the leader.
        // Drop is a second line of defence if an observer unwinds.
        group.finish()?;
        result
    }

    fn watch(&mut self, group: &mut Group) -> Result<(), Problem> {
        let mut out = Pipe::new(group.child.stdout.take().unwrap(), Stream::Stdout)?;
        let mut err = Pipe::new(group.child.stderr.take().unwrap(), Stream::Stderr)?;
        loop {
            self.check()?;
            let active = out.pump(self)? | err.pump(self)?;
            if group.status.is_none() {
                // A final progress or version callback may have cancelled
                // while the leader was exiting.
                self.check()?;
                group.status = group.child.try_wait().map_err(io_problem)?;
                if group.status.is_some() {
                    // Never wait for EOF from an inherited writer. A successful
                    // leader leaving a live worker cannot certify its output.
                    group.finish()?;
                }
            }
            if let Some(status) = group.status
                && out.eof
                && err.eof
            {
                if !status.success() {
                    return Err(Problem::Exit {
                        code: status.code(),
                        signal: status.signal(),
                    });
                }
                if group.orphaned {
                    return Err(Problem::Descendants);
                }
                return self.check();
            }
            if !active {
                thread::sleep(POLL);
            }
        }
    }
}

struct Pipe<R> {
    reader: R,
    stream: Stream,
    pending: Vec<u8>,
    split: bool,
    eof: bool,
}

impl<R: Read + AsFd> Pipe<R> {
    fn new(reader: R, stream: Stream) -> Result<Self, Problem> {
        let flags = fcntl_getfl(&reader)
            .map_err(io::Error::from)
            .map_err(io_problem)?;
        fcntl_setfl(&reader, flags | OFlags::NONBLOCK)
            .map_err(io::Error::from)
            .map_err(io_problem)?;
        Ok(Self {
            reader,
            stream,
            pending: Vec::new(),
            split: false,
            eof: false,
        })
    }

    // At most one bounded read per turn, even for a continuously writing child.
    fn pump(&mut self, monitor: &mut Monitor<'_>) -> Result<bool, Problem> {
        if self.eof {
            return Ok(false);
        }
        let mut buffer = [0; LINE_LIMIT];
        let n = match self.reader.read(&mut buffer) {
            Ok(n) => n,
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                ) =>
            {
                return Ok(false);
            }
            Err(e) => return Err(io_problem(e)),
        };
        self.eof = n == 0;
        for &byte in &buffer[..n] {
            if matches!(byte, b'\n' | b'\r') {
                self.flush(monitor);
            } else {
                self.pending.push(byte);
                if self.pending.len() == LINE_LIMIT {
                    self.split = true;
                    monitor.line(self.stream, &self.pending, false);
                    self.pending.clear();
                }
            }
        }
        if self.eof {
            self.flush(monitor)
        }
        Ok(true)
    }

    fn flush(&mut self, monitor: &mut Monitor<'_>) {
        if !self.pending.is_empty() {
            monitor.line(self.stream, &self.pending, !self.split);
            self.pending.clear();
        }
        self.split = false;
    }
}

struct Group {
    child: Child,
    pid: Pid,
    status: Option<ExitStatus>,
    orphaned: bool,
    cleanup: Option<Result<(), io::ErrorKind>>,
}

impl Group {
    fn new(child: Child) -> Self {
        Self {
            pid: Pid::from_child(&child),
            child,
            status: None,
            orphaned: false,
            cleanup: None,
        }
    }

    fn finish(&mut self) -> Result<(), Problem> {
        // The exit observer, invoke and Drop share one bounded cleanup attempt.
        if let Some(result) = self.cleanup {
            return result.map_err(Problem::Cleanup);
        }
        let result = self.reap();
        self.cleanup = Some(result);
        result.map_err(Problem::Cleanup)
    }

    fn reap(&mut self) -> Result<(), io::ErrorKind> {
        let start = Instant::now();
        let leader_already_reaped = self.status.is_some();
        loop {
            // Even the first killpg can return EPERM on Darwin while the
            // leader exits. Signals are requests, never proof of cleanup.
            let mut failure = io::ErrorKind::TimedOut;
            match kill_process_group(self.pid, Signal::KILL) {
                Ok(()) => self.orphaned |= leader_already_reaped,
                Err(_) if self.status.is_none() => {
                    let _ = self.child.kill();
                }
                Err(_) => {}
            }
            if self.status.is_none() {
                match self.child.try_wait() {
                    Ok(status) => self.status = status,
                    Err(e) => failure = e.kind(),
                }
            }
            match test_kill_process_group(self.pid) {
                Err(Errno::SRCH) if self.status.is_some() => return Ok(()),
                Err(Errno::SRCH) | Ok(()) => {}
                Err(e) => failure = io::Error::from(e).kind(),
            }
            if start.elapsed() >= CLEANUP_TIMEOUT {
                return Err(failure);
            }
            thread::sleep(POLL);
        }
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

fn io_problem(e: io::Error) -> Problem {
    Problem::Io(e.kind())
}

fn resolve(job: &Job, name: &str, manual: Option<&Path>) -> Result<PathBuf, Problem> {
    let executable = |path: &Path| {
        fs::metadata(path)
            .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
    };
    let path = if let Some(path) = manual {
        path.to_owned()
    } else {
        let search = match &job.source {
            #[cfg(target_os = "macos")]
            Source::Research(_) => return Err(Problem::UnsupportedProtocol),
            Source::Tool(..) => std::env::var_os("PATH").unwrap_or_default(),
            #[cfg(test)]
            Source::Fixture(fixture) => fixture.search_path(),
        };
        std::env::split_paths(&search)
            .filter(|dir| dir.is_absolute())
            .map(|dir| dir.join(name))
            .find(|p| executable(p))
            .ok_or_else(|| Problem::MissingExecutable(name.into()))?
    };
    let path = path.canonicalize().map_err(|e| match e.kind() {
        io::ErrorKind::NotFound => Problem::MissingExecutable(path.clone()),
        _ => io_problem(e),
    })?;
    if !executable(&path) {
        return Err(Problem::NotExecutable(path));
    }
    Ok(path)
}

pub(super) fn execute(
    job: &Job,
    name: &str,
    manual: Option<&Path>,
    cancellation: &Cancellation,
    observe: &mut dyn FnMut(Event),
) -> Result<Candidate, Failure> {
    #[cfg(test)]
    assert!(
        matches!(job.source, Source::Fixture(_)),
        "unapproved tool reached discovery"
    );
    let mut monitor = Monitor {
        started: Instant::now(),
        timeout: job.timeout,
        #[cfg(test)]
        source: Some(&job.source),
        cancellation,
        observe,
        stage: Stage::Discovery,
        version: None,
        progress: 0,
    };
    prepare_and_run(job, name, manual, &mut monitor).map_err(|problem| Failure {
        stage: monitor.stage,
        problem,
    })
}

fn prepare_and_run(
    job: &Job,
    name: &str,
    manual: Option<&Path>,
    monitor: &mut Monitor<'_>,
) -> Result<Candidate, Problem> {
    monitor.check()?;
    let executable = resolve(job, name, manual)?;
    (monitor.observe)(Event::Resolved(executable.clone()));
    monitor.stage = Stage::Prepare;
    monitor.check()?;
    let input = job.input.canonicalize().map_err(io_problem)?;
    let workspace = tempfile::Builder::new()
        .prefix("pensieve job ")
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir()
        .map_err(io_problem)?;
    let root = workspace.path().canonicalize().map_err(io_problem)?;
    let probe = root.join("version");
    let work = root.join("run");
    fs::create_dir(&probe).map_err(io_problem)?;
    fs::create_dir(&work).map_err(io_problem)?;
    #[cfg(target_os = "macos")]
    if let Source::Research(_) = job.source {
        monitor.stage = Stage::Version;
        if !pensieve_reconstruction::admission::reviewed_supervisor(
            &fs::read(&executable).map_err(io_problem)?,
        ) {
            return Err(Problem::InvalidVersion);
        }
        let version = "loopmap-infer 1.0.0".to_owned();
        monitor.stage = Stage::Run;
        monitor.invoke(
            Command::new(&executable)
                .current_dir(&work)
                .args(["-I", "-S", "-B", "-c", include_str!("loopmap.py")])
                .arg(input),
        )?;
        monitor.stage = Stage::Output;
        let output = work.join("scene.npz");
        for (path, limit) in [
            (&output, 20 * 1024 * 1024),
            (&root.join("launch.json"), 32768),
        ] {
            if !fs::symlink_metadata(path)
                .is_ok_and(|m| m.is_file() && (1..=limit).contains(&m.len()))
            {
                return Err(Problem::InvalidOutput);
            }
        }
        monitor.check()?;
        (monitor.observe)(Event::Version(version.clone()));
        (monitor.observe)(Event::Progress(100));
        return Ok(Candidate {
            executable,
            version,
            output,
            _workspace: workspace,
        });
    }
    let output = work.join("candidate output");

    monitor.stage = Stage::Version;
    monitor.invoke(
        Command::new(&executable)
            .current_dir(probe)
            .arg("--version"),
    )?;
    let version = monitor.version.take().ok_or(Problem::InvalidVersion)?;
    (monitor.observe)(Event::Version(version.clone()));

    monitor.stage = Stage::Run;
    monitor.invoke(
        Command::new(&executable)
            .current_dir(&work)
            .arg("--input")
            .arg(input)
            .arg("--output")
            .arg(&output),
    )?;

    monitor.stage = Stage::Output;
    let valid = fs::symlink_metadata(&output).is_ok_and(|meta| meta.is_file() && meta.len() > 0);
    if !valid {
        return Err(Problem::InvalidOutput);
    }
    monitor.check()?;
    (monitor.observe)(Event::Progress(100));
    Ok(Candidate {
        executable,
        version,
        output,
        _workspace: workspace,
    })
}

/// Bounded captured output from an application-owned helper tool.
#[derive(Debug, Default)]
pub(crate) struct CommandOutput {
    pub stdout: Vec<String>,
    pub stderr: Vec<String>,
}

/// Reuse the same bounded pipes, process group cleanup and deadline for
/// application-owned media tools such as `ffmpeg` and `ffprobe`.
pub(crate) fn monitor_tool(
    command: &mut Command,
    timeout: Duration,
    cancellation: &Cancellation,
    max_lines: usize,
) -> Result<CommandOutput, (Problem, CommandOutput)> {
    let mut output = CommandOutput::default();
    let result = Monitor {
        started: Instant::now(),
        timeout,
        #[cfg(test)]
        source: None,
        cancellation,
        observe: &mut |event| {
            if let Event::Log { stream, text, .. } = event {
                let target = match stream {
                    Stream::Stdout => &mut output.stdout,
                    Stream::Stderr => &mut output.stderr,
                };
                if target.len() < max_lines {
                    target.push(text);
                } else if stream == Stream::Stderr && max_lines > 0 {
                    target.remove(0);
                    target.push(text);
                }
            }
        },
        stage: Stage::Run,
        version: None,
        progress: 0,
    }
    .invoke(command);
    match result {
        Ok(()) => Ok(output),
        Err(problem) => Err((problem, output)),
    }
}

#[derive(Debug, Default)]
struct BoundedStderrTail {
    lines: std::collections::VecDeque<String>,
    bytes: usize,
}

impl BoundedStderrTail {
    fn push(&mut self, mut line: String) {
        if line.len() > SOLVER_STDERR_MAX_BYTES {
            let mut start = line.len() - SOLVER_STDERR_MAX_BYTES;
            while start < line.len() && !line.is_char_boundary(start) {
                start += 1;
            }
            line = line[start..].to_owned();
        }
        let added = line.len() + usize::from(!self.lines.is_empty());
        self.bytes += added;
        self.lines.push_back(line);
        while self.lines.len() > SOLVER_STDERR_MAX_LINES
            || (self.lines.len() > 1 && self.bytes > SOLVER_STDERR_MAX_BYTES)
        {
            if let Some(removed) = self.lines.pop_front() {
                let sub = removed.len() + usize::from(!self.lines.is_empty());
                self.bytes = self.bytes.saturating_sub(sub);
            }
        }
    }

    fn into_string(self) -> String {
        let mut out = String::with_capacity(self.bytes);
        for (i, line) in self.lines.into_iter().enumerate() {
            if i > 0 {
                out.push('\n');
            }
            out.push_str(&line);
        }
        out
    }
}

/// Reuse the same bounded pipes, process group cleanup and deadline for the
/// application-owned local photo adapter. No executable comes from job JSON.
pub(crate) fn monitor_solver(
    command: &mut Command,
    cancellation: &Cancellation,
) -> Result<(), (Problem, String)> {
    let mut stderr_tail = BoundedStderrTail::default();
    let result = Monitor {
        started: Instant::now(),
        timeout: Duration::from_secs(1200),
        #[cfg(test)]
        source: None,
        cancellation,
        observe: &mut |event| {
            if let Event::Log { stream, text, .. } = event {
                eprintln!("solver: {text}");
                if stream == Stream::Stderr {
                    stderr_tail.push(text);
                }
            }
        },
        stage: Stage::Run,
        version: None,
        progress: 0,
    }
    .invoke(command);
    match result {
        Ok(()) => Ok(()),
        Err(problem) => Err((problem, stderr_tail.into_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_stderr_tail_caps_lines_and_bytes_utf8_safely() {
        let mut tail = BoundedStderrTail::default();
        for i in 0..35 {
            tail.push(format!("line-{i:02}"));
        }
        let joined = tail.into_string();
        assert_eq!(joined.lines().count(), SOLVER_STDERR_MAX_LINES);
        assert!(!joined.contains("line-00"));
        assert!(joined.contains("line-15"));
        assert!(joined.contains("line-34"));

        let mut big = BoundedStderrTail::default();
        big.push("中".repeat(3000));
        let capped = big.into_string();
        assert!(capped.len() <= SOLVER_STDERR_MAX_BYTES);
        assert!(!capped.is_empty());
    }

    #[test]
    fn monitor_solver_preserves_bounded_stderr_tail_on_nonzero_exit() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args([
            "-c",
            "i=0; while [ $i -lt 30 ]; do echo \"early-$i\" >&2; i=$((i+1)); done; \
             echo 'Traceback (most recent call last):' >&2; \
             echo 'ValueError: synthetic loopmap traceback' >&2; \
             exit 1",
        ]);
        let (problem, stderr) = monitor_solver(&mut cmd, &Cancellation::default()).unwrap_err();
        assert_eq!(
            problem,
            Problem::Exit {
                code: Some(1),
                signal: None
            }
        );
        assert!(stderr.lines().count() <= SOLVER_STDERR_MAX_LINES);
        assert!(stderr.len() <= SOLVER_STDERR_MAX_BYTES);
        assert!(!stderr.contains("early-0\n"));
        assert!(stderr.contains("Traceback (most recent call last):"));
        assert!(stderr.contains("ValueError: synthetic loopmap traceback"));
    }
}
