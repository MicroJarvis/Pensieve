// Darwin CPU evidence driver. The direct parent exclusively owns both
// readers, the ACK writer, and wait4. No observer child or device access.
#define _DARWIN_C_SOURCE
#include <errno.h>
#include <limits.h>
#include <fcntl.h>
#include <inttypes.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <unwind.h>

#define LIMIT (16u << 20)
#define DISK 385366016ULL
#define TEST "gpu_raster_vjp::option1_verify::window"

// Mirror the pinned panic_unwind/gcc.rs repr(C) layout. The boxed trait
// object stores two pointers. No native exception is intercepted or modified.
struct exception_layout {
  struct _Unwind_Exception unwind;
  const void *canary;
  void *cause[2];
};
_Static_assert(sizeof(struct exception_layout) <= 64, "exception charge");
_Static_assert(sizeof(int) == 4, "startup message");
struct stream {
  int reader, file;
  uint64_t seen, saved, chunks, eof, lost;
  bool discard;
};
struct supervisor {
  int ack, first, stops, points, interruptions, shorts;
  struct stream stream[2];
  const char *fault;
  char line[256];
  size_t len;
  bool overflow;
  int first_point, replies;
  uint64_t first_ns, first_out, first_err;
  const char *phase;
  bool io_error;
  char cause[512];
};
static struct supervisor state;
// Keep this forked bank separate from the original supervisor ABI.
static struct {
  uint64_t serial, mask, first_mask, first_order, wait, eof[2], startup, journal;
  uint64_t before[2], crossed[2], block[2], when[2], order[2], point, startup_ns, journal_ns;
  uint64_t cursor[2], valid[2], base[2], remainder[2], adjust[2];
  uint64_t wait_intr, poll_intr, save_intr, ack_intr, reserved[2];
  unsigned char output[101], error[265];
} marks;
_Static_assert(sizeof marks == 672, "contract 5 marks layout");
_Static_assert(sizeof marks <= 1024, "P_marks");
static char blocks[2][16384];
_Static_assert(sizeof state == 976 && sizeof state <= 8192 && sizeof(void *) == 8, "control pool");
_Static_assert(2 * sizeof blocks <= 65536, "forked stream buffers");

static uint64_t now(void) {
  struct timespec t;
  if (clock_gettime(CLOCK_MONOTONIC, &t))
    _exit(77);
  if (t.tv_sec < 0 || (uint64_t)t.tv_sec > (UINT64_MAX - t.tv_nsec) / 1000000000ULL)
    _exit(77);
  return t.tv_sec * UINT64_C(1000000000) + t.tv_nsec;
}

static bool fault(const char *value) { return strcmp(state.fault, value) == 0; }

static void close_ack(void) {
  if (state.ack >= 0) {
    close(state.ack);
    state.ack = -1;
    ++state.stops;
  }
}

static void reject_at(int reason, const char *phase) {
  if (!state.first) {
    marks.first_order = ++marks.serial;
    marks.first_mask = marks.mask;
    state.first = reason;
    state.first_point = state.points;
    state.first_ns = now();
    state.first_out = state.stream[0].seen;
    state.first_err = state.stream[1].seen;
    state.phase = phase;
  }
  close_ack();
}
#define reject(reason) reject_at((reason), __func__)

// No file operations while the owner needs us to drain its pipes. Keep
// the original cause and the persistence result in separate fields.
static void persist(const char *run) {
  if (!state.first)
    return;
  int len = snprintf(state.cause, sizeof state.cause,
      "first=%d points=%d out=%llu err=%llu phase=%s ns=%llu run=%s parent=%d order=%llu mask=%llu\n",
      state.first, state.first_point, state.first_out, state.first_err,
      state.phase, state.first_ns, run, getpid(), marks.first_order, marks.first_mask);
  if (len <= 0 || (size_t)len >= sizeof state.cause)
    _exit(80);
  int flags = fault("first-fail") ? O_RDONLY : O_WRONLY;
  int fd = open("first.error", flags | O_CREAT | O_EXCL, 0600);
  int opened = fd < 0 ? errno : 0;
  ssize_t n = fd < 0 ? -1 : write(fd, state.cause, (size_t)len);
  int error = n < 0 ? errno : 0;
  struct stat info;
  long long valid = fd >= 0 && fstat(fd, &info) == 0 ? info.st_size : -1;
  int synced = fd < 0 ? -1 : fsync(fd) ? errno : 0;
  int closed = fd < 0 ? -1 : close(fd) ? errno : 0;
  state.cause[len-1] = 0;
  printf("cause=%d %s open=%d wrote=%zd error=%d valid=%lld sync=%d close=%d\n",
         state.first, state.cause, opened, n, error, valid, synced, closed);
}

static int nonblocking(int fd) {
  int flags = fcntl(fd, F_GETFL);
  return flags < 0 ? -1 : fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

static void count(uint64_t *value, uint64_t increment) {
  if (*value > UINT64_MAX - increment) {
    state.io_error = true;
    reject(EOVERFLOW);
    return;
  }
  *value += increment;
}

static void interrupted(uint64_t *source) {
  if (state.interruptions == INT_MAX) {
    state.io_error = true;
    reject(EOVERFLOW);
    return;
  }
  ++state.interruptions;
  count(source, 1);
}

static void checkpoint(void) {
  const char *expected[] = {"held", "handoff", "held", "handoff",
                            "held", "handoff", "peak", "unwind"};
  if (state.ack < 0)
    return;
  char label[16];
  if (state.points >= 8 || sscanf(state.line, "checkpoint=%15s", label) != 1 ||
      strcmp(label, expected[state.points])) {
    reject(EPROTO);
    return;
  }
  state.points++;
  uint64_t scan_ns = now();
  bool no_reply = fault("eof") || fault("stop") || fault("first-fail");
  bool invalid = fault("bad") || (fault("last") && state.points == 8);
  const char byte = invalid ? '-' : '+';
  ssize_t sent = 0;
  int error = 0;
  if (!no_reply) {
    if (fault("late"))
      usleep(150000);
    do {
      sent = write(state.ack, &byte, 1);
      if (sent < 0 && errno == EINTR)
        count(&marks.ack_intr, 1);
    } while (sent < 0 && errno == EINTR);
    error = sent < 0 ? errno : 0;
    state.replies += sent == 1;
  }
  marks.point = ++marks.serial;
  printf("point=%d label=%s ns=%llu out=%llu err=%llu sent=%zd byte=%d error=%d fifo=%d at=%llu order=%llu\n",
         state.points, label, scan_ns, state.stream[0].seen, state.stream[1].seen,
         sent, no_reply ? 0 : byte, error, state.replies, now(), marks.point);
  if (no_reply)
    reject(fault("stop") ? ECANCELED : EPIPE);
  else if (fault("late"))
    reject(ETIMEDOUT);
  else if (sent != 1 || invalid)
    reject(invalid ? EPROTO : error);

}

static void scan(const char *data, size_t length) {
  for (size_t i = 0; i < length; ++i) {
    if (data[i] == '\n') {
      state.line[state.len] = 0;
      if (!strncmp(state.line, "checkpoint=", 11)) {
        if (state.overflow)
          reject(EOVERFLOW);
        else
          checkpoint();
      }
      state.len = 0;
      state.overflow = false;
    } else if (state.len + 1 < sizeof state.line)
      state.line[state.len++] = data[i];
    else
      state.overflow = true;
  }
}

static void remember_tail(int i, const char *data, size_t length) {
  unsigned char *dst = i ? marks.error : marks.output;
  size_t width = i ? sizeof marks.error : sizeof marks.output;
  if (length >= width) {
    memcpy(dst, data + length - width, width);
    marks.cursor[i] = 0;
    marks.valid[i] = width;
    return;
  }
  size_t cursor = marks.cursor[i];
  size_t first = width - cursor;
  if (first > length)
    first = length;
  memcpy(dst + cursor, data, first);
  memcpy(dst, data + first, length - first);
  marks.cursor[i] = (cursor + length) % width;
  size_t valid = marks.valid[i] + length;
  marks.valid[i] = valid < width ? valid : width;
}

// Only encode after both pipes have been drained and T has been reaped.
static void print_tail(int i) {
  const char digits[] = "0123456789abcdef";
  const unsigned char *src = i ? marks.error : marks.output;
  size_t width = i ? sizeof marks.error : sizeof marks.output;
  size_t size = marks.valid[i];
  size_t start = size == width ? marks.cursor[i] : 0;
  for (size_t offset = 0; offset < size; offset += 64) {
    char hex[129];
    size_t n = size - offset > 64 ? 64 : size - offset;
    for (size_t j = 0; j < n; ++j) {
      unsigned byte = src[(start + offset + j) % width];
      hex[2*j] = digits[byte >> 4];
      hex[2*j+1] = digits[byte & 15];
    }
    hex[2*n] = 0;
    printf("tail=%d part=%zu hex=%s\n", i, offset / 64, hex);
  }
}

static size_t ideal(size_t n) { return n ? (n - 1) / 17 : 0; }

static void save(struct stream *s, const char *data, size_t n) {
  size_t index = (size_t)(s - state.stream);
  bool capped = fault("full") || fault("full16");
  size_t cap = capped ? (index ? 976 : fault("full16") ? 16 : 64) : LIMIT;
  // Only a pending byte beyond the registered prefix triggers a fault.
  while (n && !s->discard) {
    size_t amount = cap - s->saved;
    if (amount > n)
      amount = n;
    bool limited = fault("short") && amount > 17;
    if (limited) {
      if (state.shorts == INT_MAX) {
        state.io_error = true;
        reject(EOVERFLOW);
        return;
      }
      amount = 17;
      ++state.shorts;
    }
    ssize_t written;
    if (!amount) {
      errno = capped ? ENOSPC : EFBIG;
      written = -1;
    } else
      written = write(s->file, data, amount);
    if (written < 0 && errno == EINTR) {
      count(&marks.save_intr, 1);
      if (limited)
        count(&marks.adjust[index], 1);
      continue;
    }
    if (limited && written > 0)
      count(&marks.adjust[index], 1 - (ideal(n) - ideal(n - (size_t)written)));
    if (written <= 0) {
      int reason = written == 0 ? EIO : errno;
      marks.before[index] = s->seen - (uint64_t)(data - blocks[index]) - n;
      marks.crossed[index] = s->seen;
      marks.block[index] = s->chunks;
      marks.when[index] = now();
      marks.order[index] = ++marks.serial;
      s->discard = true;
      s->lost = s->saved;
      reject(reason);
      return;
    }
    s->saved += written;
    data += written;
    n -= written;
  }
}

static void drain(int index) {
  struct stream *s = &state.stream[index];
  char *data = blocks[index];
  ssize_t n = read(s->reader, data, sizeof blocks[index]);
  if (n < 0 && (errno == EINTR || errno == EAGAIN))
    return;
  if (n <= 0) {
    if (n < 0)
      reject(errno);
    else {
      s->eof = now();
      marks.eof[index] = ++marks.serial;
      marks.mask |= 1u << index;
    }
    close(s->reader);
    s->reader = -1;
    return;
  }
  if (s->seen > UINT64_MAX - (uint64_t)n) {
    reject(EOVERFLOW);
    return;
  }
  if (fault("full") || fault("full16"))
    remember_tail(index, data, (size_t)n);
  if (fault("short")) {
    size_t q = ideal((size_t)n);
    count(&marks.base[index], q);
    count(&marks.remainder[index], (size_t)n - 17 * q);
  }
  s->chunks++;
  s->seen += n;
  save(s, data, (size_t)n);
  if (!index)
    scan(data, (size_t)n);
}

static void alarm_signal(int signal_number) { (void)signal_number; }

static void start_error(int fd, int stage) {
  int data[2] = {stage, errno};
  ssize_t count;
  do {
    count = write(fd, data, sizeof data);
  } while (count < 0 && errno == EINTR);
  _exit(stage);
}

static void launch(char **argv, int in, int out, int err, int broken,
                   int startup) {
  char mode[64], fault_arg[64], run[32];
  snprintf(mode, sizeof mode, "C16_MODE=%s", argv[2]);
  snprintf(fault_arg, sizeof fault_arg, "C16_FAULT=%s", argv[3]);
  snprintf(run, sizeof run, "C16_RUN=%s", argv[4]);
  char *env[] = {mode, fault_arg, run, NULL};
  char *args[] = {argv[1], "--ignored",        "--exact",
                  TEST,    "--test-threads=1", "--nocapture",
                  NULL};
  _Static_assert(sizeof args + sizeof env <= 16 * sizeof(void *), "exec vectors");
  if (dup2(fault("dup") ? -1 : in, 0) < 0 || dup2(out, 1) < 0 ||
      dup2(err, 2) < 0 || dup2(broken, 3) < 0)
    start_error(startup, 75);
  // The launcher closes inherited descriptors. The pipe set is allocated
  // first, then both log files. Explicitly close even the unused write ends.
  for (int fd = 4; fd <= state.stream[1].file; ++fd)
    if (fd != startup)
      close(fd);
  execve(fault("exec") ? "/nonexistent-c16-leaf" : argv[1], args, env);
  start_error(startup, 76);
}

static int log_file(const char *path) {
  return open(path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
}

int main(int argc, char **argv, char **envp) {
  // Launcher predicate test only. There is no child or live owner here.
  if (argc == 2 && !strcmp(argv[1], "--test-terminal-signal")) {
    signal(SIGTERM, SIG_DFL);
    raise(SIGTERM);
    return 79;
  }
  struct statvfs vol;
  if (argc != 5 || envp[0] || strlen(argv[0]) > 255 || strlen(argv[1]) > 165 ||
      (strcmp(argv[2], "layout") && strcmp(argv[2], "control")) ||
      strlen(argv[3]) > 24 || strlen(argv[4]) > 10 || statvfs(".", &vol) ||
      !vol.f_frsize || vol.f_bavail < (DISK + vol.f_frsize - 1) / vol.f_frsize)
    return 70;
  state.fault = argv[3];
  setbuf(stdout, NULL);
  signal(SIGPIPE, SIG_IGN);
  int broken[2], ack[2], out[2], err[2], startup[2];
  if (pipe(broken) || broken[0] != 3 || pipe(ack) || pipe(out) || pipe(err) ||
      pipe(startup))
    return 71;
  if (fcntl(startup[1], F_SETFD, FD_CLOEXEC) || nonblocking(ack[0]) ||
      nonblocking(ack[1]) || nonblocking(out[0]) || nonblocking(out[1]) ||
      nonblocking(err[0]) || nonblocking(err[1]) || nonblocking(startup[0]))
    return 72;
  state.stream[0].reader = out[0];
  state.stream[1].reader = err[0];
  state.stream[0].file = log_file("owner.out");
  state.stream[1].file = log_file("owner.err");
  if (state.stream[0].file < 0 || state.stream[1].file < 0)
    return 73;
  state.ack = ack[1];
  uint64_t begin = now();
  if (begin > UINT64_MAX - 35000000000ULL)
    return 74;
  uint64_t deadline = begin + 35000000000ULL;
  pid_t pid = fork();
  if (pid < 0)
    return 74;
  if (pid == 0)
    launch(argv, ack[0], out[1], err[1], broken[1], startup[1]);
  close(startup[1]);
  close(broken[0]);
  close(broken[1]);
  close(ack[0]);
  close(out[1]);
  int extra = fault("leak") ? err[1] : -1;
  if (extra < 0)
    close(err[1]);
  printf("run=%s mode=%s fault=%s parent=%d child=%d begin=%llu control=%zu "
         "blocks=%zu disk=%llu exception=%zu alignment=%zu "
         "abi=%zu/%zu/%zu/%zu/%zu/%zu/%zu/%zu/%zu\n",
         argv[4], argv[2], state.fault, getpid(), pid, begin, sizeof state,
         sizeof blocks, vol.f_bavail * (uint64_t)vol.f_frsize,
         sizeof(struct exception_layout), _Alignof(struct exception_layout),
         _Alignof(struct supervisor), sizeof blocks[0], sizeof state.line,
         sizeof(int), _Alignof(int), sizeof(void *), _Alignof(void *),
         sizeof(char), _Alignof(char));
  printf("role=P argc=%d env=0 run=%s target=%s attempted=%s\n", argc, argv[4], argv[1],
         fault("exec") ? "/nonexistent-c16-leaf" : fault("dup") ? "dup2" : argv[1]);
  if (fault("intr")) {
    struct sigaction action = {0};
    action.sa_handler = alarm_signal;
    sigaction(SIGALRM, &action, NULL);
    struct itimerval timer = {.it_value = {.tv_usec = 1000}};
    setitimer(ITIMER_REAL, &timer, NULL);
  }
  int status = 0;
  uint64_t reaped = 0;
  struct rusage usage = {0};
  while (!reaped || state.stream[0].reader >= 0 ||
         state.stream[1].reader >= 0) {
    if (now() >= deadline) {
      reject(ETIMEDOUT);
      if (reaped)
        break;
    }
    bool both_closed = state.stream[0].reader < 0 && state.stream[1].reader < 0;
    if (!reaped && (!fault("tail-first") || both_closed || state.first)) {
      pid_t got = wait4(pid, &status, WNOHANG, &usage);
      if (got < 0 && errno == EINTR) {
        interrupted(&marks.wait_intr);
        continue;
      }
      if (got < 0) {
        reject(errno);
        break;
      }
      if (got == pid && (WIFEXITED(status) || WIFSIGNALED(status))) {
        reaped = now();
        marks.wait = ++marks.serial;
        marks.mask |= 4;
        if (!WIFEXITED(status) || WEXITSTATUS(status) || usage.ru_maxrss <= 0)
          reject_at(ECHILD, "wait4");
        if (extra >= 0) {
          close(extra);
          extra = -1;
          reject_at(EBADF, "leak");
        }
      }
    }
    struct pollfd fds[2];
    for (int i = 0; i < 2; ++i) {
      bool paused = (fault("congest") && i == 1 && state.points == 0 &&
                     now() < begin + 150000000ULL) ||
                    (fault("status-first") && state.points == 8 && !reaped &&
                     !state.first);
      fds[i] = (struct pollfd){.fd = paused ? -1 : state.stream[i].reader,
                               .events = POLLIN};
    }
    int ready = poll(fds, 2, 2);
    if (ready < 0) {
      if (errno == EINTR) {
        interrupted(&marks.poll_intr);
        continue;
      }
      reject(errno);
      continue;
    }
    for (int i = 0; i < 2; ++i)
      if (fds[i].revents)
        drain(i);
  }
  close_ack();
  int failure[2] = {0};
  ssize_t n;
  do {
    n = read(startup[0], failure, sizeof failure);
  } while (n < 0 && errno == EINTR);
  close(startup[0]);
  marks.startup = ++marks.serial;
  marks.startup_ns = now();
  marks.mask |= 8;
  if (n != 0 || !reaped || state.points != 8)
    reject_at(EPROTO, "startup");
  for (int i = 0; i < 2; ++i) {
    struct stream *stream = &state.stream[i];
    if (!stream->eof || fsync(stream->file) < 0)
      state.io_error = true;
    if (close(stream->file))
      state.io_error = true;
  }
  if (state.io_error)
    reject(EIO);
  char *journal = blocks[0];
  int f = open("owner.state", O_RDONLY);
  ssize_t size = f < 0 ? -1 : read(f, journal, sizeof blocks[0] - 1);
  if (f >= 0)
    close(f);
  bool valid = false;
  if (size > 0) {
    journal[size] = 0;
    valid = strstr(journal, "\nend checkpoints=8 transport=None ") &&
            strstr(journal, "retained=0 dropped=1 fresh=");
  }
  marks.journal = ++marks.serial;
  marks.journal_ns = now();
  marks.mask |= 16;
  if (!valid)
    reject_at(EPROTO, "journal");
  printf("base0=%llu base1=%llu rem0=%llu rem1=%llu adj0=%llu adj1=%llu "
         "wintr=%llu pintr=%llu sintr=%llu aintr=%llu\n",
         marks.base[0], marks.base[1], marks.remainder[0], marks.remainder[1],
         marks.adjust[0], marks.adjust[1], marks.wait_intr, marks.poll_intr,
         marks.save_intr, marks.ack_intr);
  if (fault("full") || fault("full16")) {
    print_tail(0);
    print_tail(1);
  }
  printf("marks=%zu wait=%llu out_eof=%llu err_eof=%llu startup=%llu startup_ns=%llu "
         "journal=%llu journal_ns=%llu valid=%d\n",
         sizeof marks, marks.wait, marks.eof[0], marks.eof[1], marks.startup,
         marks.startup_ns, marks.journal, marks.journal_ns, valid);
  persist(argv[4]);
  printf("stage=%d errno=%d wait4=%llu raw=%d exit=%d signal=%d rss=%ld\n",
         failure[0], failure[1], reaped, status,
         reaped && WIFEXITED(status) ? WEXITSTATUS(status) : -1,
         reaped && WIFSIGNALED(status) ? WTERMSIG(status) : 0, usage.ru_maxrss);
  for (int i = 0; i < 2; ++i) {
    struct stream *s = &state.stream[i];
    printf(
        "stream=%d reads=%llu seen=%llu saved=%llu first_lost=%lld eof=%llu order=%llu before=%llu crossed=%llu block=%llu at=%llu\n",
        i, s->chunks, s->seen, s->saved, s->discard ? (long long)s->lost : -1LL,
        s->eof, marks.order[i], marks.before[i], marks.crossed[i], marks.block[i], marks.when[i]);
  }
  if (getrusage(RUSAGE_SELF, &usage) || usage.ru_maxrss <= 0)
    return 78;
  printf("pre_exit=%llu self_rss=%ld first=%d ack_closes=%d stops=%d short=%d "
         "intr=%d writes=%d io=%d\n",
         now(), usage.ru_maxrss, state.first, state.stops, state.points,
         state.shorts, state.interruptions, state.replies, state.io_error);
  return state.first || ferror(stdout) ? 1 : 0;
}
