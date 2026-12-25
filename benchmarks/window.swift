// macOS only. Never create a display stream or save audio, cursor or child windows.
import AppKit
import AVFoundation
import ScreenCaptureKit

func require(_ ok: Bool, _ reason: String) {
    if !ok {
        FileHandle.standardError.write(Data((reason + "\n").utf8))
        exit(1)
    }
}

func log(_ row: [String: Any]) {
    let data = try! JSONSerialization.data(withJSONObject: row, options: [.sortedKeys])
    FileHandle.standardOutput.write(data + Data([10]))
}

final class Receiver: NSObject, SCStreamOutput {
    let writer: AVAssetWriter
    let input: AVAssetWriterInput
    let encoder: AVAssetWriterInput.PixelBufferReceiver
    let prefix: UInt64
    var first: UInt64 = 0
    var last: UInt64 = 0
    var frames = 0
    var ended = false
    var timebase = mach_timebase_info_data_t()

    init(nonce: UInt64) throws {
        prefix = 0xa5 << 32 | nonce
        writer = try AVAssetWriter(url: URL(fileURLWithPath: "window.mp4"), fileType: .mp4)
        input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 960, AVVideoHeightKey: 540,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 5_000_000,
                                              AVVideoAllowFrameReorderingKey: false]])
        input.mediaTimeScale = 90_000
        encoder = writer.inputPixelBufferReceiver(for: input, pixelBufferAttributes: nil)
        super.init()
        mach_timebase_info(&timebase)
        try writer.start()
        writer.startSession(atSourceTime: .zero)
    }

    func marker(_ buffer: CVPixelBuffer) -> UInt64 {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let base = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
        let y = 10 * CVPixelBufferGetBytesPerRow(buffer)
        var code: UInt64 = 0
        for i in 0..<64 {
            let pixel = base[y + 4 * (102 + i * 12) + 1]
            code = (code << 1) | (pixel > 128 ? 1 : 0)
        }
        return code
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sample: CMSampleBuffer,
                of type: SCStreamOutputType) {
        guard !ended, type == .screen, sample.isValid,
              let a = CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false)
                  as? [[SCStreamFrameInfo: Any]], let meta = a.first,
              let status = meta[.status] as? Int else { return }
        if status == SCFrameStatus.idle.rawValue { return }
        let complete = status == SCFrameStatus.complete.rawValue
        if !complete && frames == 0 && status != SCFrameStatus.started.rawValue { return }
        require(complete || frames == 0, "stream paused or screen blank")
        guard let ticks = meta[.displayTime] as? UInt64, let buffer = sample.imageBuffer else {
            require(frames == 0, "missing display timestamp"); return
        }
        accept(buffer, ticks: ticks, status: status)
    }

    func accept(_ buffer: CVPixelBuffer, ticks: UInt64, status: Int) {
        require(CVPixelBufferGetWidth(buffer) == 960 && CVPixelBufferGetHeight(buffer) == 540 &&
                CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_32BGRA, "bad window format")
        let code = marker(buffer)
        if frames == 0 && code != prefix << 24 { return }
        require(code >> 24 == prefix, "window marker lost")
        let op = code & 0xffffff
        let time = UInt64(timebase.denom).dividingFullWidth(ticks.multipliedFullWidth(by:
            UInt64(timebase.numer))).quotient
        require(time > last, "non-monotonic WindowServer display time")
        if frames == 0 { first = time }
        let pts = CMTime(value: Int64(time - first), timescale: 1_000_000_000)
        // The sample stays immutable. The marker read lock is already released.
        // Hold this sample on the serial callback queue until accepted. Do not
        // advance the marker log or change its display timestamp on a retry.
        var retries = 0
        while true {
            let readOnly = CVReadOnlyPixelBuffer(unsafeBuffer: buffer)
            do {
                if try encoder.appendImmediately(readOnly, with: pts) { break }
            } catch {
                require(false, "video encoder failed: \(error)")
            }
            retries += 1
            require(retries <= 200, "sustained video encoder backpressure")
            usleep(1000)
        }
        log(["index": frames, "op": op, "ticks": ticks, "host": time, "status": status])
        last = time
        frames += 1
        if frames == 1 {
            require(FileManager.default.createFile(atPath: "ready", contents: nil), "ready failed")
        }
        if op == 0xffffff {
            ended = true
            encoder.finish()
            writer.finishWriting { [self] in
                require(writer.status == .completed, "incomplete movie")
                log(["frames": frames, "end": last])
                exit(0)
            }
        }
    }
}

@main struct Capture {
    @MainActor static func main() async throws {
        // Initialize AppKit and the WindowServer connection before querying NSScreen.
        _ = NSApplication.shared
        let pid = Int32(CommandLine.arguments[1])!
        let name = CommandLine.arguments[2]
        let nonce = UInt64(CommandLine.arguments[3])!
        require(CGPreflightScreenCaptureAccess(), "Screen Recording permission required")
        for _ in 0..<150 {
            let content = try await SCShareableContent.excludingDesktopWindows(true,
                                                                              onScreenWindowsOnly: true)
            let matches = content.windows.filter {
                $0.owningApplication?.processID == pid && $0.isOnScreen &&
                $0.frame.size == CGSize(width: 960, height: 540)
            }
            guard matches.count == 1, let window = matches.first else {
                try await Task.sleep(nanoseconds: 100_000_000)
                continue
            }
            let receiver = try Receiver(nonce: nonce)
            let filter = SCContentFilter(desktopIndependentWindow: window)
            let config = SCStreamConfiguration()
            config.width = 960
            config.height = 540
            config.pixelFormat = kCVPixelFormatType_32BGRA
            config.minimumFrameInterval = .zero
            config.queueDepth = 6
            config.showsCursor = false
            config.capturesAudio = false
            config.includeChildWindows = false
            config.ignoreShadowsSingleWindow = true
            let stream = SCStream(filter: filter, configuration: config, delegate: nil)
            let queue = DispatchQueue(label: "Pensieve.window")
            try stream.addStreamOutput(receiver, type: .screen, sampleHandlerQueue: queue)
            let screen = content.displays.first { $0.frame.contains(window.frame) }
            guard let id = screen?.displayID, let mode = CGDisplayCopyDisplayMode(id) else {
                require(false, "window must fit on one display"); return
            }
            require(id == CGMainDisplayID(), "window is not on the primary display")
            require(CGDisplayIsAsleep(id) == 0, "display asleep")
            let maximum = NSScreen.screens.first {
                ($0.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? UInt32) == id
            }!.maximumFramesPerSecond
            log(["pid": pid, "nonce": nonce, "run": name, "window": window.windowID, "display": id,
                 "refresh": mode.refreshRate, "maximum": maximum,
                 "numer": receiver.timebase.numer, "denom": receiver.timebase.denom])
            try await stream.startCapture()
            try await Task.sleep(nanoseconds: 90_000_000_000)
            try await stream.stopCapture()
            require(false, "missing end marker")
        }
        require(false, "no visible application window for this PID")
    }
}
