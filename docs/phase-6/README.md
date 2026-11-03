# Phase 6 documentation

| Feature | Document | Status |
|---|---|---|
| P6-F07 Slint / wgpu display-path validation | [presentation-path.md](presentation-path.md) | 已完成 |
| S21 先行：opt-in native owner session bridge | [native-owner-session-bridge.md](native-owner-session-bridge.md) | 进行中（不关闭 P6-F01） |
| S21 先行：formal native owner CommandPayload/session | [native-owner-session-cmd.md](native-owner-session-cmd.md) | 进行中（不关闭 P6-F01） |
| S21 先行：opt-in `train-native-owner` CLI | [native-owner-cli-adapter.md](native-owner-cli-adapter.md) | 进行中（不关闭 P6-F02） |
| S21/S22 先行：native owner Slint presentation | [native-owner-ui-bridge.md](native-owner-ui-bridge.md) | 进行中（不关闭 P6-F01/P6-F03） |
| S21/S22 先行：native owner UI session view-model | [native-owner-ui-session-model.md](native-owner-ui-session-model.md) | 进行中（不关闭 P6-F01/P6-F03） |
| S21/S22 先行：native owner session integrity | [native-owner-session-integrity.md](native-owner-session-integrity.md) | 进行中（不关闭 P6-F01） |
| P6-F01..F06 | (not started) | 未开始 |

P6-F07 tip `82adae0eebbb1f1a0f20ddfec1d7dd824ae7006c` closed the early
readback→Slint presentation spike (measured copy bytes / host latency; CUA
window draw). P6-F03 navigation / full shell remains **未开始**. Phase 2 exit
stays open (surface present unverified; owned by **P2-F08**, 未开始).
Preview is already wired through P4-F06. An opt-in application bridge can run
bounded `NativeModelOwnerStep` iterations
([native-owner-session-bridge.md](native-owner-session-bridge.md)), and a
narrow `NativeOwnerStart`/`NativeOwnerStop` CommandPayload path admits that
run through the existing session mailbox
([native-owner-session-cmd.md](native-owner-session-cmd.md)), with a
session-backed Slint view-model
([native-owner-ui-session-model.md](native-owner-ui-session-model.md)); none
of these replace the historical worker or close P6-F01 shared session
training. Plan current work remains **P5-F02**.

The [session integrity repair](native-owner-session-integrity.md) preserves
run ownership through drop-NEW notifications and repeated starts, retains stop
intent before preparation, and drains workers before session completion.
Required-GPU workspace verify passed 8/8 (270.8s, 2026-11-03); P5-F02 remains current.
