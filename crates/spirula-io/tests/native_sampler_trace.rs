use spirula_core::{CancelReason, CancelToken};
use spirula_io::{
    BoundedSamplerTraceSink, CompletionPolicy, SamplerScheduleAdmit, SamplerState,
    SamplerTraceBoundary, SamplerTraceEvent, replay_sampler_trace, validate_sampler_trace,
};

fn admit(policy: CompletionPolicy, batch: usize) -> SamplerScheduleAdmit {
    SamplerScheduleAdmit {
        completion: policy,
        train_batch_size: batch,
        divisor: 1,
        deficit_sampling: false,
        has_resolution_stages: false,
    }
}

fn sink() -> BoundedSamplerTraceSink {
    BoundedSamplerTraceSink::try_new(64, 1 << 20).unwrap()
}

#[test]
fn golden_cpu_issue_ordered_commit_advances_once() {
    let cancel = CancelToken::new();
    let mut sampler = SamplerState::new(7, &[10, 20, 30, 40]).unwrap();
    let initial = sampler.clone();
    let mut boundary = SamplerTraceBoundary::new(admit(CompletionPolicy::IssueOrdered, 2)).unwrap();
    let mut sink = sink();
    let issued = boundary.issue(&sampler, &mut sink, &cancel).unwrap();
    assert_eq!(issued, sampler.frame_indices[0..2]);
    for &id in &issued {
        boundary.complete(id, &mut sink, &cancel).unwrap();
        boundary.consume(id, &mut sink, &cancel).unwrap();
    }
    let before_cursor = sampler.cursor;
    let step = boundary
        .commit_success(&mut sampler, &mut sink, &cancel)
        .unwrap();
    assert_eq!(step, 1);
    assert_eq!(sampler.cursor, before_cursor + 2);
    assert_eq!(boundary.committed_step(), 1);
    let events = sink.to_vec();
    validate_sampler_trace(&events, CompletionPolicy::IssueOrdered).unwrap();
    let (replayed, committed) = replay_sampler_trace(
        &initial,
        &events,
        CompletionPolicy::IssueOrdered,
        64,
        1 << 20,
        &cancel,
    )
    .unwrap();
    assert_eq!(replayed.cursor, sampler.cursor);
    assert_eq!(committed, 1);
}

#[test]
fn disk_ready_queue_allows_out_of_order_completion() {
    let cancel = CancelToken::new();
    let mut sampler = SamplerState::new(3, &[1, 2, 3, 4]).unwrap();
    let mut boundary =
        SamplerTraceBoundary::new(admit(CompletionPolicy::DiskReadyQueue, 2)).unwrap();
    let mut sink = sink();
    let issued = boundary.issue(&sampler, &mut sink, &cancel).unwrap();
    // Complete second frame first (DISK ready-queue semantics).
    boundary.complete(issued[1], &mut sink, &cancel).unwrap();
    boundary.complete(issued[0], &mut sink, &cancel).unwrap();
    // Consume must follow completion order: [1] then [0].
    boundary.consume(issued[1], &mut sink, &cancel).unwrap();
    boundary.consume(issued[0], &mut sink, &cancel).unwrap();
    boundary
        .commit_success(&mut sampler, &mut sink, &cancel)
        .unwrap();
    let events = sink.to_vec();
    validate_sampler_trace(&events, CompletionPolicy::DiskReadyQueue).unwrap();
    // Same OOO completion is illegal under issue-ordered policy labeling.
    assert!(validate_sampler_trace(&events, CompletionPolicy::IssueOrdered).is_err());
}

#[test]
fn cancel_before_commit_does_not_advance_cursor_or_step() {
    let cancel = CancelToken::new();
    let sampler = SamplerState::new(1, &[5, 6, 7]).unwrap();
    let cursor = sampler.cursor;
    let mut boundary = SamplerTraceBoundary::new(admit(CompletionPolicy::IssueOrdered, 1)).unwrap();
    let mut sink = sink();
    let issued = boundary.issue(&sampler, &mut sink, &cancel).unwrap();
    boundary.complete(issued[0], &mut sink, &cancel).unwrap();
    boundary.consume(issued[0], &mut sink, &cancel).unwrap();
    boundary.abort("user cancel", &mut sink).unwrap();
    assert_eq!(sampler.cursor, cursor);
    assert_eq!(boundary.committed_step(), 0);
    // After abort, a new issue can proceed on the same sampler boundary.
    let again = boundary.issue(&sampler, &mut sink, &cancel).unwrap();
    assert_eq!(again, issued);
}

#[test]
fn retry_after_failure_then_commit_once() {
    let cancel = CancelToken::new();
    let mut sampler = SamplerState::new(9, &[8, 9]).unwrap();
    let mut boundary = SamplerTraceBoundary::new(admit(CompletionPolicy::IssueOrdered, 1)).unwrap();
    let mut sink = sink();
    let first = boundary.issue(&sampler, &mut sink, &cancel).unwrap();
    boundary.abort("decode failed", &mut sink).unwrap();
    assert_eq!(boundary.committed_step(), 0);
    assert_eq!(sampler.cursor, 0);
    let second = boundary.issue(&sampler, &mut sink, &cancel).unwrap();
    assert_eq!(second, first);
    boundary.complete(second[0], &mut sink, &cancel).unwrap();
    boundary.consume(second[0], &mut sink, &cancel).unwrap();
    assert_eq!(
        boundary
            .commit_success(&mut sampler, &mut sink, &cancel)
            .unwrap(),
        1
    );
    assert_eq!(sampler.cursor, 1);
}

#[test]
fn malformed_trace_and_duplicate_commit_rejected() {
    let cancel = CancelToken::new();
    let mut sampler = SamplerState::new(2, &[0, 1, 2]).unwrap();
    let mut boundary = SamplerTraceBoundary::new(admit(CompletionPolicy::IssueOrdered, 1)).unwrap();
    let mut sink = sink();
    assert!(
        SamplerScheduleAdmit {
            deficit_sampling: true,
            ..admit(CompletionPolicy::IssueOrdered, 1)
        }
        .validate()
        .is_err()
    );
    assert!(
        SamplerScheduleAdmit {
            has_resolution_stages: true,
            ..admit(CompletionPolicy::IssueOrdered, 1)
        }
        .validate()
        .is_err()
    );
    assert!(
        SamplerScheduleAdmit {
            divisor: 0,
            ..admit(CompletionPolicy::IssueOrdered, 1)
        }
        .validate()
        .is_err()
    );
    let issued = boundary.issue(&sampler, &mut sink, &cancel).unwrap();
    assert!(boundary.complete(99, &mut sink, &cancel).is_err());
    boundary.complete(issued[0], &mut sink, &cancel).unwrap();
    assert!(boundary.complete(issued[0], &mut sink, &cancel).is_err());
    boundary.consume(issued[0], &mut sink, &cancel).unwrap();
    boundary
        .commit_success(&mut sampler, &mut sink, &cancel)
        .unwrap();
    assert!(
        boundary
            .commit_success(&mut sampler, &mut sink, &cancel)
            .is_err()
    );
    let bad = vec![SamplerTraceEvent::CommittedSuccess {
        logical_step: 0,
        epoch: 0,
        cursor_after: 1,
        frame_ids: vec![0],
    }];
    assert!(validate_sampler_trace(&bad, CompletionPolicy::IssueOrdered).is_err());
}

#[test]
fn bounded_sink_drops_oldest_and_accounts_bytes() {
    let mut sink = BoundedSamplerTraceSink::try_new(2, 1 << 20).unwrap();
    sink.push(SamplerTraceEvent::Aborted {
        logical_step: 0,
        reason: "a".into(),
    })
    .unwrap();
    sink.push(SamplerTraceEvent::Aborted {
        logical_step: 1,
        reason: "b".into(),
    })
    .unwrap();
    sink.push(SamplerTraceEvent::Aborted {
        logical_step: 2,
        reason: "c".into(),
    })
    .unwrap();
    assert_eq!(sink.len(), 2);
    assert_eq!(sink.dropped(), 1);
    assert!(sink.retained_host_bytes() <= 1 << 20);
    assert!(BoundedSamplerTraceSink::try_new(0, 1 << 20).is_err());
    assert!(BoundedSamplerTraceSink::try_new(4, 64).is_err());
}

#[test]
fn cancel_token_blocks_issue() {
    let stop = CancelToken::new();
    stop.request(CancelReason::User);
    let sampler = SamplerState::new(1, &[0, 1]).unwrap();
    let mut boundary = SamplerTraceBoundary::new(admit(CompletionPolicy::IssueOrdered, 1)).unwrap();
    let mut sink = sink();
    assert!(boundary.issue(&sampler, &mut sink, &stop).is_err());
    assert_eq!(boundary.committed_step(), 0);
}

#[test]
fn fixture_provenance_schema_present() {
    let raw = include_str!("../../../fixtures/train-optim/native-sampler-trace.json");
    let v: serde_json::Value = serde_json::from_str(raw).unwrap();
    assert_eq!(v["schema"], "spirula.native_sampler_trace.v1");
    assert_eq!(
        v["provenance"]["reference_commit"],
        "9a24f09927944a795e7ba1bd8243a625bf419479"
    );
    assert!(
        v["provenance"]["verified_archived_source_files"]
            .as_u64()
            .unwrap()
            >= 1837
    );
    let cases = v["cases"].as_array().unwrap();
    assert!(cases.len() >= 2);
    for case in cases {
        let policy = match case["completion_policy"].as_str().unwrap() {
            "issue_ordered" => CompletionPolicy::IssueOrdered,
            "disk_ready_queue" => CompletionPolicy::DiskReadyQueue,
            other => panic!("unknown policy {other}"),
        };
        let events: Vec<SamplerTraceEvent> = case["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(parse_event)
            .collect();
        validate_sampler_trace(&events, policy).unwrap();
    }
}

fn parse_event(v: &serde_json::Value) -> SamplerTraceEvent {
    match v["kind"].as_str().unwrap() {
        "issued" => SamplerTraceEvent::Issued {
            logical_step: v["logical_step"].as_u64().unwrap(),
            epoch: v["epoch"].as_u64().unwrap(),
            cursor_before: v["cursor_before"].as_u64().unwrap() as usize,
            frame_ids: v["frame_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect(),
            slot: v["slot"].as_u64().unwrap() as u32,
            divisor: v["divisor"].as_i64().unwrap() as i32,
        },
        "completed" => SamplerTraceEvent::Completed {
            logical_step: v["logical_step"].as_u64().unwrap(),
            frame_id: v["frame_id"].as_u64().unwrap() as usize,
            completion_seq: v["completion_seq"].as_u64().unwrap(),
        },
        "consumed" => SamplerTraceEvent::Consumed {
            logical_step: v["logical_step"].as_u64().unwrap(),
            frame_id: v["frame_id"].as_u64().unwrap() as usize,
            consume_seq: v["consume_seq"].as_u64().unwrap(),
        },
        "committed_success" => SamplerTraceEvent::CommittedSuccess {
            logical_step: v["logical_step"].as_u64().unwrap(),
            epoch: v["epoch"].as_u64().unwrap(),
            cursor_after: v["cursor_after"].as_u64().unwrap() as usize,
            frame_ids: v["frame_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect(),
        },
        "aborted" => SamplerTraceEvent::Aborted {
            logical_step: v["logical_step"].as_u64().unwrap(),
            reason: v["reason"].as_str().unwrap().to_string(),
        },
        other => panic!("unknown kind {other}"),
    }
}
