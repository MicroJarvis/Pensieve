//! Opt-in, lossless diagnostics for small local synthetic runs. Keep PCTX
//! intact so readers can verify its checksum and compare every tagged field.
use super::*;

pub(super) fn state(gate: &StepBoundary<'_>, bytes: &[u8], out: &mut Value) {
    out["pctx"] = json!(bytes);
    out["event"] = Value::Null;
    #[cfg(not(feature = "internal-training"))]
    let _ = gate;
    #[cfg(feature = "internal-training")]
    if let Some(trace) = gate.refinement() {
        let event = trace.event();
        let rows: Vec<_> = event
            .rows
            .iter()
            .map(|r| {
                json!({
                    "role":format!("{:?}", r.role), "from":[r.source.row as u64,r.source.id],
                    "to":[r.target.row as u64,r.target.id]
                })
            })
            .collect();
        out["event"] = json!({
            "step":gate.contract().split_step,
            "before":trace.before().ids, "after":trace.after().ids,
            "versions":[[event.before.topology,event.before.data],[event.after.topology,event.after.data]],
            "issued":[trace.before().last_issued, trace.after().last_issued],
            "deleted":event.deleted.iter().map(|d| d.source.id).collect::<Vec<_>>(),
            "splits":event.splits.iter().map(|s| [s.parent.id,s.child.id]).collect::<Vec<_>>(),
            "order":event.order,"moved":event.order.iter().enumerate().filter(|(i,x)| i != *x).count(),
            "rows":rows,"old_to_new":event.old_to_new
        });
    }
}
