//! One definition per logical field. The documentation test pins all columns.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Storage {
    Persisted,
    Reconstructible,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Scope {
    All,
    Fixed,
    Updated,
    Shuffled,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Entry {
    pub field: Field,
    pub storage: Storage,
    pub scope: Scope,
    pub layout: &'static str,
    pub writer: &'static str,
    pub reader: &'static str,
    pub rule: &'static str,
}

macro_rules! schema {
    ($($name:ident $storage:ident $scope:ident $layout:literal $write:literal $read:literal $rule:literal;)*) => {
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
        pub enum Field { $($name,)* }
        pub const FIELDS: &[Entry] = &[$(Entry {
            field: Field::$name, storage: Storage::$storage, scope: Scope::$scope,
            layout: $layout, writer: $write, reader: $read, rule: $rule,
        },)*];
    }
}

schema! {
    Version Persisted All "u32=1" "C.Manifest" "C.Contract.validate" "Fix interpretation before reading blocks";
    Engine Persisted All "UTF8 nonempty" "B.StepBoundary.bind" "C.Contract.validate" "Pin engine and optimizer revision";
    Backend Persisted All "UTF8 nonempty" "B.StepBoundary.bind" "C.Contract.validate" "Match build, adapter and driver";
    Dataset Persisted All "SHA256[32]" "C.Binding" "C.Contract.validate" "Bind ordered media, masks and calibration including holdout";
    Branch Persisted All "u64 run,asset + optional source run,step,digest" "A.Run.step_boundary / C.Binding" "C.Contract.validate" "Bind independent namespace and baked lineage";
    Split Persisted All "u64[L], unique L>0" "D.Prefetch / L.train" "B.StepBoundary.sample_at" "Order affects every epoch";
    Seed Persisted Shuffled "u64" "C.sampling.Cursor" "C.sampling.permutation" "Epoch key, paired with position";
    Cursor Persisted All "u64=completed" "D.Prefetch.next / L.train" "B.StepBoundary.sample_at" "First undelivered position, never the producer head";
    Schedule Persisted All "7xf64 positive + u32 steps" "F.FixedTrainer.schedule / L.train" "E.Schedule.rates" "Six initial rates and position end, constant for photo";
    Path Persisted All "enum Photo,Fixed,Internal,Replacement + optional split step" "B.StepBoundary.bind" "C.Contract.validate" "Lock loss, mask semantics, refinement policy and sampler";
    Degree Persisted All "u32 0..4" "R.Splats.sh_degree" "C.Contract.validate" "Require K=(degree+1)^2";
    Dtype Persisted All "enum F32" "O.checked" "C.Contract.validate" "No conversion or quantization";
    InitialCount Persisted All "u64>0" "B.StepBoundary.bind" "C.Contract.validate" "Initial topology constrains future point count";
    Bounds Persisted All "f64[2,3] finite ordered" "P.BrushViewer.photo_trainer" "P.PhotoTrainer.encode" "Initial preview envelope survives parameter updates";
    Step Persisted All "u32 1..steps" "F.FixedTrainer.advance / P.PhotoTrainer.step" "E.Schedule.rates" "Completed updates after all scheduled operations";
    Generation Persisted All "u64 topology,data" "S.AssetPoints" "C.Contract.validate" "Detect stale rows and event progress";
    Ids Persisted All "u64[N] unique in issued range" "S.AssetPoints.point_at" "C.Contract.validate" "Row order binds every tensor and moment";
    LastIssued Persisted All "u64 >= max ID" "S.AssetPoints.last_issued" "C.Contract.validate" "Prevent reuse after retirement";
    Transform Persisted All "f32[N,10]" "O.Adam.update" "P.BrushViewer.photo_trainer" "Raw XYZ, WXYZ, log-scale XYZ";
    Sh Persisted All "f32[N,K,3]" "O.Adam.update" "P.BrushViewer.photo_trainer" "DC first, RGB inner";
    Opacity Persisted All "f32[N]" "O.Adam.update" "P.BrushViewer.photo_trainer" "Raw logits before sigmoid";
    MeanTransform Persisted Updated "f32[N,10]" "O.Moments.advance" "O.Moments.apply" "Signed transform history";
    MeanSh Persisted Updated "f32[N,K,3]" "O.Moments.advance" "O.Moments.apply" "Signed color history";
    MeanOpacity Persisted Updated "f32[N]" "O.Moments.advance" "O.Moments.apply" "Signed logit history";
    VarianceTransform Persisted Updated "f32[N,10]>=0" "O.Moments.advance" "O.Moments.apply" "Transform square history";
    VarianceSh Persisted Updated "f32[N,1,1]>=0" "O.Moments.advance" "O.Moments.apply" "Raster backward reduced square, broadcast over K and RGB";
    VarianceOpacity Persisted Updated "f32[N]>=0" "O.Moments.advance" "O.Moments.apply" "Logit square history";
    Weight Persisted Fixed "f32[N]>=0" "F.FixedTrainer.advance" "F.BrushViewer.restore_fixed" "Max refinement gradient since reset";
    Visibility Persisted Fixed "f32[N]>=0" "F.FixedTrainer.advance" "F.BrushViewer.restore_fixed" "Sum of observations since reset";
    Radius Persisted Fixed "f32[N]>=0" "F.FixedTrainer.advance" "F.BrushViewer.restore_fixed" "Max screen extent since reset";
    AdamCount Persisted Updated "u32=Step" "O.Adam.update" "B.StepBoundary.consistent" "Check independent update count for all three groups including reset rows";
    SplitParent Persisted All "Option<u64>" "B.split.advance" "C.Contract.validate" "Actual parent ID after split only, verify zeroed parent and child lanes";
    Rates Reconstructible All "f64[6]" "E.Schedule.rates" "O.Adam.update" "Use Step-1 for last update, Step for next unless finished";
    ScheduleProgress Reconstructible All "u32" "F.FixedTrainer.advance / P.PhotoTrainer.step" "E.Schedule.rates" "Exactly Step, no pending configuration";
    NextEvent Reconstructible All "optional u32" "C.Contract.split_step" "B.StepBoundary.advance" "Split only if configured trigger exceeds Step";
    EpochOrder Reconstructible All "u64[L]" "C.sampling.permutation / L.train" "B.StepBoundary.sample_at" "Shuffle Split from scratch with Seed and Cursor/L, identity for photo";
    ShuffleState Reconstructible Shuffled "u64 state,offset" "C.sampling.permutation" "D.produce" "Recompute epoch, L-1 SplitMix draws, next index Cursor%L";
    Prefetch Reconstructible Shuffled "logical RGBA8[H,W,4] sequence" "D.produce" "D.Prefetch.next" "Discard unread work and decode immutable views from Cursor";
    Camera Reconstructible All "per-view f32 pose,FOV,center" "I.View.camera" "K.RenderCamera.try_from" "Rebuild from bound intrinsics, pose and clipping with pinned conversion";
    Filter Reconstructible All "Option<f32[N]>" "P.BrushViewer.photo_trainer" "R.bwd.render_splats" "Default render mode, absent floor only, reject active filter";
}

impl Entry {
    pub fn required(self, path: super::Path) -> bool {
        self.storage == Storage::Persisted
            && match self.scope {
                Scope::All | Scope::Updated => true,
                Scope::Fixed | Scope::Shuffled => path != super::Path::Photo,
            }
    }
}

pub fn check_table(entries: &[Entry]) -> bool {
    entries.len() == 40
        && entries.len() == FIELDS.len()
        && entries
            .iter()
            .filter(|e| e.storage == Storage::Persisted)
            .count()
            == 32
        && entries
            .iter()
            .map(|entry| entry.field)
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            == entries.len()
        && entries == FIELDS
        && entries.iter().all(|e| {
            [e.layout, e.writer, e.reader, e.rule]
                .iter()
                .all(|s| !s.trim().is_empty())
        })
}

#[cfg(test)]
#[test]
fn frozen_document() {
    let doc = include_str!("../../../../docs/checkpoint-state-contract.md");
    let rows = doc
        .lines()
        .filter(|s| s.starts_with("| `"))
        .collect::<Vec<_>>();
    assert!(check_table(FIELDS));
    assert_eq!(rows.len(), FIELDS.len());
    for (entry, row) in FIELDS.iter().zip(rows) {
        assert_eq!(
            row,
            format!(
                "| `{:?}` | {:?} | {:?} | {} | {} | {} | {} |",
                entry.field,
                entry.storage,
                entry.scope,
                entry.layout,
                entry.writer,
                entry.reader,
                entry.rule
            )
        );
    }
}
