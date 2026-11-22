use spirula_core::{CancelReason, CancelToken, ErrorCode};
use spirula_io::DeficitViewStat;

#[test]
fn latest_view_counts_signed_nonzero_rows_using_pre_optimizer_low_words() {
    let cancel = CancelToken::new();
    let visits = [0xfffe_ffff, 0x0042_0064, 0xffff_0000, 7, 400];
    let rows = [(1, 0.0), (3, -1.0), (4, -0.0), (0, 1.0), (2, f32::EPSILON)];
    assert_eq!(
        DeficitViewStat::from_raster_rows(&visits, rows, &cancel).unwrap(),
        DeficitViewStat {
            sum: 65_542.0,
            count: 3,
        }
    );
    assert_eq!(
        DeficitViewStat::from_raster_rows(&visits, [(0, 0.0), (1, -0.0)], &cancel).unwrap(),
        DeficitViewStat::default()
    );
    assert_eq!(
        DeficitViewStat::from_raster_rows(&[], [], &cancel).unwrap(),
        DeficitViewStat::default()
    );
}

#[test]
fn workgroup_integer_folds_precede_float_accumulation() {
    let cancel = CancelToken::new();
    let mut visits = [0xffff; 258];
    visits[256..].copy_from_slice(&[257, 1]);
    let rows = (0..visits.len()).map(|source_index| (source_index, 1.0));
    assert_eq!(
        DeficitViewStat::from_raster_rows(&visits, rows, &cancel).unwrap(),
        DeficitViewStat {
            sum: 16_777_218.0,
            count: 258,
        }
    );
}

#[test]
fn rejects_invalid_sources_and_nonfinite_gradients_and_observes_cancellation() {
    let cancel = CancelToken::new();
    assert_eq!(
        DeficitViewStat::from_raster_rows(&[1], [(1, 1.0)], &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );
    for opacity in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            DeficitViewStat::from_raster_rows(&[1], [(0, opacity)], &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::ValueOutOfRange
        );
    }
    let visits = [1; 513];
    let rows = (0..visits.len()).map(|source_index| {
        if source_index == 256 {
            cancel.request(CancelReason::User);
        }
        (source_index, 1.0)
    });
    assert_eq!(
        DeficitViewStat::from_raster_rows(&visits, rows, &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::Canceled
    );
    assert_eq!(
        DeficitViewStat::from_raster_rows(&[], [], &cancel)
            .unwrap_err()
            .code(),
        ErrorCode::Canceled
    );
}

#[test]
fn publication_is_due_before_positive_hundredth_steps_only_when_enabled() {
    for (step, due) in [
        (0, false),
        (1, false),
        (99, false),
        (100, true),
        (101, false),
        (199, false),
        (200, true),
        (201, false),
    ] {
        assert_eq!(DeficitViewStat::publication_due(true, step), due);
        assert!(!DeficitViewStat::publication_due(false, step));
    }
}
