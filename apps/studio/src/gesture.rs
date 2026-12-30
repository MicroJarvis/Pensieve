//! Gesture transaction plumbing for controls that preview continuously.
//!
//! This layer owns cancellation semantics and the one-publication rule. It is
//! deliberately independent from the document and undo implementations, so a
//! widget can be exercised in a headless egui context.

use eframe::egui::{Key, Modifiers, Ui};
use pensieve_ui::numeric::PreviewTransaction;

pub use pensieve_ui::numeric::{Axis, NumericOptions, NumericResponse};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GestureOutcome {
    Active,
    Previewed,
    Committed,
    Canceled,
}

/// A preview transaction with explicit pointer and keyboard cancellation.
#[derive(Clone, Debug, PartialEq)]
pub struct GestureTransaction<T> {
    transaction: PreviewTransaction<T>,
    preview_count: u64,
    commit_count: u64,
    cancel_count: u64,
}

impl<T: Clone + PartialEq> GestureTransaction<T> {
    pub fn begin(value: T) -> Self {
        Self {
            transaction: PreviewTransaction::begin(value),
            preview_count: 0,
            commit_count: 0,
            cancel_count: 0,
        }
    }

    pub fn preview(&mut self, value: T) -> bool {
        if !self.is_active() {
            return false;
        }
        let changed = self.transaction.preview(value);
        self.preview_count = self.preview_count.saturating_add(1);
        changed
    }

    pub fn commit(&mut self) -> Option<T> {
        let result = self.transaction.commit();
        if result.is_some() {
            self.commit_count = self.commit_count.saturating_add(1);
        }
        result
    }

    pub fn cancel(&mut self) -> T {
        if !self.is_active() {
            return self.transaction.value().clone();
        }
        self.cancel_count = self.cancel_count.saturating_add(1);
        self.transaction.cancel()
    }

    /// Commit through a sink exactly once. The sink is never called for an
    /// unchanged gesture or after cancellation.
    pub fn commit_once(&mut self, publish: impl FnOnce(&T)) -> bool {
        let Some(value) = self.commit() else {
            return false;
        };
        publish(&value);
        true
    }

    pub fn value(&self) -> &T {
        self.transaction.value()
    }

    pub fn original(&self) -> &T {
        self.transaction.original()
    }

    pub fn is_active(&self) -> bool {
        self.transaction.is_active()
    }

    pub fn is_changed(&self) -> bool {
        self.transaction.is_changed()
    }

    pub fn preview_count(&self) -> u64 {
        self.preview_count
    }

    pub fn commit_count(&self) -> u64 {
        self.commit_count
    }

    pub fn cancel_count(&self) -> u64 {
        self.cancel_count
    }

    /// Handle the two cancellation gestures in the same frame as the input.
    /// Escape is consumed so navigation and modal handlers cannot also act on
    /// it. Right-click is treated as a cancel even if the gesture started in a
    /// different widget.
    pub fn handle_cancel(&mut self, ui: &Ui) -> bool {
        if !self.is_active() {
            return false;
        }
        let escape = ui.input_mut(|input| input.consume_key(Modifiers::NONE, Key::Escape));
        let secondary = ui.input(|input| input.pointer.secondary_pressed());
        if escape || secondary {
            self.cancel();
            true
        } else {
            false
        }
    }

    pub fn outcome_after_preview(&self, changed: bool) -> GestureOutcome {
        if !self.is_active() {
            if self.cancel_count > 0 {
                GestureOutcome::Canceled
            } else if self.commit_count > 0 {
                GestureOutcome::Committed
            } else {
                GestureOutcome::Active
            }
        } else if changed {
            GestureOutcome::Previewed
        } else {
            GestureOutcome::Active
        }
    }
}

/// Stable scale guard shared by gesture callers that apply multiplicative
/// transforms before sending a value to the document.
pub fn safe_scale(scale: f64) -> f64 {
    pensieve_ui::numeric::safe_scale(scale)
}

/// A helper for callers that want one transaction around an XYZ widget.
pub fn xyz_preview(
    ui: &mut Ui,
    id: impl std::hash::Hash + std::fmt::Debug,
    transaction: &mut GestureTransaction<[f64; 3]>,
    defaults: [f64; 3],
    options: NumericOptions,
) -> (NumericResponse, GestureOutcome) {
    let mut values = *transaction.value();
    let response = pensieve_ui::numeric::xyz(ui, id, &mut values, defaults, options);
    if response.canceled || transaction.handle_cancel(ui) {
        transaction.cancel();
        return (response, GestureOutcome::Canceled);
    }
    let changed = response.changed && transaction.preview(values);
    if response.committed {
        transaction.commit();
        return (response, GestureOutcome::Committed);
    }
    (response, transaction.outcome_after_preview(changed))
}
