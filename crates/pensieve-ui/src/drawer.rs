//! Only one drawer body exists, even while changing tabs in focus mode.
use crate::icons::Icon;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Drawer {
    Timeline,
    Histogram,
    #[default]
    Tasks,
}

impl Drawer {
    pub const TABS: [(Self, Icon, &'static str); 3] = [
        (Self::Timeline, Icon::Timeline, "Timeline"),
        (Self::Histogram, Icon::Histogram, "Histogram"),
        (Self::Tasks, Icon::Tasks, "Tasks"),
    ];
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Tray {
    pub tab: Drawer,
    pub open: bool,
    pub height: Option<f32>,
}

impl Tray {
    pub fn toggle(&mut self, tab: Drawer) {
        self.open = self.tab != tab || !self.open;
        self.tab = tab;
    }

    pub fn limits(height: f32) -> std::ops::RangeInclusive<f32> {
        let max = (height * 0.42).min(320.).floor();
        130.0_f32.min(max)..=max
    }
}
