//! The command vocabulary is shared by keyboard, menus, help and replay.
//! Stable IDs are also localization keys. The caller executes returned intents
//! against the current document, never a target captured at registration time.
use egui::{Key, Modifiers};
mod catalog;
pub use catalog::{COMMANDS, Command};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Category {
    View,
    Camera,
    Selection,
    Diagnostics,
    Editing,
    Drawer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    Mac,
    Other,
}

impl Platform {
    pub const NATIVE: Self = if cfg!(target_os = "macos") {
        Self::Mac
    } else {
        Self::Other
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shortcut {
    pub key: Key,
    pub primary: bool,
    pub shift: bool,
    pub numpad: bool,
}

impl Shortcut {
    pub const fn bare(key: Key) -> Self {
        Self {
            key,
            primary: false,
            shift: false,
            numpad: false,
        }
    }

    pub fn from_event(platform: Platform, key: Key, m: Modifiers, numpad: bool) -> Option<Self> {
        if m.alt
            || match platform {
                Platform::Mac => m.ctrl,
                Platform::Other => m.mac_cmd,
            }
        {
            return None;
        }
        let primary = m.command
            || match platform {
                Platform::Mac => m.mac_cmd,
                Platform::Other => m.ctrl,
            };
        Some(
            Self {
                key,
                primary,
                shift: m.shift,
                numpad,
            }
            .canonical(),
        )
    }

    fn canonical(self) -> Self {
        if self.key == Key::Questionmark {
            Self {
                key: Key::Slash,
                shift: true,
                ..self
            }
        } else {
            self
        }
    }

    fn occurs_in(self, shortcuts: &[Self]) -> bool {
        shortcuts
            .iter()
            .any(|other| self.canonical() == other.canonical())
    }

    pub fn label(self, platform: Platform) -> String {
        let mut s = String::new();
        if self.primary {
            s.push_str(if platform == Platform::Mac {
                "⌘"
            } else {
                "Ctrl+"
            });
        }
        if self.shift {
            s.push_str(if platform == Platform::Mac {
                "⇧"
            } else {
                "Shift+"
            });
        }
        if self.numpad {
            s.push_str("Numpad ");
        }
        s.push_str(self.key.symbol_or_name());
        s
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    #[default]
    Inspect,
    Clean,
    Edit,
    Train,
    Animate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Focus {
    #[default]
    Viewport,
    Tree,
    Keyframes,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Gaussians,
    TreeNodes,
    Keyframes,
    Card,
}

#[derive(Debug, Clone, Default)]
pub struct Context {
    pub mode: Mode,
    pub focus: Focus,
    pub fly: bool,
    pub brush: bool,
    pub timeline: bool,
    pub project: bool,
    pub assets: bool,
    pub model: bool,
    pub editable_target: bool,
    pub read_only: bool,
    pub busy: bool,
    pub selected_points: usize,
    pub isolated: bool,
    /// Let the active ClickViewport consume Escape for a transient world or
    /// eyedropper gesture before the global clear-selection command runs.
    pub selection_escape_passthrough: bool,
    pub point_set: Option<PointSet>,
    pub selected_nodes: usize,
    pub selected_frames: usize,
    /// Names of competing targets, if the current focus cannot disambiguate.
    pub ambiguous: Option<String>,
    pub can_undo: bool,
    pub can_redo: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    Global,
    Orbit,
    InspectOrClean,
    NonEdit,
    Edit,
    Brush,
    Fly,
    Tree,
    Timeline,
}

impl Scope {
    pub fn matches(self, c: &Context) -> bool {
        use Mode::*;
        match self {
            Self::Global => true,
            Self::Fly => c.fly,
            Self::Orbit => !c.fly,
            Self::InspectOrClean => !c.fly && matches!(c.mode, Inspect | Clean),
            Self::NonEdit => !c.fly && c.mode != Edit,
            Self::Edit => !c.fly && c.mode == Edit,
            Self::Brush => !c.fly && c.mode == Clean && c.brush,
            Self::Tree => c.focus == Focus::Tree,
            Self::Timeline => c.mode == Animate || c.timeline,
        }
    }

    // Enumerate the finite scope axes, independent of temporary availability.
    fn overlaps(self, other: Self) -> bool {
        use Mode::*;
        [Inspect, Clean, Edit, Train, Animate]
            .into_iter()
            .any(|mode| {
                [false, true].into_iter().any(|fly| {
                    let c = Context {
                        mode,
                        fly,
                        focus: Focus::Tree,
                        timeline: true,
                        brush: true,
                        ..Default::default()
                    };
                    self.matches(&c) && other.matches(&c)
                })
            })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Descriptor {
    pub command: Command,
    pub id: &'static str,
    pub title: &'static str,
    pub category: Category,
    pub scope: Scope,
    pub shortcuts: &'static [Shortcut],
}

/// Frozen denominator for a destructive all-points confirmation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PointSet {
    pub version: pensieve_scene::PointVersion,
    pub total: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Intent {
    pub command: Command,
    pub target: Option<Target>,
    pub confirm_all: Option<PointSet>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Disabled {
    OutsideScope,
    NoProject,
    EmptyScene,
    NoModel,
    NoVisibleTarget,
    NoSelection,
    ReadOnly,
    Busy,
    NoHistory,
    StaleSelection,
    Ambiguous(String),
}

impl Descriptor {
    /// Resolve once. A disabled result consumes its binding too.
    pub fn resolve(&self, c: &Context) -> Result<Intent, Disabled> {
        use Command::*;
        use Disabled::*;
        if !self.scope.matches(c) {
            return Err(OutsideScope);
        }
        let target = match self.command {
            Delete | DeleteCard | Hide | Isolate => {
                if self.command == DeleteCard {
                    Some(Target::Card)
                } else {
                    if let Some(names) = &c.ambiguous {
                        return Err(Ambiguous(names.clone()));
                    }
                    if self.command == Delete && c.focus == Focus::Keyframes {
                        if c.selected_frames == 0 {
                            return Err(NoSelection);
                        }
                        Some(Target::Keyframes)
                    } else if c.selected_points > 0 || (self.command == Isolate && c.isolated) {
                        Some(Target::Gaussians)
                    } else if self.command == Delete
                        && c.focus == Focus::Tree
                        && c.selected_nodes > 0
                    {
                        Some(Target::TreeNodes)
                    } else if self.command == Delete && c.mode == Mode::Edit {
                        Some(Target::Gaussians)
                    } else {
                        return Err(NoSelection);
                    }
                }
            }
            _ => None,
        };
        match self.command {
            Save | SaveAs if !c.project => return Err(NoProject),
            Inspect | Zen | Histogram | Timeline | Fit | Home | Grid | Overlays | Centers
            | Xray | Projection | FlyMode | Forward | Back | Left | Right | Up | Down
                if !(c.assets || c.model) =>
            {
                return Err(EmptyScene);
            }
            Clean | Edit | Animate | Export | Translate | Rotate | Scale | Pick | Rectangle
            | Lasso | Brush | Sphere | Box | Color | Opacity | Outlier | Smaller | Larger
            | Wipe | Invert | Play | InsertFrame | Previous | Next
                if !c.model =>
            {
                return Err(NoModel);
            }
            Edit | Translate | Rotate | Scale if !c.editable_target => return Err(NoVisibleTarget),
            Visibility | Rename if c.selected_nodes == 0 => return Err(NoSelection),
            Invert if c.selected_points == 0 && c.mode != Mode::Clean => return Err(NoSelection),
            Undo if !c.can_undo => return Err(NoHistory),
            Redo if !c.can_redo => return Err(NoHistory),
            _ => {}
        }
        if matches!(
            self.command,
            Save | Undo | Redo | Delete | DeleteCard | Hide | Rename | InsertFrame
        ) {
            if c.read_only {
                return Err(ReadOnly);
            }
            if c.busy {
                return Err(Busy);
            }
        }
        if c.busy && self.command == SaveAs {
            return Err(Busy);
        }
        let mut confirm_all = None;
        if self.command == Delete
            && target == Some(Target::Gaussians)
            && let Some(set) = c.point_set
        {
            if c.selected_points > set.total {
                return Err(StaleSelection);
            }
            if c.selected_points > 0 && c.selected_points == set.total {
                confirm_all = Some(set);
            }
        }
        Ok(Intent {
            command: self.command,
            target,
            confirm_all,
        })
    }

    /// A confirmation may never silently turn into a different delete intent.
    pub fn confirm_delete_all(
        &self,
        frozen: PointSet,
        current: &Context,
    ) -> Result<Intent, Disabled> {
        let intent = self.resolve(current)?;
        if intent.confirm_all != Some(frozen) {
            return Err(Disabled::StaleSelection);
        }
        Ok(intent)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Conflict {
    Identity(&'static str),
    Binding(Shortcut, &'static str, &'static str),
}

#[derive(Debug)]
pub struct Registry<'a>(&'a [Descriptor]);

impl<'a> Registry<'a> {
    pub fn new(entries: &'a [Descriptor]) -> Result<Self, Conflict> {
        for (i, entry) in entries.iter().enumerate() {
            for other in &entries[..i] {
                if entry.id == other.id || entry.command == other.command {
                    return Err(Conflict::Identity(entry.id));
                }
                if entry.scope.overlaps(other.scope) {
                    for &key in entry.shortcuts {
                        if key.occurs_in(other.shortcuts) {
                            return Err(Conflict::Binding(key, other.id, entry.id));
                        }
                    }
                }
            }
            for (j, &key) in entry.shortcuts.iter().enumerate() {
                if key.occurs_in(&entry.shortcuts[..j]) {
                    return Err(Conflict::Binding(key, entry.id, entry.id));
                }
            }
        }
        Ok(Self(entries))
    }

    pub fn entries(&self) -> &'a [Descriptor] {
        self.0
    }

    pub fn by_id(&self, id: &str) -> Option<&'a Descriptor> {
        self.0.iter().find(|e| e.id == id)
    }

    pub fn lookup(&self, shortcut: Shortcut, c: &Context) -> Option<&'a Descriptor> {
        self.0
            .iter()
            .find(|e| e.scope.matches(c) && shortcut.occurs_in(e.shortcuts))
    }
}
