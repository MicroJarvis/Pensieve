use super::{Category, Descriptor, Scope, Shortcut};
use egui::Key::{self, *};

const fn primary(key: Key) -> Shortcut {
    Shortcut {
        primary: true,
        ..Shortcut::bare(key)
    }
}
const fn shift(key: Key) -> Shortcut {
    Shortcut {
        shift: true,
        ..Shortcut::bare(key)
    }
}
const fn bare(key: Key) -> Shortcut {
    Shortcut::bare(key)
}

macro_rules! commands {
    ($($name:ident, $id:literal, $title:literal, $category:ident, $scope:ident, [$($key:expr),*];)*) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Command { $($name,)* }
        pub const COMMANDS: &[Descriptor] = &[$(Descriptor {
            command: Command::$name, id: $id, title: $title,
            category: Category::$category, scope: Scope::$scope, shortcuts: &[$($key),*],
        },)*];
    };
}

commands! {
    Palette, "view.palette", "Command palette", View, Global, [primary(K)];
    Help, "view.shortcuts", "Keyboard shortcuts", View, Global, [shift(Slash)];
    Zen, "view.zen", "Focus mode", View, Global, [bare(Tab)];
    Inspect, "mode.inspect", "Inspect", View, Global, [bare(Num1)];
    Clean, "mode.clean", "Clean", View, Global, [bare(Num2)];
    Edit, "mode.edit", "Edit", View, Global, [bare(Num3)];
    Train, "mode.train", "Train", View, Global, [bare(Num4)];
    Animate, "mode.animate", "Animate", View, Global, [bare(Num5)];
    Escape, "view.escape", "Cancel top interaction", View, Global, [bare(Escape)];
    Visibility, "tree.visibility", "Toggle visibility", View, Tree, [bare(V)];
    Fit, "camera.focus", "Focus", Camera, Global, [bare(F)];
    Home, "camera.reset", "Reset camera", Camera, Global, [bare(Home)];
    Projection, "camera.projection", "Toggle projection", Camera, Global, [Shortcut { numpad: true, ..bare(Num5) }];
    FlyMode, "camera.fly", "Toggle Fly", Camera, Global, [];
    Forward, "fly.forward", "Fly forward", Camera, Fly, [bare(W), shift(W)];
    Back, "fly.back", "Fly backward", Camera, Fly, [bare(S), shift(S)];
    Left, "fly.left", "Fly left", Camera, Fly, [bare(A), shift(A)];
    Right, "fly.right", "Fly right", Camera, Fly, [bare(D), shift(D)];
    Up, "fly.up", "Fly up", Camera, Fly, [bare(E), shift(E)];
    Down, "fly.down", "Fly down", Camera, Fly, [bare(Q), shift(Q)];
    Pick, "select.point", "Point", Selection, InspectOrClean, [bare(Q)];
    Rectangle, "select.rectangle", "Rectangle", Selection, InspectOrClean, [bare(R)];
    Lasso, "select.lasso", "Lasso", Selection, NonEdit, [bare(L)];
    Brush, "select.brush", "Brush", Selection, NonEdit, [bare(B)];
    Sphere, "select.sphere", "Sphere", Selection, InspectOrClean, [bare(U)];
    Box, "select.box", "Box", Selection, InspectOrClean, [bare(P)];
    Color, "select.color", "Color", Selection, InspectOrClean, [bare(C)];
    Opacity, "select.opacity", "Opacity", Selection, InspectOrClean, [bare(O)];
    Outlier, "select.outlier", "Outlier", Selection, InspectOrClean, [bare(Y)];
    Smaller, "brush.smaller", "Decrease radius", Selection, Brush, [bare(OpenBracket)];
    Larger, "brush.larger", "Increase radius", Selection, Brush, [bare(CloseBracket)];
    Invert, "select.invert", "Invert selection", Selection, Global, [primary(I)];
    Hide, "select.hide", "Hide selection", Selection, Global, [bare(H)];
    Isolate, "select.isolate", "Isolate selection", Selection, Global, [bare(I)];
    Delete, "edit.delete", "Delete selection", Editing, Global, [bare(Delete), bare(Backspace)];
    DeleteCard, "edit.delete_card", "Delete this card", Editing, Global, [];
    Overlays, "view.overlays", "Overlays", Diagnostics, Global, [];
    Centers, "overlay.centers", "Centers", Diagnostics, Global, [bare(M)];
    Xray, "select.depth_mode", "Toggle visible or dominant picking", Selection, InspectOrClean, [bare(N)];
    Grid, "overlay.grid", "Grid", Diagnostics, Global, [bare(G)];
    Wipe, "overlay.wipe", "Split wipe", Diagnostics, Global, [bare(Backslash)];
    Translate, "edit.translate", "Translate", Editing, Orbit, [bare(W)];
    Rotate, "edit.rotate", "Rotate", Editing, Orbit, [bare(E)];
    Scale, "edit.scale", "Scale", Editing, Edit, [bare(R)];
    Rename, "tree.rename", "Rename", Editing, Tree, [bare(F2)];
    Save, "project.save", "Save", Editing, Global, [primary(S)];
    SaveAs, "project.save_as", "Save as", Editing, Global, [Shortcut { shift: true, ..primary(S) }];
    Export, "project.export", "Export", Editing, Global, [primary(E)];
    Undo, "edit.undo", "Undo", Editing, Global, [primary(Z)];
    Redo, "edit.redo", "Redo", Editing, Global, [Shortcut { shift: true, ..primary(Z) }];
    Histogram, "drawer.histogram", "Splat data", Drawer, Global, [primary(D)];
    Timeline, "drawer.timeline", "Timeline", Drawer, Global, [primary(T)];
    Play, "timeline.play", "Play or pause", Drawer, Timeline, [bare(Space)];
    InsertFrame, "timeline.insert", "Insert keyframe", Drawer, Timeline, [bare(K)];
    Previous, "timeline.previous", "Previous keyframe", Drawer, Timeline, [shift(Comma)];
    Next, "timeline.next", "Next keyframe", Drawer, Timeline, [shift(Period)];
}
