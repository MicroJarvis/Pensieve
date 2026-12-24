//! Desktop editor entry point.
fn main() -> eframe::Result {
    eframe::run_native(
        "Pensieve",
        eframe::NativeOptions::default(),
        Box::new(|cc| Ok(Box::new(pensieve_studio::Studio::new(cc)?))),
    )
}
