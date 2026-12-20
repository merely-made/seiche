#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FieldClock {
    pub elapsed: f64,
    pub epoch: u64,
    pub paused: bool,
}
impl FieldClock {
    pub fn sample_time(self) -> f32 {
        self.elapsed as f32
    }
}
