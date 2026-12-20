use crate::{CouplingEntryEvent, DataCommand, FieldClock, LayoutSnapshot, PaceStats};

pub const PROTOCOL_VERSION: u32 = 1;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum ToWorker {
    Init { version: u32 },
    Command(DataCommand),
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum FromWorker {
    Ready { version: u32 },
    Update(WireUpdate),
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WireUpdate {
    pub field_clock: FieldClock,
    pub coupling_entries: Vec<CouplingEntryEvent>,
    pub snapshot: LayoutSnapshot,
    pub settling: bool,
    pub command_epoch: u64,
    pub pace: PaceStats,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireError(pub postcard::Error);

impl std::fmt::Display for WireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "physics wire message: {}", self.0)
    }
}

impl std::error::Error for WireError {}

pub fn encode<T: serde::Serialize>(message: &T) -> Vec<u8> {
    postcard::to_allocvec(message).expect("a wire message serialises")
}

pub fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, WireError> {
    postcard::from_bytes(bytes).map_err(WireError)
}

#[cfg(test)]
mod tests {
    use euclid::default::Point2D;

    use super::*;
    use crate::NodeKey;

    fn sample_update() -> WireUpdate {
        WireUpdate {
            field_clock: FieldClock::default(),
            coupling_entries: Vec::new(),
            snapshot: LayoutSnapshot {
                positions: (0..4)
                    .map(|i| (NodeKey::new(i), Point2D::new(i as f32 * 1.5, -(i as f32))))
                    .collect(),
                energy: 0.25,
                speed: 3.0,
                generation: 9,
                ..LayoutSnapshot::default()
            },
            settling: true,
            command_epoch: 4,
            pace: PaceStats {
                ticks: 12,
                effective_speed: Some(1.0),
                budget_bound: false,
            },
        }
    }

    #[test]
    fn an_update_round_trips_bit_for_bit() {
        let update = FromWorker::Update(sample_update());
        let back: FromWorker = decode(&encode(&update)).unwrap();
        assert_eq!(back, update);
    }

    #[test]
    fn commands_and_handshake_round_trip() {
        let init = ToWorker::Init {
            version: PROTOCOL_VERSION,
        };
        assert_eq!(encode(&decode::<ToWorker>(&encode(&init)).unwrap()), encode(&init));
        let command = ToWorker::Command(DataCommand::Pin(NodeKey::new(2), Point2D::new(1.0, 2.0)));
        assert_eq!(
            encode(&decode::<ToWorker>(&encode(&command)).unwrap()),
            encode(&command)
        );
        let ready = FromWorker::Ready {
            version: PROTOCOL_VERSION,
        };
        assert_eq!(decode::<FromWorker>(&encode(&ready)).unwrap(), ready);
    }

    #[test]
    fn a_frame_is_compact() {
        let bytes = encode(&FromWorker::Update(sample_update()));
        let json = serde_json::to_vec(&sample_update()).unwrap();
        assert!(bytes.len() * 3 < json.len(), "{} vs {}", bytes.len(), json.len());
    }

    #[test]
    fn garbage_is_an_error_and_not_a_panic() {
        assert!(decode::<FromWorker>(&[0xff, 0xff, 0xff]).is_err());
    }
}
