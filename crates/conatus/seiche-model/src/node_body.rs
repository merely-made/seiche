use crate::NODE_BODY_DENSITY;

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug, PartialEq)]
pub enum NodeCollider {
    Ball { radius: f32 },
    Square { half: f32 },
    RoundedSquare { half: f32, border: f32 },
    Hull {
        points: Vec<(f32, f32)>,
        fallback: f32,
    },
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodeMaterial {
    pub restitution: f32,
    pub friction: f32,
    pub density: f32,
    pub gravity_scale: f32,
}

impl Default for NodeMaterial {
    fn default() -> Self {
        Self {
            restitution: 0.0,
            friction: 0.0,
            density: NODE_BODY_DENSITY,
            gravity_scale: 0.0,
        }
    }
}
