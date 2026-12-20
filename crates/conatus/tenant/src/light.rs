use std::fmt;

pub const LIGHT_BLOCK_WGSL: &str = include_str!("light.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightError {
    Invalid,
    TooManyPoints { points: usize, max: usize },
}

impl fmt::Display for LightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid => f.write_str("the light block is not valid"),
            Self::TooManyPoints { points, max } => {
                write!(f, "{points} point lights, the packed form holds {max}")
            },
        }
    }
}

impl std::error::Error for LightError {}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LightBlock {
    pub sun: Option<Sun>,
    pub ambient: Ambient,
    pub points: Vec<PointLight>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sun {
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub casts_shadows: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ambient {
    pub color: [f32; 3],
    pub intensity: f32,
}

impl Default for Ambient {
    fn default() -> Self {
        Self {
            color: [1.0; 3],
            intensity: 0.2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointLight {
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub radius: f32,
    pub casts_shadows: bool,
}

impl LightBlock {
    pub fn is_valid(&self) -> bool {
        let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
        let sun = self.sun.is_none_or(|s| {
            finite(&s.direction)
                && finite(&s.color)
                && s.intensity >= 0.0
                && s.direction.iter().any(|x| *x != 0.0)
        });
        let ambient = finite(&self.ambient.color) && self.ambient.intensity >= 0.0;
        let points = self.points.iter().all(|p| {
            finite(&p.position)
                && finite(&p.color)
                && p.intensity >= 0.0
                && p.radius > 0.0
                && p.radius.is_finite()
        });
        sun && ambient && points
    }

    pub const fn packed_len(max_points: usize) -> usize {
        4 + 2 * max_points
    }

    pub fn packed(&self, max_points: usize) -> Result<Vec<[f32; 4]>, LightError> {
        if !self.is_valid() {
            return Err(LightError::Invalid);
        }
        if self.points.len() > max_points {
            return Err(LightError::TooManyPoints {
                points: self.points.len(),
                max: max_points,
            });
        }
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        let lit = |color: [f32; 3], intensity: f32, w: f32| {
            [
                color[0] * intensity,
                color[1] * intensity,
                color[2] * intensity,
                w,
            ]
        };
        let mut packed = vec![[0.0; 4]; Self::packed_len(max_points)];
        packed[0] = [self.points.len() as f32, flag(self.sun.is_some()), 0.0, 0.0];
        if let Some(sun) = self.sun {
            let [x, y, z] = unit(sun.direction);
            packed[1] = [x, y, z, flag(sun.casts_shadows)];
            packed[2] = lit(sun.color, sun.intensity, 0.0);
        }
        packed[3] = lit(self.ambient.color, self.ambient.intensity, 0.0);
        for (i, point) in self.points.iter().enumerate() {
            let [x, y, z] = point.position;
            packed[4 + 2 * i] = [x, y, z, point.radius];
            packed[5 + 2 * i] = lit(point.color, point.intensity, flag(point.casts_shadows));
        }
        if packed.iter().flatten().all(|v| v.is_finite()) {
            Ok(packed)
        } else {
            Err(LightError::Invalid)
        }
    }
}

fn unit(v: [f32; 3]) -> [f32; 3] {
    let v = v.map(f64::from);
    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    v.map(|x| (x / length) as f32)
}

#[cfg(test)]
#[path = "light_tests.rs"]
mod tests;
