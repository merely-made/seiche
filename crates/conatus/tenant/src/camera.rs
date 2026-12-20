#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub view: [[f32; 4]; 4],
    pub projection: [[f32; 4]; 4],
    pub near: f32,
    pub far: f32,
}

impl Camera {
    pub fn clip_from_world(&self) -> [[f32; 4]; 4] {
        let (p, v) = (&self.projection, &self.view);
        std::array::from_fn(|column| {
            std::array::from_fn(|row| {
                p[0][row] * v[column][0]
                    + p[1][row] * v[column][1]
                    + p[2][row] * v[column][2]
                    + p[3][row] * v[column][3]
            })
        })
    }

    pub fn is_valid(&self) -> bool {
        let finite = |m: &[[f32; 4]; 4]| m.iter().flatten().all(|v| v.is_finite());
        let axis = |c: usize| [self.view[c][0], self.view[c][1], self.view[c][2]];
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let basis = [axis(0), axis(1), axis(2)];
        let orthonormal = basis
            .iter()
            .all(|a| (dot(*a, *a).sqrt() - 1.0).abs() < 1e-4)
            && dot(basis[0], basis[1]).abs() < 1e-4
            && dot(basis[1], basis[2]).abs() < 1e-4
            && dot(basis[0], basis[2]).abs() < 1e-4;
        let row3 = [
            self.view[0][3],
            self.view[1][3],
            self.view[2][3],
            self.view[3][3],
        ];
        let affine = row3
            .iter()
            .zip([0.0, 0.0, 0.0, 1.0])
            .all(|(a, b)| (a - b).abs() <= 1e-6);
        finite(&self.view)
            && finite(&self.projection)
            && orthonormal
            && affine
            && self.near.is_finite()
            && self.far.is_finite()
            && self.near < self.far
    }
}

#[cfg(test)]
#[path = "camera_tests.rs"]
mod tests;
