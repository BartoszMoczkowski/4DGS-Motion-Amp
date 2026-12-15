//! Camera controller: Free-float (orbit + WASD fly), Capture Camera POV snap,
//! Catmull-Rom + Slerp path through capture cameras, Auto-Orbit, and presenter bookmarks.

use glam::{Mat3, Mat4, Quat, Vec3};

use crate::bundle::{CameraPose, SceneBounds};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraMode {
    FreeFloat,
    CameraPath,
    AutoOrbit,
}

#[derive(Debug, Clone)]
pub struct CameraBookmark {
    pub name: String,
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_y: f32,
}

#[derive(Debug, Clone)]
struct Transition {
    start_pos: Vec3,
    end_pos: Vec3,
    start_rot: Quat,
    end_rot: Quat,
    start_fov: f32,
    end_fov: f32,
    elapsed: f32,
    duration: f32,
}

pub struct CameraController {
    pub mode: CameraMode,
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_y: f32,
    pub near: f32,
    pub far: f32,

    // Scene framing reference
    pub scene_center: Vec3,
    pub scene_radius: f32,
    pub world_up: Vec3,

    // Free-float input state
    pub move_speed: f32,
    pub fly_keys: [bool; 6], // W, S, A, D, E(up), Q(down)
    pub shift_held: bool,

    // Camera-POV path state
    pub path_t: f32,
    pub path_speed: f32,
    pub path_loop: bool,
    pub path_sort_orbit: bool,
    pub path_enabled_cams: Vec<bool>,
    pub active_pov_idx: Option<usize>,

    // Auto-orbit state
    pub orbit_speed: f32,

    // Bookmarks & smooth transitions
    pub bookmarks: Vec<CameraBookmark>,
    transition: Option<Transition>,
}

impl CameraController {
    pub fn from_bounds(bounds: &SceneBounds, cameras: &[CameraPose]) -> Self {
        let center = Vec3::from_array(bounds.center);
        let radius = bounds.radius.max(0.5);

        // Infer world_up from average capture camera up vector if available, else +Y
        let world_up = if !cameras.is_empty() {
            let sum: Vec3 = cameras.iter().map(|c| c.up_vec()).sum();
            if sum.length_squared() > 1e-4 {
                sum.normalize()
            } else {
                Vec3::Y
            }
        } else {
            Vec3::Y
        };

        let (position, target, up, fov_y) = if let Some(first) = cameras.first() {
            let pos = first.pos_vec();
            let tgt = pos + first.forward_vec() * (pos.distance(center).max(radius));
            (pos, tgt, first.up_vec(), first.fov_y)
        } else {
            let pos = center + Vec3::new(0.0, radius * 0.4, radius * 2.4);
            (pos, center, world_up, 50.0f32.to_radians())
        };

        Self {
            mode: CameraMode::FreeFloat,
            position,
            target,
            up,
            fov_y,
            near: (radius * 0.005).clamp(0.01, 0.2),
            far: (radius * 80.0).max(200.0),
            scene_center: center,
            scene_radius: radius,
            world_up,
            move_speed: radius * 1.2,
            fly_keys: [false; 6],
            shift_held: false,
            path_t: 0.0,
            path_speed: 0.08,
            path_loop: true,
            path_sort_orbit: true,
            path_enabled_cams: vec![true; cameras.len()],
            active_pov_idx: if cameras.is_empty() { None } else { Some(0) },
            orbit_speed: 0.35,
            bookmarks: Vec::new(),
            transition: None,
        }
    }

    pub fn forward(&self) -> Vec3 {
        (self.target - self.position).normalize_or_zero()
    }

    pub fn right(&self) -> Vec3 {
        self.forward().cross(self.up).normalize_or_zero()
    }

    pub fn orientation(&self) -> Quat {
        let f = self.forward();
        let r = f.cross(self.up).normalize_or_zero();
        let u = r.cross(f).normalize_or_zero();
        // Right-handed camera basis: +X right, +Y up, -Z forward
        Quat::from_mat3(&Mat3::from_cols(r, u, -f))
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.position, self.target, self.up)
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(self.fov_y, aspect.max(0.05), self.near, self.far)
    }

    pub fn reset_view(&mut self, cameras: &[CameraPose]) {
        self.mode = CameraMode::FreeFloat;
        if let Some(first) = cameras.first() {
            self.snap_to_camera(first, 0, 0.45);
        } else {
            self.position = self.scene_center + Vec3::new(0.0, self.scene_radius * 0.4, self.scene_radius * 2.4);
            self.target = self.scene_center;
            self.up = self.world_up;
        }
    }

    pub fn focus_point(&mut self, point: Vec3, distance_hint: f32) {
        self.mode = CameraMode::FreeFloat;
        let dir = (self.position - self.target).normalize_or_zero();
        let dir = if dir.length_squared() < 1e-4 { Vec3::Z } else { dir };
        let dist = distance_hint.max(self.scene_radius * 0.35);
        let end_pos = point + dir * dist;
        let end_fwd = (point - end_pos).normalize_or_zero();
        let end_r = end_fwd.cross(self.world_up).normalize_or_zero();
        let end_u = end_r.cross(end_fwd).normalize_or_zero();
        let end_rot = Quat::from_mat3(&Mat3::from_cols(end_r, end_u, -end_fwd));

        self.transition = Some(Transition {
            start_pos: self.position,
            end_pos,
            start_rot: self.orientation(),
            end_rot,
            start_fov: self.fov_y,
            end_fov: self.fov_y,
            elapsed: 0.0,
            duration: 0.45,
        });
        self.target = point;
    }

    pub fn snap_to_camera(&mut self, cam: &CameraPose, idx: usize, duration: f32) {
        self.mode = CameraMode::FreeFloat;
        self.active_pov_idx = Some(idx);
        let end_pos = cam.pos_vec();
        let fwd = cam.forward_vec();
        let r = cam.right_vec();
        let u = cam.up_vec();
        let end_rot = Quat::from_mat3(&Mat3::from_cols(r, u, -fwd));

        let dist = end_pos.distance(self.scene_center).max(self.scene_radius * 0.5);
        if duration <= 0.001 {
            self.position = end_pos;
            self.target = end_pos + fwd * dist;
            self.up = u;
            self.fov_y = cam.fov_y;
            self.transition = None;
        } else {
            self.transition = Some(Transition {
                start_pos: self.position,
                end_pos,
                start_rot: self.orientation(),
                end_rot,
                start_fov: self.fov_y,
                end_fov: cam.fov_y,
                elapsed: 0.0,
                duration,
            });
        }
    }

    pub fn orbit_drag(&mut self, dx: f32, dy: f32) {
        self.transition = None;
        if self.mode != CameraMode::FreeFloat {
            self.mode = CameraMode::FreeFloat;
        }
        let offset = self.position - self.target;
        let dist = offset.length().max(1e-4);
        let sens = 0.0055;

        let yaw = Quat::from_axis_angle(self.world_up, -dx * sens);
        let right = self.right();
        let pitch = Quat::from_axis_angle(right, -dy * sens);

        let new_offset = (yaw * pitch) * offset;
        // Prevent flipping over the poles
        let cos_up = new_offset.normalize().dot(self.world_up).abs();
        if cos_up < 0.992 {
            self.position = self.target + new_offset.normalize() * dist;
            let fwd = (self.target - self.position).normalize();
            let r = fwd.cross(self.world_up).normalize_or_zero();
            if r.length_squared() > 1e-4 {
                self.up = r.cross(fwd).normalize();
            }
        }
    }

    pub fn pan_drag(&mut self, dx: f32, dy: f32) {
        self.transition = None;
        self.mode = CameraMode::FreeFloat;
        let dist = (self.position - self.target).length().max(0.1);
        let scale = dist * 0.0018;
        let right = self.right();
        let up = self.up.normalize_or_zero();
        let delta = (-right * dx + up * dy) * scale;
        self.position += delta;
        self.target += delta;
    }

    pub fn zoom_scroll(&mut self, delta: f32) {
        self.transition = None;
        let offset = self.position - self.target;
        let dist = offset.length().max(1e-3);
        let factor = (1.0 - delta * 0.12).clamp(0.2, 2.5);
        let new_dist = (dist * factor).clamp(self.scene_radius * 0.05, self.scene_radius * 25.0);
        self.position = self.target + offset.normalize_or_zero() * new_dist;
    }

    pub fn save_bookmark(&mut self) {
        let idx = self.bookmarks.len() + 1;
        self.bookmarks.push(CameraBookmark {
            name: format!("View {}", idx),
            position: self.position,
            target: self.target,
            up: self.up,
            fov_y: self.fov_y,
        });
    }

    pub fn apply_bookmark(&mut self, bm: &CameraBookmark) {
        self.mode = CameraMode::FreeFloat;
        let fwd = (bm.target - bm.position).normalize_or_zero();
        let r = fwd.cross(bm.up).normalize_or_zero();
        let u = r.cross(fwd).normalize_or_zero();
        let end_rot = Quat::from_mat3(&Mat3::from_cols(r, u, -fwd));
        self.transition = Some(Transition {
            start_pos: self.position,
            end_pos: bm.position,
            start_rot: self.orientation(),
            end_rot,
            start_fov: self.fov_y,
            end_fov: bm.fov_y,
            elapsed: 0.0,
            duration: 0.45,
        });
        self.target = bm.target;
    }

    /// Returns the enabled capture cameras in path order (sorted monotonically by orbit azimuth
    /// around `scene_center` when `path_sort_orbit` is enabled, preventing cross-scene jumps).
    pub fn ordered_path_cameras<'a>(&self, cameras: &'a [CameraPose]) -> Vec<&'a CameraPose> {
        let mut active: Vec<&'a CameraPose> = cameras
            .iter()
            .enumerate()
            .filter(|(i, _)| *self.path_enabled_cams.get(*i).unwrap_or(&true))
            .map(|(_, c)| c)
            .collect();

        if self.path_sort_orbit && active.len() >= 2 {
            let up = self.world_up.normalize_or_zero();
            let u = if up.y.abs() < 0.9 {
                up.cross(Vec3::Y).normalize()
            } else {
                up.cross(Vec3::X).normalize()
            };
            let v = up.cross(u).normalize();
            let center = self.scene_center;
            active.sort_by(|a, b| {
                let da = a.pos_vec() - center;
                let db = b.pos_vec() - center;
                let ang_a = da.dot(v).atan2(da.dot(u));
                let ang_b = db.dot(v).atan2(db.dot(u));
                ang_a.partial_cmp(&ang_b).unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        active
    }

    pub fn update(&mut self, dt: f32, cameras: &[CameraPose]) {
        // 1. Active smooth transition
        if let Some(tr) = &mut self.transition {
            tr.elapsed += dt;
            let raw_t = (tr.elapsed / tr.duration).clamp(0.0, 1.0);
            let s = raw_t * raw_t * (3.0 - 2.0 * raw_t); // smoothstep
            let pos = tr.start_pos.lerp(tr.end_pos, s);
            let rot = tr.start_rot.slerp(tr.end_rot, s);
            let fov = tr.start_fov + (tr.end_fov - tr.start_fov) * s;

            let m = Mat3::from_quat(rot);
            let fwd = -m.z_axis;
            let up = m.y_axis;
            let dist = pos.distance(self.scene_center).max(self.scene_radius * 0.5);

            self.position = pos;
            self.target = pos + fwd * dist;
            self.up = up;
            self.fov_y = fov;

            if raw_t >= 1.0 {
                self.transition = None;
            }
            return;
        }

        match self.mode {
            CameraMode::FreeFloat => {
                let speed = self.move_speed * if self.shift_held { 2.5 } else { 1.0 } * dt;
                let fwd = self.forward();
                let right = self.right();
                let mut move_vec = Vec3::ZERO;
                if self.fly_keys[0] { move_vec += fwd; }
                if self.fly_keys[1] { move_vec -= fwd; }
                if self.fly_keys[2] { move_vec -= right; }
                if self.fly_keys[3] { move_vec += right; }
                if self.fly_keys[4] { move_vec += self.world_up; }
                if self.fly_keys[5] { move_vec -= self.world_up; }
                if move_vec.length_squared() > 1e-6 {
                    let delta = move_vec.normalize() * speed;
                    self.position += delta;
                    self.target += delta;
                }
            }
            CameraMode::AutoOrbit => {
                let offset = self.position - self.target;
                let rot = Quat::from_axis_angle(self.world_up, self.orbit_speed * dt);
                self.position = self.target + rot * offset;
                let fwd = (self.target - self.position).normalize_or_zero();
                let r = fwd.cross(self.world_up).normalize_or_zero();
                if r.length_squared() > 1e-4 {
                    self.up = r.cross(fwd).normalize();
                }
            }
            CameraMode::CameraPath => {
                let active = self.ordered_path_cameras(cameras);
                if active.len() >= 2 {
                    self.path_t += self.path_speed * dt;
                    if self.path_loop {
                        self.path_t = self.path_t.rem_euclid(1.0);
                    } else {
                        self.path_t = self.path_t.clamp(0.0, 1.0);
                    }
                    let (pos, fwd, up, fov) = sample_camera_spline(&active, self.path_t, self.path_loop);
                    let dist = pos.distance(self.scene_center).max(self.scene_radius * 0.5);
                    self.position = pos;
                    self.target = pos + fwd * dist;
                    self.up = up;
                    self.fov_y = fov;
                }
            }
        }
    }
}

/// Catmull-Rom position + Slerp orientation spline through a sequence of capture cameras.
pub fn sample_camera_spline(cameras: &[&CameraPose], t_norm: f32, closed: bool) -> (Vec3, Vec3, Vec3, f32) {
    let n = cameras.len();
    assert!(n >= 2);

    let seg_count = if closed { n } else { n - 1 };
    let scaled = t_norm.clamp(0.0, 0.999999) * (seg_count as f32);
    let seg = (scaled.floor() as usize).min(seg_count - 1);
    let u = scaled - (seg as f32);

    let idx = |i: isize| -> usize {
        if closed {
            i.rem_euclid(n as isize) as usize
        } else {
            i.clamp(0, (n - 1) as isize) as usize
        }
    };

    let i0 = idx(seg as isize - 1);
    let i1 = idx(seg as isize);
    let i2 = idx(seg as isize + 1);
    let i3 = idx(seg as isize + 2);

    let p0 = cameras[i0].pos_vec();
    let p1 = cameras[i1].pos_vec();
    let p2 = cameras[i2].pos_vec();
    let p3 = cameras[i3].pos_vec();

    // Standard centripetal-like Catmull-Rom
    let u2 = u * u;
    let u3 = u2 * u;
    let pos = 0.5
        * ((2.0 * p1)
            + (-p0 + p2) * u
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3);

    let cam_quat = |c: &CameraPose| -> Quat {
        Quat::from_mat3(&Mat3::from_cols(c.right_vec(), c.up_vec(), -c.forward_vec()))
    };
    let q1 = cam_quat(cameras[i1]);
    let q2 = cam_quat(cameras[i2]);
    let q = q1.slerp(q2, u);
    let m = Mat3::from_quat(q);
    let fwd = (-m.z_axis).normalize_or_zero();
    let up = m.y_axis.normalize_or_zero();
    let fov = cameras[i1].fov_y * (1.0 - u) + cameras[i2].fov_y * u;

    (pos, fwd, up, fov)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_cam(name: &str, pos: [f32; 3]) -> CameraPose {
        CameraPose {
            name: name.to_string(),
            image_name: String::new(),
            position: pos,
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            right: [1.0, 0.0, 0.0],
            fov_y: 0.8,
            width: 800,
            height: 600,
        }
    }

    #[test]
    fn spline_hits_endpoints() {
        let c1 = dummy_cam("cam01", [0.0, 0.0, 2.0]);
        let c2 = dummy_cam("cam02", [2.0, 0.0, 2.0]);
        let c3 = dummy_cam("cam03", [2.0, 2.0, 2.0]);
        let cams = [&c1, &c2, &c3];
        let (p_start, _, _, _) = sample_camera_spline(&cams, 0.0, false);
        assert!((p_start - Vec3::new(0.0, 0.0, 2.0)).length() < 1e-4);
        let (p_mid, _, _, _) = sample_camera_spline(&cams, 0.5, false);
        assert!((p_mid - Vec3::new(2.0, 0.0, 2.0)).length() < 1e-4);
    }
}
