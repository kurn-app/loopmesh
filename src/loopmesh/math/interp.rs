use glam::Vec3;

// Both forms are algebraically `Vec3::lerp` but round differently, and the A/B parity suite
// pins each call site to one of them. They are spelled out here, rather than delegated to
// `Vec3::lerp`, because glam has changed which form `lerp` evaluates before.

/// `start + (end - start) * t`.
///
/// Returns `start` bit-exactly whenever `start == end`, but is not guaranteed to return
/// `end` bit-exactly at `t = 1`.
#[inline]
pub(crate) fn lerp_one_term(start: Vec3, end: Vec3, t: f32) -> Vec3 {
    start + (end - start) * t
}

/// `start * (1 - t) + end * t`.
///
/// Returns `start` and `end` bit-exactly at `t = 0` and `t = 1`, but for coincident ends it
/// returns them exactly only at dyadic `t`, landing an ulp off otherwise.
#[inline]
pub(crate) fn lerp_two_term(start: Vec3, end: Vec3, t: f32) -> Vec3 {
    start * (1.0 - t) + end * t
}
