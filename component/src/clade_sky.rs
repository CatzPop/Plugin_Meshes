//! The indirect light a plant hides from its own placements (`helio_mesh_api::pack_crown_sky`):
//! the cook's side (feature `prepare`), never a game's. It is what the plant's impostor bakes into
//! a texel's occlusion, by the bake's two measures: the share of the sky the crown hides
//! (`crown_sky_light`), times the part occlusion, the short cosine-weighted rays about the normal
//! that the parts around block.
//!
//! Points spread by area over each placement's surfaces trace the part occlusion's rays on both
//! sides, and rays over the whole sphere through the whole plant, weighted about up as the
//! impostor's bake weights its sky-visibility rays
//! (`visibility_weight` of `bake_trace.wgsl`), and with that bake's hierarchy
//! (`helio_impostor_bake::Bvh`): one a prototype, under a tree of the placements, so the plant is
//! never expanded. A placement keeps the linear function of position that fits its points best, and
//! the plant one for its proxy.
//!
//! The fit weighs a point by how much of it is seen from around the plant (the same rays: a
//! direction that is open is one the point is seen from, by its facing), which is what an atlas's
//! texels average. Weighed by area alone, the buried leaves would darken the ones a viewer sees.
//!
//! A cut-out leaf is what its alpha test leaves of it (`helio_clade_build::picture::Cutout`), as
//! the bake and the drawers see it: a ray goes through its holes, and through the back of a
//! one-sided one, and no point is taken in a hole. A material whose source holds no opacity, or a
//! cut-out only its graph makes, counts as its whole triangle.

use glam::{Mat3, Vec3};
use helio_clade_build::fidelity::Proto;
use helio_clade_build::picture::Cutout;
use helio_impostor_bake::{Bvh, Hit, REFERENCE_OCCLUSION_RANGE};
use helio_mesh_api::{crown_sky_light, pack_crown_sky};
use rayon::prelude::*;

use crate::clade_vg::ComposedPlacement;

/// Points a placement's surfaces are sampled at.
const POINTS: usize = 64;
/// Candidates a point of a prototype with cut-outs is chosen from, so that `POINTS` of them lie
/// on what the cut-outs leave.
const CANDIDATES: usize = 8;
/// Rays a point traces.
const RAYS: usize = 32;
/// Part occlusion rays a point traces a side.
const PART_RAYS: usize = 8;
/// How far a ray goes, in the plant's bounding radii (the impostor bake's reach).
const REACH: f32 = 2.2;
/// How far off its face a ray starts, in the plant's bounding radii (the impostor bake's).
const OFF_FACE: f32 = 1e-4;
/// What a point counts for that no direction sees (one seen from everywhere counts for 1).
const BURIED: f64 = 0.02;
/// Added to the points' spread along each axis (squared radii): a flat or thin placement gets no
/// gradient across itself.
const RIDGE: f64 = 0.005;

/// A cut-out triangle: what its alpha test leaves of it.
struct CutTriangle<'m> {
    mask: &'m Cutout,
    uv: [[f32; 2]; 3],
    /// Its material is drawn from one side: from behind there is nothing.
    one_sided: bool,
}

impl CutTriangle<'_> {
    /// Whether the surface is there at the barycentrics `u` and `v` of the second and third corner.
    fn keeps(&self, u: f32, v: f32) -> bool {
        let [a, b, c] = self.uv;
        self.mask.keeps(std::array::from_fn(|k| {
            a[k] + (b[k] - a[k]) * u + (c[k] - a[k]) * v
        }))
    }
}

/// A prototype as the rays meet it, and the points its placements are measured at.
pub struct SkyPrototype<'m> {
    bvh: Bvh,
    /// Per triangle, its cut-out.
    cut: Vec<Option<CutTriangle<'m>>>,
    /// Per triangle, its winding's normal (not unit).
    faces: Vec<Vec3>,
    /// Its box: centre and half diagonal.
    centre: Vec3,
    radius: f32,
    /// The area its cut-outs leave.
    area: f64,
    /// Points on what its cut-outs leave of its surfaces, spread by area, and the normals there.
    points: Vec<(Vec3, Vec3)>,
}

impl<'m> SkyPrototype<'m> {
    /// `masks` and `two_sided` are per material of `proto.tri_material`
    /// (`helio_clade_build::picture::Cutout::of`); a material past their end is whole.
    pub fn new(proto: &Proto, masks: &'m [Option<Cutout>], two_sided: &[bool]) -> Self {
        let positions: Vec<Vec3> = proto.verts.iter().map(|v| Vec3::from_array(v.p)).collect();
        let indices: Vec<u32> = proto.tris.iter().flatten().copied().collect();
        let bvh = Bvh::new(&positions, &indices);
        let (centre, radius) = bvh
            .nodes()
            .next()
            .map_or((Vec3::ZERO, 0.0), |(min, max, _, _)| {
                ((min + max) * 0.5, (max - min).length() * 0.5)
            });
        let corners = |tri: usize| proto.tris[tri].map(|i| positions[i as usize]);
        let cut: Vec<Option<CutTriangle<'m>>> = proto
            .tris
            .iter()
            .enumerate()
            .map(|(tri, corners)| {
                let material = *proto.tri_material.get(tri)? as usize;
                Some(CutTriangle {
                    mask: masks.get(material)?.as_ref()?,
                    uv: corners.map(|i| proto.verts[i as usize].uv),
                    one_sided: !two_sided.get(material).copied().unwrap_or(true),
                })
            })
            .collect();
        let faces = (0..proto.tris.len())
            .map(|tri| {
                let [a, b, c] = corners(tri);
                (b - a).cross(c - a)
            })
            .collect();
        let mut area = 0.0f64;
        let sums: Vec<f64> = (0..proto.tris.len())
            .map(|tri| {
                let [a, b, c] = corners(tri);
                area += f64::from((b - a).cross(c - a).length()) * 0.5;
                area
            })
            .collect();
        // Candidates spread by area; a whole prototype keeps every one of exactly `POINTS`.
        let candidates = if cut.iter().any(Option::is_some) {
            POINTS * CANDIDATES
        } else {
            POINTS
        };
        let kept: Vec<(Vec3, Vec3)> = if area > 0.0 {
            (0..candidates)
                .filter_map(|i| {
                    let at = (i as f64 + 0.5) / candidates as f64 * area;
                    let tri = sums.partition_point(|&sum| sum <= at).min(sums.len() - 1);
                    let [a, b, c] = corners(tri);
                    // The plastic number's sequence over the triangle.
                    let (mut u, mut v) = (
                        (0.5 + i as f32 * 0.754_877_7).fract(),
                        (0.5 + i as f32 * 0.569_840_3).fract(),
                    );
                    if u + v > 1.0 {
                        (u, v) = (1.0 - u, 1.0 - v);
                    }
                    if cut[tri].as_ref().is_some_and(|cut| !cut.keeps(u, v)) {
                        return None;
                    }
                    Some((
                        a + (b - a) * u + (c - a) * v,
                        (b - a).cross(c - a).normalize_or_zero(),
                    ))
                })
                .collect()
        } else {
            Vec::new()
        };
        let area = area * kept.len() as f64 / candidates as f64;
        let count = kept.len().min(POINTS);
        let points = (0..count).map(|k| kept[k * kept.len() / count]).collect();
        Self {
            bvh,
            cut,
            faces,
            centre,
            radius,
            area,
            points,
        }
    }

    /// Whether the surface is there for a ray along `direction` meeting it at `hit`, by the
    /// bake's rule (`bake_trace.wgsl`, `bake_surface.wgsl`).
    fn stops(&self, hit: Hit, direction: Vec3) -> bool {
        let tri = hit.triangle as usize;
        match self.cut.get(tri).and_then(Option::as_ref) {
            Some(cut) => {
                !(cut.one_sided && self.faces[tri].dot(direction) > 0.0) && cut.keeps(hit.u, hit.v)
            }
            None => true,
        }
    }

    /// Whether anything of the prototype stops the ray before `reach`.
    fn blocks(&self, origin: Vec3, direction: Vec3, reach: f32) -> bool {
        let (mut from, mut past) = (0.0, u32::MAX);
        while let Some(hit) = self.bvh.intersect(origin, direction, from, reach, past) {
            if self.stops(hit, direction) {
                return true;
            }
            (from, past) = (hit.t, hit.triangle);
        }
        false
    }
}

/// What the crown hides, for the rows a near plant is drawn with.
pub struct PlantSky {
    /// Per placement: `helio_mesh_api::OwnedPlacement::sky`.
    pub placements: Vec<u32>,
    /// `helio_mesh_api::OwnedComposedRow::proxy_sky`.
    pub plant: [f32; 4],
}

/// A placed prototype: a point `p` of it is at `turn * p + offset` in the plant.
struct Placed<'a> {
    prototype: &'a SkyPrototype<'a>,
    turn: Mat3,
    back: Mat3,
    offset: Vec3,
    /// Bounds in the plant.
    min: Vec3,
    max: Vec3,
}

impl<'a> Placed<'a> {
    /// `None` where there is nothing to place, or the transform flattens it.
    fn new(prototypes: &'a [SkyPrototype<'a>], placement: &ComposedPlacement) -> Option<Self> {
        let prototype = prototypes
            .get(placement.prototype as usize)
            .filter(|p| !p.points.is_empty())?;
        let column = |c: usize| {
            Vec3::new(
                placement.transform[0][c],
                placement.transform[1][c],
                placement.transform[2][c],
            )
        };
        let turn = Mat3::from_cols(column(0), column(1), column(2));
        let back = turn.inverse();
        if !back.is_finite() {
            return None;
        }
        let offset = column(3);
        let centre = turn * prototype.centre + offset;
        let scale = column(0)
            .length()
            .max(column(1).length())
            .max(column(2).length());
        let reach = Vec3::splat(prototype.radius * scale);
        Some(Self {
            prototype,
            turn,
            back,
            offset,
            min: centre - reach,
            max: centre + reach,
        })
    }

    fn blocks(&self, origin: Vec3, direction: Vec3, reach: f32) -> bool {
        // The direction keeps its scaled length, so distances along the ray are the plant's.
        self.prototype.blocks(
            self.back * (origin - self.offset),
            self.back * direction,
            reach,
        )
    }
}

struct Node {
    min: Vec3,
    max: Vec3,
    /// A leaf's placement, or the right child (the left one follows the node).
    next: u32,
    leaf: bool,
}

/// The placements under a tree of their bounds.
struct Crown<'a> {
    placed: Vec<Placed<'a>>,
    nodes: Vec<Node>,
}

impl<'a> Crown<'a> {
    fn new(placed: Vec<Placed<'a>>) -> Self {
        let mut order: Vec<u32> = (0..placed.len() as u32).collect();
        let mut crown = Self {
            placed,
            nodes: Vec::new(),
        };
        if !order.is_empty() {
            crown.build(&mut order);
        }
        crown
    }

    fn build(&mut self, order: &mut [u32]) {
        let bounds = |k: u32| (self.placed[k as usize].min, self.placed[k as usize].max);
        let (min, max) = order
            .iter()
            .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), &k| {
                let (min, max) = bounds(k);
                (lo.min(min), hi.max(max))
            });
        let at = self.nodes.len();
        self.nodes.push(Node {
            min,
            max,
            next: order[0],
            leaf: order.len() == 1,
        });
        if order.len() == 1 {
            return;
        }
        let size = max - min;
        let axis = if size.x >= size.y && size.x >= size.z {
            0
        } else if size.y >= size.z {
            1
        } else {
            2
        };
        let middle = |k: u32| self.placed[k as usize].min[axis] + self.placed[k as usize].max[axis];
        order.sort_by(|&a, &b| middle(a).total_cmp(&middle(b)));
        let (left, right) = order.split_at_mut(order.len() / 2);
        self.build(left);
        self.nodes[at].next = self.nodes.len() as u32;
        self.build(right);
    }

    /// Whether anything of the plant is on the ray before `reach`.
    fn blocked(&self, origin: Vec3, direction: Vec3, reach: f32) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inverse = direction.recip();
        // Halving keeps the tree under 32 deep.
        let mut stack = [0u32; 64];
        let mut depth = 1;
        while depth > 0 {
            depth -= 1;
            let at = stack[depth];
            let node = &self.nodes[at as usize];
            let (a, b) = ((node.min - origin) * inverse, (node.max - origin) * inverse);
            if a.min(b).max_element().max(0.0) > a.max(b).min_element().min(reach) {
                continue;
            }
            if node.leaf {
                if self.placed[node.next as usize].blocks(origin, direction, reach) {
                    return true;
                }
                continue;
            }
            stack[depth] = node.next;
            stack[depth + 1] = at + 1;
            depth += 2;
        }
        false
    }
}

/// Ray `k` of `count` of a point: even over the sphere, turned about up by `turn` (a share of a
/// turn). The heights of a point's rays sum to zero, so the weights `1 + 2 y` of an open sky
/// average 1.
fn ray_direction(k: usize, count: usize, turn: f32) -> Vec3 {
    let y = 1.0 - (2 * k + 1) as f32 / count as f32;
    let around = std::f32::consts::TAU * ((k as f32 * 0.618_034).fract() + turn);
    let level = (1.0 - y * y).sqrt();
    Vec3::new(level * around.cos(), y, level * around.sin())
}

/// The share of the part occlusion's rays about `normal` from `position` that nothing blocks:
/// cosine-weighted (the normal plus a direction of the sphere), as the impostor bake's are.
fn part_open(crown: &Crown, position: Vec3, normal: Vec3, radius: f32, turn: f32) -> f32 {
    let origin = position + normal * (OFF_FACE * radius);
    let open = (0..PART_RAYS)
        .filter(|&k| {
            let direction = (normal + ray_direction(k, PART_RAYS, turn)).normalize_or(normal);
            !crown.blocked(origin, direction, REFERENCE_OCCLUSION_RANGE as f32 * radius)
        })
        .count();
    open as f32 / PART_RAYS as f32
}

/// What one point of a placement found.
#[derive(Clone, Copy)]
struct Point {
    position: Vec3,
    /// The share of the indirect light hidden from it.
    hidden: f64,
    weight: f64,
}

/// The linear function of position over a sphere that fits `points` best: its value at the centre
/// and its change over the radius. `None` without points.
fn fit(
    points: impl Iterator<Item = Point> + Clone,
    centre: Vec3,
    radius: f32,
) -> Option<(f64, [f64; 3])> {
    let place = |p: &Point| ((p.position - centre) / radius).to_array().map(f64::from);
    let (mut weight, mut mean, mut middle) = (0.0f64, 0.0f64, [0.0f64; 3]);
    for p in points.clone() {
        weight += p.weight;
        mean += p.weight * p.hidden;
        for (sum, x) in middle.iter_mut().zip(place(&p)) {
            *sum += p.weight * x;
        }
    }
    if weight <= 0.0 || radius <= 0.0 {
        return None;
    }
    mean /= weight;
    let middle = middle.map(|x| x / weight);
    let mut spread = [[RIDGE, 0.0, 0.0], [0.0, RIDGE, 0.0], [0.0, 0.0, RIDGE]];
    let mut slope = [0.0f64; 3];
    for p in points {
        let x = place(&p);
        let from: [f64; 3] = std::array::from_fn(|k| x[k] - middle[k]);
        let share = p.weight / weight;
        for r in 0..3 {
            slope[r] += share * from[r] * (p.hidden - mean);
            for c in 0..3 {
                spread[r][c] += share * from[r] * from[c];
            }
        }
    }
    // Cramer's rule: the ridge keeps the determinant above zero.
    let det = |m: &[[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let whole = det(&spread);
    let gradient: [f64; 3] = std::array::from_fn(|k| {
        let mut with = spread;
        for r in 0..3 {
            with[r][k] = slope[r];
        }
        det(&with) / whole
    });
    let at_centre = mean - (0..3).map(|k| gradient[k] * middle[k]).sum::<f64>();
    Some((at_centre, gradient))
}

/// The indirect light a plant hides from each of `placements` (of `prototypes`, in their order)
/// and from the plant as a whole, whose bounding sphere is `sphere`.
pub fn plant_sky(
    prototypes: &[SkyPrototype<'_>],
    placements: &[ComposedPlacement],
    sphere: ([f32; 3], f32),
) -> PlantSky {
    let radius = sphere.1;
    let crown = Crown::new(
        placements
            .iter()
            .filter_map(|p| Placed::new(prototypes, p))
            .collect(),
    );
    let measured: Vec<Vec<Point>> = placements
        .par_iter()
        .enumerate()
        .map(|(index, placement)| {
            let Some(placed) = Placed::new(prototypes, placement) else {
                return Vec::new();
            };
            // A placement counts for its area in the whole plant's fit.
            let area =
                placed.prototype.area * f64::from(placed.turn.determinant().abs()).powf(2.0 / 3.0);
            let normals = placed.back.transpose();
            let points = placed.prototype.points.iter().enumerate();
            points
                .map(|(i, &(point, normal))| {
                    let position = placed.turn * point + placed.offset;
                    let normal = (normals * normal).normalize_or_zero();
                    let turn = ((index * POINTS + i) as f64 * 0.618_033_988_75).fract() as f32;
                    // The sky seen, and how much of the point is seen from its front and its back.
                    let (mut sky, mut front, mut back) = (0.0f32, 0.0f32, 0.0f32);
                    for k in 0..RAYS {
                        let direction = ray_direction(k, RAYS, turn);
                        let facing = normal.dot(direction);
                        let off = normal * (OFF_FACE * radius).copysign(facing);
                        if !crown.blocked(position + off, direction, REACH * radius) {
                            sky += 1.0 + 2.0 * direction.y;
                            front += 2.0 * facing.max(0.0);
                            back += 2.0 * (-facing).max(0.0);
                        }
                    }
                    // Each side's part occlusion, by how much that side is seen.
                    let sides = [
                        part_open(&crown, position, normal, radius, turn),
                        part_open(&crown, position, -normal, radius, turn),
                    ];
                    let seen = front + back;
                    let parts = if seen > 0.0 {
                        (sides[0] * front + sides[1] * back) / seen
                    } else {
                        0.5 * (sides[0] + sides[1])
                    };
                    let crown_light = crown_sky_light(1.0 - (sky / RAYS as f32).clamp(0.0, 1.0));
                    Point {
                        position,
                        hidden: f64::from(1.0 - parts * crown_light),
                        weight: (f64::from(seen) / RAYS as f64 + BURIED) * area,
                    }
                })
                .collect()
        })
        .collect();
    let words = placements
        .iter()
        .zip(&measured)
        .map(|(placement, points)| {
            let [x, y, z, r] = placement.sphere;
            fit(points.iter().copied(), Vec3::new(x, y, z), r).map_or(0, |(centre, gradient)| {
                pack_crown_sky(centre as f32, gradient.map(|g| g as f32))
            })
        })
        .collect();
    let centre = Vec3::from_array(sphere.0);
    let plant = fit(measured.iter().flatten().copied(), centre, radius).map_or(
        [0.0; 4],
        |(at_centre, gradient)| {
            let [x, y, z] = gradient.map(|g| g as f32 / radius);
            [x, y, z, at_centre as f32 - Vec3::new(x, y, z).dot(centre)]
        },
    );
    PlantSky {
        placements: words,
        plant,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_clade_build::fidelity::{Material, Texture, Vertex};
    use helio_clade_format::source::Affine;
    use helio_mesh_api::{crown_sky_light, crown_sky_plane};

    /// Uniform numbers in 0..1.
    struct Numbers(u32);

    impl Numbers {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 8) as f32 / (1u32 << 24) as f32
        }

        fn direction(&mut self) -> Vec3 {
            let z = 1.0 - 2.0 * self.next();
            let a = std::f32::consts::TAU * self.next();
            let r = (1.0 - z * z).max(0.0).sqrt();
            Vec3::new(r * a.cos(), z, r * a.sin())
        }

        /// A point of the unit ball.
        fn in_ball(&mut self) -> Vec3 {
            self.direction() * self.next().cbrt()
        }

        fn turn(&mut self) -> Mat3 {
            let z = self.direction();
            let x = if z.x.abs() < 0.9 { Vec3::X } else { Vec3::Y }
                .cross(z)
                .normalize();
            Mat3::from_cols(x, z.cross(x), z)
        }
    }

    fn leaf(proto: &mut Proto, centre: Vec3, turn: Mat3, size: f32) {
        let first = proto.verts.len() as u32;
        for (x, y) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
            let p = centre + turn * Vec3::new(x * size, y * size, 0.0);
            proto.verts.push(Vertex {
                p: p.to_array(),
                n: turn.z_axis.to_array(),
                uv: [0.0; 2],
            });
        }
        proto
            .tris
            .extend([[first, first + 1, first + 2], [first, first + 2, first + 3]]);
        proto.tri_material.extend([0, 0]);
    }

    fn affine(turn: Mat3, offset: Vec3) -> Affine {
        std::array::from_fn(|r| [turn.x_axis[r], turn.y_axis[r], turn.z_axis[r], offset[r]])
    }

    /// How far a branch's leaves lie from its centre, and the crown's radius.
    const BRANCH: f32 = 0.5;
    const CROWN: f32 = 2.0;

    /// A ball of 80 branches (a prototype of 60 leaves, 12 cm across), each turned its own way.
    fn ball() -> (Proto, Vec<ComposedPlacement>) {
        let mut numbers = Numbers(7);
        let mut branch = Proto::default();
        for _ in 0..60 {
            let (turn, centre) = (numbers.turn(), numbers.in_ball() * BRANCH);
            leaf(&mut branch, centre, turn, 0.12);
        }
        let placements = (0..80)
            .map(|_| {
                let (turn, at) = (numbers.turn(), numbers.in_ball() * CROWN);
                ComposedPlacement {
                    transform: affine(turn, at),
                    sphere: [at.x, at.y, at.z, BRANCH + 0.09],
                    ..Default::default()
                }
            })
            .collect();
        (branch, placements)
    }

    fn sky_of(proto: &Proto, placements: &[ComposedPlacement], radius: f32) -> PlantSky {
        plant_sky(&[uncut(proto)], placements, ([0.0; 3], radius))
    }

    /// The hidden share a plane gives at a point.
    fn at(plane: [f32; 4], p: Vec3) -> f32 {
        Vec3::new(plane[0], plane[1], plane[2]).dot(p) + plane[3]
    }

    /// A prototype without cut-outs.
    fn uncut(proto: &Proto) -> SkyPrototype<'static> {
        SkyPrototype::new(proto, &[], &[])
    }

    /// The alpha test of a texture that is opaque on the left `kept` of its width.
    fn cut_out(kept: f32) -> Vec<Option<Cutout>> {
        const SIDE: u32 = 16;
        let texels = (0..SIDE * SIDE)
            .map(|i| {
                let there = ((i % SIDE) as f32 + 0.5) / (SIDE as f32) < kept;
                [1.0, 1.0, 1.0, if there { 1.0 } else { 0.0 }]
            })
            .collect();
        Cutout::of(&[Material {
            albedo: Some(Texture {
                w: SIDE,
                h: SIDE,
                texels,
            }),
            alpha_cutoff: Some(0.5),
            ..Material::default()
        }])
    }

    /// A level card of side `size` about `centre`, its u along x, facing up.
    fn card(centre: Vec3, size: f32) -> Proto {
        let corner = |x: f32, z: f32| Vertex {
            p: (centre + Vec3::new(x - 0.5, 0.0, 0.5 - z) * size).to_array(),
            n: [0.0, 1.0, 0.0],
            uv: [x, z],
        };
        Proto {
            verts: vec![
                corner(0.0, 0.0),
                corner(1.0, 0.0),
                corner(1.0, 1.0),
                corner(0.0, 1.0),
            ],
            tris: vec![[0, 1, 2], [0, 2, 3]],
            tri_material: vec![0, 0],
        }
    }

    /// A ray goes through a cut-out's holes, and through the back of a one-sided one, as the
    /// impostor's bake lets it.
    #[test]
    fn a_ray_passes_what_the_alpha_test_cuts_away() {
        let proto = card(Vec3::ZERO, 2.0);
        let masks = cut_out(0.5);
        let two = SkyPrototype::new(&proto, &masks, &[true]);
        let one = SkyPrototype::new(&proto, &masks, &[false]);
        let down = |x: f32| (Vec3::new(x, 1.0, 0.1), Vec3::NEG_Y);
        let up = |x: f32| (Vec3::new(x, -1.0, 0.1), Vec3::Y);
        for (from, direction) in [down(-0.5), up(-0.5)] {
            assert!(two.blocks(from, direction, 3.0), "the kept half stops it");
        }
        for (from, direction) in [down(0.5), up(0.5)] {
            assert!(!two.blocks(from, direction, 3.0), "the hole lets it by");
            assert!(uncut(&proto).blocks(from, direction, 3.0));
        }
        let (from, direction) = down(-0.5);
        assert!(one.blocks(from, direction, 3.0), "its front");
        let (from, direction) = up(-0.5);
        assert!(!one.blocks(from, direction, 3.0), "its back");
        // No point is in a hole, and only what is left is area. The texture repeats, so half a
        // texel at the far edge is the left one's again.
        assert_eq!(two.points.len(), POINTS);
        assert!(
            two.points.iter().all(|(p, _)| p.x < 0.07 || p.x > 0.93),
            "{:?}",
            two.points
        );
        assert!(
            (two.area - 2.0).abs() < 0.25,
            "{} of 4 kept by half",
            two.area
        );
    }

    /// Cards that are all holes around a leaf hide nothing from it: counted whole, they hid most
    /// of its light, and the near plant was darker than its impostor.
    #[test]
    fn cards_cut_all_away_hide_nothing() {
        let under = card(Vec3::ZERO, 0.2);
        let lid = card(Vec3::ZERO, 4.0);
        // One column of texels in sixteen is leaf.
        let holes = cut_out(0.07);
        let solid = cut_out(1.0);
        let placement = |prototype: u32, y: f32, radius: f32| ComposedPlacement {
            prototype,
            transform: affine(Mat3::IDENTITY, Vec3::new(0.0, y, 0.0)),
            sphere: [0.0, y, 0.0, radius],
            ..Default::default()
        };
        let placements = [placement(0, 0.0, 0.15), placement(1, 0.3, 2.9)];
        let hidden = |lid_masks: &[Option<Cutout>]| {
            let prototypes = [uncut(&under), SkyPrototype::new(&lid, lid_masks, &[true])];
            let sky = plant_sky(&prototypes, &placements, ([0.0; 3], 3.0));
            helio_mesh_api::unpack_crown_sky(sky.placements[0]).0
        };
        assert!(hidden(&solid) > 0.4, "{} under a solid lid", hidden(&solid));
        assert!(
            hidden(&holes) < 0.15,
            "{} under a lid of holes",
            hidden(&holes)
        );
    }

    #[test]
    fn a_single_leaf_is_open() {
        let mut one = Proto::default();
        leaf(&mut one, Vec3::new(0.0, 3.0, 0.0), Mat3::IDENTITY, 0.1);
        let placement = ComposedPlacement {
            transform: affine(Mat3::IDENTITY, Vec3::ZERO),
            sphere: [0.0, 3.0, 0.0, 0.08],
            ..Default::default()
        };
        let sky = plant_sky(&[uncut(&one)], &[placement], ([0.0, 3.0, 0.0], 0.08));
        assert_eq!(sky.placements, [0]);
        assert!(sky.plant.iter().all(|x| x.abs() < 1e-3), "{:?}", sky.plant);
        // Nothing to measure: open.
        let none = plant_sky(&[uncut(&Proto::default())], &[placement], ([0.0; 3], 1.0));
        assert_eq!((none.placements, none.plant), (vec![0], [0.0; 4]));
    }

    /// A dense ball is dark in its middle and light at its rim, and lightens outward within a branch.
    #[test]
    fn a_dense_ball_is_dark_inside_and_light_at_its_rim() {
        let (branch, placements) = ball();
        let sky = sky_of(&branch, &placements, CROWN + BRANCH);
        let (mut inner, mut outer, mut inward) = (Vec::new(), Vec::new(), Vec::new());
        for (placement, &word) in placements.iter().zip(&sky.placements) {
            let from = Vec3::new(
                placement.sphere[0],
                placement.sphere[1],
                placement.sphere[2],
            );
            let (centre, gradient) = helio_mesh_api::unpack_crown_sky(word);
            let out = from.length() / CROWN;
            if out < 0.6 {
                inner.push(centre);
            } else if out > 0.85 {
                outer.push(centre);
            }
            if out > 0.5 {
                inward.push(-Vec3::from_array(gradient).dot(from.normalize()));
            }
        }
        let mean = |values: &[f32]| values.iter().sum::<f32>() / values.len() as f32;
        let (inner, outer, inward) = (mean(&inner), mean(&outer), mean(&inward));
        println!(
            "occlusion {inner:.3} inside, {outer:.3} at the rim, falling {inward:.3} a radius outward"
        );
        // The sky alone hides `1 - CROWN_SKY_FLOOR` of the light of a point that sees none; the
        // parts around hide more.
        assert!(inner > 0.45, "{inner} inside");
        assert!(outer < inner - 0.05, "{outer} at the rim, {inner} inside");
        assert!(inward > 0.035, "what is hidden falls outward by {inward}");
        // Lighter at its top than at its bottom.
        assert!(sky.plant[1] < 0.0, "{:?}", sky.plant);
    }

    /// The tree of placements finds what the plant's expanded triangles do, for turned, scaled and
    /// mirrored placements.
    #[test]
    fn the_placed_prototypes_block_what_the_expanded_plant_blocks() {
        let (branch, mut placements) = ball();
        for (i, placement) in placements.iter_mut().enumerate() {
            let scale = if i % 3 == 0 { -0.7 } else { 1.2 };
            for row in &mut placement.transform {
                row[0] *= scale;
                row[1] *= scale.abs();
                row[2] *= scale.abs();
            }
        }
        let whole = expanded(&branch, &placements).0;
        let prototypes = [uncut(&branch)];
        let crown = Crown::new(
            placements
                .iter()
                .filter_map(|p| Placed::new(&prototypes, p))
                .collect(),
        );
        let mut numbers = Numbers(11);
        let (mut blocked, mut differ) = (0, 0);
        for _ in 0..2000 {
            let (origin, direction) = (numbers.in_ball() * 2.5, numbers.direction());
            let wants = whole
                .intersect(origin, direction, 0.0, 1.5, u32::MAX)
                .is_some();
            blocked += usize::from(wants);
            differ += usize::from(crown.blocked(origin, direction, 1.5) != wants);
        }
        assert!((200..1800).contains(&blocked), "{blocked} of 2000 blocked");
        assert!(
            differ <= 2,
            "{differ} of 2000 rays differ (a ray through an edge may)"
        );
    }

    /// The plant's triangles, and per triangle its placement and normal.
    fn expanded(proto: &Proto, placements: &[ComposedPlacement]) -> (Bvh, Vec<(usize, Vec3)>) {
        let (mut positions, mut faces) = (Vec::new(), Vec::new());
        for (index, placement) in placements.iter().enumerate() {
            let m = &placement.transform;
            for tri in &proto.tris {
                let corners = tri.map(|i| {
                    let p = proto.verts[i as usize].p;
                    Vec3::from_array(std::array::from_fn(|r| {
                        m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3]
                    }))
                });
                positions.extend(corners);
                faces.push((
                    index,
                    (corners[1] - corners[0])
                        .cross(corners[2] - corners[0])
                        .normalize(),
                ));
            }
        }
        let indices: Vec<u32> = (0..positions.len() as u32).collect();
        (Bvh::new(&positions, &indices), faces)
    }

    /// The near plant and its impostor agree: over the surfaces parallel views from around the plant
    /// see (an atlas's texels), the occlusion the placements' fits leave is, on average, what the
    /// bake's own measures give there (part occlusion and sky rays through every triangle, in random
    /// directions of their own), and so is the proxy's.
    #[test]
    fn the_fit_s_mean_light_is_the_impostor_bake_s() {
        const VIEWS: usize = 12;
        const SIDE: usize = 24;
        // An atlas texel's: 12 rays a sample, 9 samples.
        const TEXEL_RAYS: usize = 108;
        // 6 part occlusion rays a sample and 9 samples.
        const TEXEL_PART_RAYS: usize = 54;
        let (branch, placements) = ball();
        let radius = CROWN + BRANCH;
        let sky = sky_of(&branch, &placements, radius);
        let planes: Vec<[f32; 4]> = placements
            .iter()
            .zip(&sky.placements)
            .map(|(p, &word)| crown_sky_plane(word, p.sphere, &p.transform))
            .collect();
        let (whole, faces) = expanded(&branch, &placements);
        let prototypes = [uncut(&branch)];
        let mut numbers = Numbers(23);
        let (mut count, mut baked, mut near, mut proxy, mut squares) =
            (0usize, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut parts = 0.0f64;
        for view in 0..VIEWS {
            let y = 1.0 - (2 * view + 1) as f32 / VIEWS as f32;
            let (level, around) = ((1.0 - y * y).sqrt(), view as f32 * 2.399_963);
            let towards = Vec3::new(level * around.cos(), y, level * around.sin());
            let right = if towards.y.abs() < 0.9 {
                Vec3::Y
            } else {
                Vec3::X
            }
            .cross(towards)
            .normalize();
            let up = towards.cross(right);
            for cell in 0..SIDE * SIDE {
                let across = |k: usize, r: f32| ((k as f32 + r) / SIDE as f32 * 2.0 - 1.0) * radius;
                let (x, y) = (
                    across(cell % SIDE, numbers.next()),
                    across(cell / SIDE, numbers.next()),
                );
                let origin = towards * (2.0 * radius) + right * x + up * y;
                let Some(hit) = whole.intersect(origin, -towards, 0.0, 4.0 * radius, u32::MAX)
                else {
                    continue;
                };
                let point = origin - towards * hit.t;
                let (owner, normal) = faces[hit.triangle as usize];
                let mut open = 0.0;
                for _ in 0..TEXEL_RAYS {
                    let direction = numbers.direction();
                    let off = normal * (OFF_FACE * radius).copysign(normal.dot(direction));
                    if whole
                        .intersect(point + off, direction, 0.0, REACH * radius, u32::MAX)
                        .is_none()
                    {
                        open += 1.0 + 2.0 * direction.y;
                    }
                }
                let seen_side = if normal.dot(towards) < 0.0 {
                    -normal
                } else {
                    normal
                };
                let mut unblocked = 0usize;
                for _ in 0..TEXEL_PART_RAYS {
                    let direction = (seen_side + numbers.direction()).normalize_or(seen_side);
                    let off = seen_side * (OFF_FACE * radius);
                    let reach = REFERENCE_OCCLUSION_RANGE as f32 * radius;
                    unblocked += usize::from(
                        whole
                            .intersect(point + off, direction, 0.0, reach, u32::MAX)
                            .is_none(),
                    );
                }
                let part = unblocked as f64 / TEXEL_PART_RAYS as f64;
                parts += part;
                let wants = part * f64::from(crown_sky_light(1.0 - open / TEXEL_RAYS as f32));
                let placed = Placed::new(&prototypes, &placements[owner]).expect("placed");
                // As `vg_shade.wgsl` scales a material's occlusion.
                let got = f64::from(
                    1.0 - at(planes[owner], placed.back * (point - placed.offset)).clamp(0.0, 1.0),
                );
                count += 1;
                baked += wants;
                near += got;
                proxy += f64::from(1.0 - at(sky.plant, point).clamp(0.0, 1.0));
                squares += (got - wants).powi(2);
            }
        }
        assert!(count > 1000, "{count} surfaces seen");
        let n = count as f64;
        let (baked, near, proxy, error) = (baked / n, near / n, proxy / n, (squares / n).sqrt());
        let parts = parts / n;
        println!(
            "mean light: baked {baked:.4}, near {near:.4}, proxy {proxy:.4}; {error:.4} rms a surface, parts open {parts:.4}, {count} surfaces"
        );
        assert!(baked < 0.75, "the ball hides sky: {baked}");
        assert!(parts < 0.93, "the parts hide light of each other: {parts}");
        assert!((near - baked).abs() < 0.04, "near {near}, baked {baked}");
        assert!((proxy - baked).abs() < 0.05, "proxy {proxy}, baked {baked}");
        assert!(error < 0.14, "{error} rms");
    }
}
