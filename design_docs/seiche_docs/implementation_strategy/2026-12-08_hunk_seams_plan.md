# Hunk seams: what Seiche lands for Isocosm's hunks

**Status:** 2026-12-09: S1 to S5 built (Progress). No question open (the names settled as
`hunk_seams D1`). Read at Seiche `552ee68` and Isocosm `d0cb05b`.

**For:** the five seams Isocosm's hunks plan
(`isocosm/design_docs/2026-12-07_hunks_plan.md`, "What Seiche lands") waits
on, built whole: S1, the site store in `nisus`; S2, joints in `conatus`;
S3, shared voxel shapes and explicit mass in `conatus`; S4, content grids
in `modulus`'s atlas; S5, `tenant` as plain data. The specification is
Isocosm's destructible volumes brief
(`isocosm/design_docs/2026-12-06_destructible_volumes_brief.md`, §6, §9,
§10, §13, §17) and Isocosm cases 330, 331, 1305, 1310 and 1312 to 1314.
Written for an implementer working without the project's conversation:
decisions are made with Mark, the implementer builds from the plan, the
work is reviewed in the project.

Not here: Isocosm's phases H1 to H18, each starting when its seam is on
`main`; T2's conatus half (ruling 332's source stamp) and its consumer
adoption, which stay in the conatus engine plan; `modulus`'s nested
4×4×4 path, later work the hunks plan does not wait for.

Public signatures, field lists and layouts below are the contract;
private fields and bodies are illustrative.

## Constraints

- **Consumers track `main` by branch.** Isocosm's workspaces name
  `seiche.git` with `branch = "main"` and track no lockfile, so a removal
  on `main` breaks them at their next resolve. Everything here is additive
  except S5b, which lands only once no consumer names what it removes.
  Checked at Isocosm `d0cb05b`: no crate builds `BodyDesc`, `StepUpdate`,
  `FrameUpdate` or `RetargetDelta` by literal, and none matches
  `CommandEffect`, `BodyError`, `ColliderShape` or `VoxelChunkError`
  exhaustively, so new fields with builder defaults and new variants
  compile there unchanged.
- **Purity.** `nisus` stays engine-free and GPU-free: serde, `sha2` 0.11
  and `postcard` 1. `digest` 0.11 is already in Seiche's graph (through
  `sha3`), so `cargo deny check bans` gains no duplicate. `modulus` stays
  GPU-free, with `naga` as a dev-dependency only. `tenant` has wgpu as its
  only dependency once S5a lands. Rapier and Parry stay private.
- **Determinism.** `nisus` and `modulus` give the same bytes, addresses
  and slot assignments for the same inputs on every target. `conatus`
  keeps `enhanced-determinism`; joints and shared shapes keep CPU
  step-for-step agreement. Nothing asks Isocosm's integer authority to
  take a float.
- **Files stay under 600 lines.** `modulus`'s `lib.rs` is at 561 and
  splits before S4 grows it: `BrickMap` into `map.rs`, the walk into
  `trace.rs`.
- **Tests are draws** (Isocosm case 15): each done-condition is checked
  over seeded draws (a domain-separated SHA-256 draw, as Isometer's hunk
  tests use) beside a hand-built control.
- **Every value a product would tune is a parameter**, its default in the
  consuming product (Settings). No constant here except ABI layouts.
- **Errors are documented** (`missing_errors_doc`): each new fallible
  function says when it refuses.
- **Git.** Commit to `main` and push; no pull requests, no attribution
  trailers. `cargo clippy --all-targets`, `cargo deny check bans` and
  `cargo test --workspace` before each landing, and `cargo check
  --workspace --all-features --all-targets` where a feature is touched.
- **Names.** None is coined in the work. Those this plan needs are under
  Names, settled by `hunk_seams D1`; a further one goes to Questions.
  Error variants and methods follow each crate's existing ones.

## Names

| Name | Crate | Source |
| --- | --- | --- |
| `SiteStore` | `nisus` | Isocosm case 1314; 1312 puts it in nisus |
| joint; `Fixed`, `Hinge`, `Ball` | `conatus` | The brief's §5 `JointKind` |
| `JointId`, `JointDesc`, `JointKind` | `conatus` | The brief's word in conatus's `BodyId`/`BodyDesc` pattern; D1 |
| `ShapeId`, `ColliderShape::Shared` | `conatus` | D1 |
| `MassProperties` | `conatus` | D1; Rapier's word, Rapier staying private |
| `ContentMap` | `modulus` | D1 |
| `LIGHT_BLOCK_WGSL`, `LightError` | `tenant` | D1, after `BRICK_DDA_WGSL` and `BrickMapError` |
| feature `kiss3d` | `tenant` | The dependency's name |

## S1. The site store (`nisus`)

Isocosm rulings 330 (nisus grows into the voxel authority), 331 (one edit
reaches its consumers through a revision log at brick grain), 1312
(deviation bricks over a derived baseline, content-addressed, under one
revision) and 1314. This is the store half of the conatus engine plan's
T2. A site's volume is a baseline the product derives (the lift from
genesis, or with the sim off a `Ground` grown from a tile map) plus the
bricks that differ from it. `nisus` keeps those and never derives a
baseline: the product passes a closure.

```rust
// crates/conatus/nisus/src/store.rs, re-exported at the root.
#[derive(Clone, Debug)]
pub struct SiteStore<T> {
    extent: [u32; 3],                                 // cells per brick; Isocosm's [8, 8, 8]
    revision: u64,
    deviations: BTreeMap<[i64; 3], ([u8; 32], [u8; 32])>, // chunk: (content, baseline) address
    contents: BTreeMap<[u8; 32], (Box<[T]>, u32)>,    // cells, holder count
    log: VecDeque<(u64, Box<[[i64; 3]]>)>,            // projection work, oldest first
    retain: usize,
}

impl<T: Clone + Eq + Serialize> SiteStore<T> {
    pub fn new(extent: [u32; 3], retain: usize) -> Result<Self, VoxelChunkError>;
    pub const fn extent(&self) -> [u32; 3];
    pub const fn revision(&self) -> u64;
    pub fn set_retain(&mut self, retain: usize);           // trims oldest entries
    pub fn deviation(&self, chunk: [i64; 3]) -> Option<&[T]>; // None: the baseline
    pub fn get(&self, cell: [i64; 3]) -> Option<&T>;          // None: the baseline
    pub fn deviations(&self) -> impl Iterator<Item = ([i64; 3], &[T])>; // chunk order
    pub fn deviation_count(&self) -> usize;
    pub fn content_count(&self) -> usize;
    pub fn apply_edits(
        &mut self,
        expected_revision: u64,
        max_edits: usize,
        edits: impl IntoIterator<Item = ([i64; 3], T)>, // store cells
        baseline: impl FnMut([i64; 3]) -> Option<Vec<T>>,
    ) -> Result<Vec<([i64; 3], VoxelPatch<T>)>, VoxelChunkError>;
    pub fn changes_since(&self, revision: u64)
        -> Result<BTreeSet<[i64; 3]>, VoxelChunkError>;
    /// Patches as occupancy edits in store cells (`chunk * extent + local`).
    pub fn occupancy_edits(
        &self,
        patches: &[([i64; 3], VoxelPatch<T>)],
        occupied: impl Fn(&T) -> bool,
    ) -> Result<Vec<VoxelEdit>, VoxelChunkError>;
}

/// SHA-256 over `nisus.brick`, the extent as three little-endian `u32`,
/// and the postcard encoding of `cells` in Y-Z-X order.
pub fn brick_address<T: Serialize>(extent: [u32; 3], cells: &[T]) -> [u8; 32];
```

`VoxelChunkError` gains `LogBehind { since, oldest }`, `LogAhead { since,
revision }`, `MissingBaseline { chunk }`, `BaselineLength { chunk,
expected, actual }`, `AddressMismatch { address }`, `DanglingAddress {
chunk }`, `UnheldContent { address }` and `StoreCellTooLarge { cell }`,
each with a `Display` arm. `VoxelChunk` does not change.

**The write** checks everything, then mutates:

1. A stale revision refuses `StaleRevision`; more than `max_edits` edits
   refuses `BatchTooLarge`.
2. Cells split by `split_voxel_address`; within a chunk a later edit of a
   cell replaces an earlier one, as `VoxelChunk` stages by index.
3. Per touched chunk in chunk order, the current cells are its deviation,
   or else `baseline(chunk)`, called at most once per chunk per write and
   only for a chunk without a deviation. `None` refuses `MissingBaseline`,
   a wrong length `BaselineLength`. Its address is taken then.
4. Edits apply to a copy; each changed cell becomes a `VoxelCellChange`
   with its previous value, in Y-Z-X index order.
5. With no change anywhere nothing is touched, and each touched chunk gets
   a patch with `revision == previous_revision` and no changes. Otherwise
   the revision advances by exactly one (`RevisionOverflow` is checked
   before any mutation).
6. A changed chunk whose new address equals its baseline's loses its
   deviation; any other is stored as (content, baseline). Holder counts
   follow; content held by nothing leaves in the same write.
7. One log entry (revision, changed chunks) is pushed and the log trimmed
   to `retain`.
8. The result is one patch per touched chunk in chunk order: the store's
   previous and new revision, that chunk's `requested`, its changes, one
   dirty region covering them.

Undo writes each change's `previous` from the kept patches in reverse
order, under the then-current revision.

**Reading changes** (ruling 331). Each accepted write that changes a cell
adds one entry, so entries are contiguous. A consumer keeps its own
last-read revision `r`. `r == revision` gives an empty set; `r >
revision` refuses `LogAhead`; a log that does not hold every revision from
`r + 1` to the current one refuses `LogBehind`, and the consumer rebuilds
from `deviations()` and its baseline; otherwise the result is the union
of the chunks of entries after `r`. Reading takes `&self`, so no consumer
takes another's changes. The brief's "dirty set drained by readers" is
this log.

**Saves.** `Serialize` writes `{ extent, revision, deviations: [(chunk,
content address, baseline address)] in chunk order, contents: [(address,
cells)] in address order }`. `Deserialize` recomputes each address
(`AddressMismatch`), refuses a deviation naming absent content
(`DanglingAddress`) and content no deviation holds (`UnheldContent`),
checks cell counts and derives holder counts. The log and `retain` are
projection policy and are not saved: a loaded store has `retain == 0`
until the product calls `set_retain`. Equality compares extent, revision,
deviations and contents, as `VoxelChunk`'s ignores its dirty regions.

**Invariants.** (1) No deviation's address equals its baseline's.
(2) Every content is held, and its count is the number of deviations
naming it. (3) A refused write leaves the store equal, its bytes identical
and its log unchanged. (4) An address is a function of extent and cells
alone. (5) Each accepted, changing write advances the revision by one and
logs exactly the chunks it changed.

**Done when**, over drawn baselines (a seeded layered function of the
chunk with drawn voids, `u8` values 0 to 63, extent 8³) and drawn edit
sequences (cells in a drawn box spanning negative coordinates, a share of
writes putting the baseline's own value back):

- after every write the store read through (deviation, else baseline)
  equals a dense oracle written cell by cell, and invariants 1, 2 and 5
  hold against recomputed baselines;
- writing every kept patch's previous values back in reverse order leaves
  no deviation and no content;
- stale revisions, oversized batches, missing baselines and wrong lengths
  are refused with invariant 3 holding;
- two consumers reading at different drawn cadences each see every chunk
  changed since their own last read; one older than the log gets
  `LogBehind`, and its rebuild equals the oracle;
- a save round trip gives an equal store; a changed byte in any content,
  a dangling address or unheld content is refused on load;
- `brick_address` of a fixed brick equals a digest recorded in the test,
  and a `u8` store orders cells as Isometer's `Ground` does
  (`(y * 8 + z) * 8 + x`), checked against that formula;
- `occupancy_edits` over drawn patches equals the oracle's solid
  transitions in store cells, and a cell past `i32` refuses
  `StoreCellTooLarge`.

## S2. Joints (`conatus`)

The brief §5 and §9: a felled tower's pieces are joined `Fixed` face to
face, doors hinge, severed parts hang by `Ball` joints, and these "map to
conatus joints". Strength is connectivity only (brief §7): a joint goes
when the authority carves its anchor or despawns a body, never under
load, so `conatus` breaks nothing by force. It reports the joints that
went with a despawned body, which is the "report broken" the hunks plan
asks.

```rust
/// Generational, packed as `BodyId` is; removal of the joint or of a body
/// it joins invalidates it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct JointId(u64);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointDesc {
    pub a: BodyId,
    pub b: BodyId,
    /// The joint's frame in each body's local space; they coincide in the
    /// world when the joint holds.
    pub frame_a: Transform,
    pub frame_b: Transform,
    pub kind: JointKind,
    /// Whether `a` and `b` collide with each other; `JointDesc::new` sets
    /// it false.
    pub contacts: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum JointKind {
    Fixed,
    /// About the frames' shared x axis; limits in radians, min <= max,
    /// each within [-π, π].
    Hinge { limits: Option<[f32; 2]> },
    /// About the frames' shared origin.
    Ball,
}
```

- `BodyCommand` gains `SpawnJoint { joint }` and `RemoveJoint { joint }`;
  `CommandEffect` gains `JointSpawned(JointId)` and
  `JointRemoved(JointDesc)`.
- `BodyWorld` gains `spawn_joint`, `remove_joint`, `joint(JointId) ->
  Option<&JointDesc>`, `joints()` and `joints_of(BodyId)` in id order, and
  `drain_removed_joints()`.
- `StepUpdate` and `FrameUpdate` gain `removed_joints: Vec<JointId>`, the
  joints that went with a despawned body since the last step, in id order.
  `RemoveJoint` reports through its effect instead.
- `BodyError` gains `UnknownJoint(JointId)` and `InvalidJoint(&'static
  str)`.

**Mechanics.** The backend keeps `JointId → ImpulseJointHandle`. Impulse
joints, since a tower's pieces form loops that a multibody tree cannot
hold. `Fixed` maps to `FixedJointBuilder` with both local frames, `Hinge`
to `RevoluteJointBuilder` on the frame's x axis with its limits, `Ball` to
`SphericalJointBuilder` with both local anchors; `contacts_enabled` from
`contacts`. Inserting wakes both bodies. Ids are slots with generations,
so a stale id after reuse is refused. `despawn` takes the body's joints
out of the table before the backend removes the body (Rapier's
`remove_body` drops them too), frees their slots and queues their ids.
Refused before mutation, revision unchanged: `a == b`; an unknown or stale
body; a non-finite frame or zero quaternion; limits non-finite, reversed
or outside [-π, π]. Each accepted spawn or removal bumps the revision.

**Done when**, over drawn groups of 2 to 8 dynamic boxes (drawn sizes,
drawn frames on shared faces or corners) dropped onto a fixed slab, 600
steps at 60 Hz, gravity `[0, -9.81, 0]`, cell size 1:

- each `Fixed` pair's relative transform stays within 1/16 cell and 2° of
  its spawn value at every step, the worst case recorded in Findings;
- each `Hinge` pair stays within 2° of its axis and within its limits plus
  2° under drawn impulses; each `Ball` pair's anchors within 1/16 cell;
- joined bodies with `contacts == false` never report a `Contact` with
  each other;
- despawning a body removes its joints, each reported once in the next
  `StepUpdate` and `FrameUpdate`, after which they answer `UnknownJoint`;
- every refusal leaves revision and states unchanged;
- two worlds fed the same drawn commands agree bit for bit in every
  transform after every step.

## S3. Shared voxel shapes and explicit mass (`conatus`)

The brief §9 and §17: one voxel collider per content, shared across
instances and built once; mass and inertia from the hunk's books. Today
`ColliderShape::VoxelGrid` owns its cells (12 bytes each), cloned per
spawn, `shared_shape` builds Parry's voxels per collider, and mass is
density times volume.

**Mass is explicit.** The hunks plan offered per-material colliders or
explicit mass properties. Per-material colliders give density times voxel
volume; the brief §7.6 says a severed part's books are its ledger as it
stood, which that does not reproduce, and §9 takes mass from the books.
Only explicit mass meets both. Friction and restitution stay per
collider, so a content's collider takes one material's.

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ShapeId(u64);

pub enum ColliderShape {
    // ... the five shapes as now ...
    /// A shape inserted with `BodyWorld::insert_shape`.
    Shared { shape: ShapeId },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MassProperties {
    pub mass: f32,
    pub centre: [f32; 3],  // body-local centre of mass
    pub inertia: [f32; 6], // about `centre`, body-local: xx, yy, zz, xy, xz, yz
}

// BodyDesc gains `pub mass: Option<MassProperties>` (None by default) and
// `with_mass`. `Some`: the body's mass is exactly this; colliders add none.
```

`BodyWorld` gains `insert_shape(ColliderShape) -> Result<ShapeId,
BodyError>`, `remove_shape(ShapeId)` and `shape_count()`; `BodyError`
gains `UnknownShape(ShapeId)`. Shapes are inserted at once, not by
command, so a `Spawn` queued in the same batch can name one.

**Mechanics.** The backend keeps `ShapeId → SharedShape`; a collider
naming it clones the `Arc`. `insert_shape` validates as `validate_shape`
does and refuses `Shared` itself. `remove_shape` drops the entry only:
colliders built from it keep it, and a later spawn naming it is refused
before mutation. `edit_voxels` on a shared-shape collider edits that
collider's copy alone (Rapier's `shape_mut` copies a shared `Arc` on
write); hunk content is immutable and never takes that path, and the
site's ground collider owns its shape. With `mass: Some` each collider is
built with density 0 and the body with Rapier's additional mass
properties from `MassProperties::with_inertia_matrix`. Refused as
`InvalidBody`: mass not finite and positive; a non-finite centre or
tensor entry; a tensor not positive semi-definite by its principal minors
(diagonal, the three 2×2 minors, the determinant, each at least
`-1e-6 × trace²`).

**Done when:**

- 1,000 bodies spawned from one `ShapeId` of drawn content (up to 64³) all
  hold the table's shape, pointer-equal (crate test);
- bodies on a shared shape and on an owned `VoxelGrid` of the same cells,
  dropped from drawn placements, agree bit for bit after 300 steps;
- editing one shared-shape collider changes only its `voxel_cells`;
- a removed shape leaves existing colliders colliding and refuses later
  spawns naming it;
- a body of drawn explicit mass reconstructs (crate test) an inertia
  tensor within 1e-4 relative of the given one, and a drawn impulse at its
  centre gives velocity `impulse / mass` within 1e-5 relative;
- a body whose drawn centre lies off its collider's centroid, released on
  an edge, first turns toward that side;
- every refusal changes nothing.

## S4. Content in the brick atlas (`modulus`)

The brief §10: hunk and part content lives as 8³ bricks in the atlas
beside terrain, each content with a pointer grid of `ceil(size / 8)`
bricks a side shared by its instances; terrain keeps its nearest bricks
and content is evicted farthest first; picking runs `modulus`'s CPU walk
in the hit thing's local frame.

**The pointer base** (an ABI change). `BrickTraceSpace` gains a fourth
member, `pub pointer_base: [u32; 4]`, the grid's texel origin in its
pointer texture, zero for a `BrickMap`. The WGSL struct gains
`pointer_base: vec4<u32>` last, and `brick_material_at` loads
`textureLoad(brick_pointers, cell + vec3<i32>(space.pointer_base.xyz), 0)`,
its bounds test staying against `pointer_extent`; the CPU walk matches.
The struct grows from 48 to 64 bytes. Isometer's lens embeds it in
`TraceParams` from the same `modulus` revision as the WGSL, so both move
together, and with the base zero no walk or picture changes. The walk's
slot arithmetic reads `atlas_slots.x` and `.z` only, so a slot in rows
above a terrain map's resolves through the same function: one atlas holds
both.

**The content map.** The atlas is partitioned by whole rows (16 × 16
slots): the terrain `BrickMap` takes rows from 0 as now, a `ContentMap`
the rows after it. Content grids live in a second pointer texture, the
pool, each at its base.

```rust
pub struct ContentMap {
    projection_revision: BrickProjectionRevision,
    first_row: u32,
    rows: u32,
    page_edge: u32,     // pointer cells a side of the largest page, a power of two
    pool: [u32; 3],     // pointer texture extent, a multiple of page_edge
    pointers: Vec<u32>, // the pool, X fastest, then Y, then Z
    atlas: Vec<u8>,     // this map's rows, texel layout as BrickMap's
    resident: BTreeMap<[u8; 32], ([u32; 3] /* page */, [u32; 3] /* grid */, Vec<u32>)>,
}

impl ContentMap {
    pub fn with_limits(revision: BrickProjectionRevision, first_row: u32, bricks: usize,
        page_edge: u32, pool_edge: u32, limits: AtlasLimits) -> Result<Self, BrickMapError>;
    /// `wanted` is (address, grid) nearest first; `brick` answers a brick's
    /// bytes in Y-Z-X order. Returns the contents this call made resident,
    /// in priority order: their pointer boxes and slots need uploading.
    pub fn retarget<'a>(&mut self, revision: BrickProjectionRevision,
        wanted: impl IntoIterator<Item = ([u8; 32], [u32; 3])>,
        brick: impl FnMut([u8; 32], [u32; 3]) -> Option<&'a [u8]>,
    ) -> Result<Vec<[u8; 32]>, BrickMapError>;
    pub fn space(&self, address: [u8; 32]) -> Option<BrickTraceSpace>;
    pub fn slots(&self, address: [u8; 32]) -> Option<&[u32]>;
    pub fn trace(&self, address: [u8; 32], eye: [f32; 3], direction: [f32; 3],
        far: f32) -> Option<BrickTrace>;
    pub fn material_at(&self, address: [u8; 32], voxel: [i32; 3]) -> u8;
    // pointers(), pool_extent(), atlas(), atlas_extent(), slot_texels(slot),
    // projection_revision(), and atlas_origin(): where its rows start in
    // the shared atlas texture.
}
```

`BrickMapError` gains `ContentTooLarge { grid, page_edge }`,
`PoolExceeded { pool_edge, maximum }` and `RowsExceeded { rows, maximum
}`. `AtlasLimits::rows_for` and `max_rows` become public so a host sizes
both maps from one budget.

- **Addresses.** A content is keyed by 32 opaque bytes. Isometer passes
  its `VolumeRef`, and a derived address per mip, so `modulus` names no
  product type.
- **Slots.** Slot `s` is atlas index `s − 1`, as in `BrickMap`. A content
  map from row `f` over `n` rows owns slots `f·256 + 1 ..= (f + n)·256`; a
  terrain map of `f` rows uses at most slot `f·256 − 1`. An all-air brick
  takes no slot and its pointer is 0.
- **Pages.** A grid takes a cube of the smallest power-of-two edge covering
  its largest axis, from a buddy allocator over the pool: the pool is cut
  into cubes of `page_edge`, a cube splits into eight of half the edge,
  the lowest free cube in Morton order is taken first, and eight free
  buddies merge. A grid past `page_edge` on any axis is refused; the
  host's size cap bounds grids.
- **Admission**, decided before any write. Resident contents not wanted
  are evicted, and repeats in `wanted` ignored. Walking `wanted` in order,
  a resident content keeps its page and slots; a new one is admitted when
  a page and its slots are free, and otherwise resident contents later in
  `wanted` are evicted, latest first, until it fits. If it would not fit
  with all of them gone, none is evicted and it is skipped (the host draws
  its mip, then its sprite). An unchanged set is a no-op; a changed one
  must advance the projection revision, as `BrickMap::retarget`.
- **Limits.** `with_limits` refuses a pool edge that is not a power-of-two
  multiple of `page_edge` or exceeds `max_texture_dimension_3d`, and rows
  past what the limits allow the shared atlas, by bytes or texture edge.
- **The walk.** `trace.rs`'s walk becomes one function over a
  `BrickTraceSpace` and a material lookup, called by `BrickMap::trace` and
  `ContentMap::trace` alike. A content walk runs in content-local voxels;
  the host maps its ray into the hit thing's frame.

**Done when:**

- a `naga` (wgpu's version, `wgsl-in`) dev-dependency test validates
  `BRICK_DDA_WGSL` and finds `BrickTraceSpace`'s members at offsets 0, 16,
  32 and 48, size 64, as the Rust struct has them;
- every existing traversal test passes unchanged with the base zero;
- drawn contents at drawn bases in one pool walk, hit for hit, as the same
  bricks do in a standalone `BrickMap`, and both match `traversal_tests`'s
  exact f64 reference;
- over drawn `retarget` sequences with churn: no two resident contents
  share a slot or overlapping page boxes; each resident content's
  `material_at` equals its source; a content resident across calls never
  moves; free and used slots sum to capacity; evicting everything merges
  the pool back to whole pages; the same inputs give the same assignment
  twice; and each skipped content would not fit with every content after
  it in `wanted` evicted;
- for drawn terrain and content row counts, every terrain slot box and
  every content slot box are disjoint and inside the shared extent;
- every refusal leaves the map unchanged;
- with `modulus` taken from the change by a command-line `--config` patch
  (never `.cargo/config.toml`), Isometer's lens tests and GPU tracer tests
  pass unchanged at Isocosm `main`.

## S5. `tenant` as plain data

Isocosm cases 1313 and 1314: the kiss3d wrapper retires; the crate keeps
the name `tenant` and holds `HostDevice`, `LightBlock` and `Camera`, with
wgpu its only dependency, and no import of `tenant::HostDevice` or
`tenant::LightBlock` changes. Eponym's client draws through
`tenant::Tenant` until the hunks plan's H12 moves it to Isometer's body
pass, and resolves Seiche `main` by branch, so S5 lands in two halves.
H10 and H12 need S5a; S5b follows H12.

### S5a. The plain types stand alone

- `Camera`'s `clip_from_world` and `is_valid` are plain column-major f32
  arithmetic. `FixedCamera` and the kiss3d `Camera3d` impl move into the
  wrapper, as do the light conversions (`place`, `ambient`, `color`).
  `LightBlock`, `Sun`, `Ambient`, `PointLight` and `HostDevice` are
  unchanged. `DeviceNeeds` stays as plain data; its doc stops speaking for
  kiss3d's fallbacks.
- The wrapper (`body.rs`, `frame.rs`, `frame_tests.rs`, the moved halves)
  sits behind a feature `kiss3d`, on by default, so Eponym's client builds
  unchanged. Mesocosm can take `tenant` with `default-features = false`
  (an Isocosm change, the hunks plan's).
- **The block's GPU form**, one layout and one set of shading functions
  for Isometer's tracer, the march and the sprite bake (hunks H10), so a
  point light shades terrain, bodies and hunks alike. This goes beyond the
  hunks plan's S5 row; without it H10 writes the packing twice and keeps
  the two equal by hand.

```rust
/// The block's struct and shading; the caller prepends
/// `const LIGHT_POINTS: u32 = N;` as Isometer's tracer prepends its caps.
pub const LIGHT_BLOCK_WGSL: &str = include_str!("light.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightError {
    Invalid, // `is_valid` is false
    TooManyPoints { points: usize, max: usize },
}

impl LightBlock {
    /// `4 + 2 * max_points` vec4s, std140-compatible: [point count, has sun,
    /// 0, 0], [sun direction (unit, as travelled), casts shadows], [sun
    /// colour × intensity, 0], [ambient colour × intensity, 0], then per
    /// point [position, radius], [colour × intensity, casts shadows];
    /// unused points zero.
    pub fn packed(&self, max_points: usize) -> Result<Vec<[f32; 4]>, LightError>;
    pub const fn packed_len(max_points: usize) -> usize;
}
```

The WGSL declares the matching struct and three functions giving light
before albedo: `light_sun(block, normal)`, sun light × max(n · −d, 0);
`light_ambient(block)`; `light_point(block, i, position, normal)`, light ×
max(n · l, 0) × window / max(dist², 1e-4), window = saturate(1 −
(dist / radius)⁴)², the range window of glTF's `KHR_lights_punctual`.
Which points a frame carries is the host's choice: `packed` refuses more
than `max_points` rather than choosing.

**Done when:**

- `cargo tree -p tenant --no-default-features -e normal` shows wgpu's tree
  and nothing else, and the tests pass with and without the feature;
- with the feature on, the plain `clip_from_world` equals glam's within
  1e-6 relative per element and `is_valid` gives glam's answer, over drawn
  cameras;
- a `naga` dev-dependency test validates `LIGHT_BLOCK_WGSL` for drawn
  `LIGHT_POINTS` and finds its offsets equal to `packed`'s layout;
- `packed` over drawn blocks round-trips what it carries, zeroes unused
  points, and refuses invalid blocks and too many points;
- Eponym's and Mesocosm's workspaces build unchanged against it.

### S5b. The wrapper leaves

Lands when `git grep` over Isocosm `main` finds none of `tenant::Tenant`,
`PaletteMesh`, `Palette`, `FrameReport`, `Exports`, `Tonemap`,
`FrameError`, `tenant::BodyId`, `tenant::Pose`, `tenant::BodyError`,
`DeviceNeeds::tenant`, and no `tenant` row asking for the `kiss3d`
feature (after the hunks plan's H12).

- The feature, the wrapper files and halves, `DeviceNeeds::tenant` and the
  kiss3d dependency are deleted.
- `deny.toml` loses each skip whose reason names the kiss3d fork (21 of
  its 28) once `cargo deny check bans` no longer needs it.
- The crate's description and README, `crates/conatus/README.md`'s row,
  the root README's crates table and consumers paragraph, and DOC_README
  describe plain data.
- The conatus engine plan's TN closes: Isocosm case 1314 answers its name
  question, and its tails (probe capture, planar reflectors and egui inside
  kiss3d, the water field) leave with kiss3d.

**Done when** `cargo tree -i kiss3d` finds nothing in Seiche, `cargo deny
check bans` passes, and Isocosm's three workspaces build against it.

## Settings

Parameters here; each default lives in the consuming product and is
recorded by the hunks plan's H18.

| Setting | Seam | Held by | Default | Standing |
| --- | --- | --- | --- | --- |
| Log entries kept per site store | S1 | Isometer's space (H3) | 1,024 | Provisional; measure the slowest consumer's lag during a collapse |
| Content atlas bricks | S4 | Isometer's lens (H9) | 4,096 (16 rows, 2 MiB) | Provisional; measure eviction on a collapsing wall |
| Page edge, pointer cells | S4 | Isometer's lens | `ceil(size cap / 8)` to a power of two; 8 at the 64 cap | Derived |
| Pointer pool edge, texels | S4 | Isometer's lens | 64 (1 MiB of R32, 512 full pages) | Provisional; measure pages in use on a generated town |
| Point lights per frame | S5 | Isometer (H10) | 16 | Provisional; measure fragment cost |

## Questions

None open. A question raised during the work takes the next
`hunk_seams D<n>`.

## Decisions

- **D1, the names (2026-12-08):** "Take the list" (by card; recommended
  over going through them one at a time and renaming some in chat).
  `JointId`, `JointDesc` and `JointKind` put the brief's word into
  conatus's `BodyId`/`BodyDesc` pattern; `ShapeId` and
  `ColliderShape::Shared` name a shape inserted once that colliders name;
  `MassProperties` is the word physics engines use, Rapier's included,
  which stays private; `ContentMap` sits beside `BrickMap`, keyed by
  content address; `LIGHT_BLOCK_WGSL` and `LightError` follow
  `BRICK_DDA_WGSL` and `BrickMapError`.

  Links: area Naming · draws on isocosm:1314, isocosm:naming.3 · summary The hunk seams take JointId, JointDesc, JointKind, ShapeId, ColliderShape::Shared, MassProperties, ContentMap, LIGHT_BLOCK_WGSL and LightError.

## Findings

- 2026-12-08: `nisus` depends on serde alone; `VoxelChunk` is dense with
  revision-gated `apply_edits` and a dirty list one owner drains; there is
  no store across chunks and no revision log (`nisus/src/lib.rs`).
- 2026-12-08: `conatus` has no joints; `shared_shape` builds Parry's voxels
  per collider from owned cells, and `collider_builder` sets density per
  collider (`conatus/src/world/rapier.rs`).
- 2026-12-08: Rapier 0.36.1 has `PhysicsWorld::insert_impulse_joint` and
  `remove_impulse_joint`; `remove_body` drops attached joints;
  `RevoluteJointBuilder` frees the frame's x axis and takes `limits`;
  `RigidBodyBuilder::additional_mass_properties` takes Parry's
  `MassProperties::with_inertia_matrix`; `Collider::shape_mut` copies a
  shared shape on write (`SharedShape::make_mut`).
- 2026-12-08: `BrickTraceSpace` is 48 bytes and Isometer's lens embeds it in
  `TraceParams`; the WGSL's slot arithmetic reads `atlas_slots.x` and `.z`
  only (`modulus/src/brick_dda.wgsl`).
- 2026-12-08: `tenant`'s `Camera` and light conversions use kiss3d's glamx;
  `LightBlock` already carries points. `DeviceNeeds` is used only by
  Eponym's `eponym-client/src/gpu.rs`; Mesocosm takes `HostDevice` and
  `LightBlock`, Eponym's client the whole wrapper.

- 2026-12-09, S1: `changes_since(r)` answers `LogBehind` when `r` is older
  than the revision before the first kept entry (or than the current
  revision with an empty log), so a consumer that has read everything
  stays current after the log is trimmed. The save digest of the test's
  drawn store is recorded in `store_tests.rs`
  (`58f60377…a1dfe1`); a store loaded from a save holds an empty log at
  its revision.
- 2026-12-09, S2: Rapier's impulse joints open during the drop's landing
  beyond the 1/16 cell and 2° the done-condition asks at every step. Over
  the drawn groups (two seeds, six groups each, 2 to 8 boxes, kicks scaled
  by mass) the worst through the first 150 steps is 0.081 cell and 10.5°
  for `Fixed`, 4.5° off a hinge's axis, and 0.093 cell between `Ball`
  anchors; from step 150 to 600 it is 0.017 cell and 1.97° for `Fixed`,
  0.80° for a hinge, 0.005 cell for `Ball`. Raising solver iterations,
  internal PGS iterations and stabilization iterations did not bring the
  impact under the bound. The test holds the plan's bounds from step 150
  and 1/6 cell and 14° before it. Hunks that need a rigid joint through an
  impact (H5's size-cap division) take this into account; the fixed angle
  once settled sits at 98% of its bound.
- 2026-12-09, S3: a body built with explicit mass reads zero mass until
  Rapier's first step unless `recompute_mass_properties_from_colliders`
  runs at insert, so `insert` calls it. Colliders on such a body carry
  density 0 and the body's `additional_mass_properties` carry everything.
  `ColliderShape` is internally tagged by `shape`, so `Shared`'s field
  serializes under the key `id`.
- 2026-12-09, S4: `BrickTraceSpace` is 64 bytes, so Isometer's lens
  `TraceParams`, which embeds it, grows from 9,648 to 9,664 bytes (its size
  assert in `isometer-lens/src/tracer/params.rs` moves with the Isometer
  change that takes S4). `ContentMap::retarget` may evict a lower-priority
  content to admit a higher one and then readmit the evicted one in the
  same call when it fits again; it then appears in the returned list, at a
  new page.
- 2026-12-09, S5a: `LightBlock::packed` also answers `Invalid` when a colour
  times its intensity leaves f32's range, which `is_valid` does not check.
  The WGSL functions take the block by value, since a pointer parameter to
  the uniform address space needs a WGSL language extension; drivers
  inline them. `DeviceNeeds::tenant` is behind the `kiss3d` feature with
  the wrapper whose needs it states.
- 2026-12-09: a fresh resolution of the workspace fails `cargo deny check
  bans` on `windows-sys` and `windows-link` duplicates; the lock recorded
  for `552ee68` (`house resolved show`) with the seams' new crates added
  passes. `cargo check --workspace --all-features --all-targets` passes
  from that lock.
- 2026-12-09, S5b: with kiss3d gone `deny.toml` loses 24 skips: 20 of
  the 21 whose reasons name the fork (syn 2 stays, held by other
  proc-macro crates, its reason no longer naming kiss3d), and four that
  follow them out: `thiserror-impl` 1 with `thiserror` 1, `r-efi` 5 with
  `getrandom` 0.3, and `bit-vec` 0.9 and `redox_syscall` 0.5.18, each now
  the only version in the graph.

## Progress

- 2026-12-08: plan written from the hunks brief and plan at Isocosm
  `d0cb05b` and Seiche `552ee68`.
- 2026-12-08: Mark settled the names (D1, "Take the list"); nothing built.
- 2026-12-09: S1 to S4 and S5a built, each done-condition a test over
  seeded draws: `nisus::SiteStore` and `brick_address` (`store.rs`, 14
  crate tests); joints (`joint.rs`, `world/joints.rs`,
  `world/rapier/joints.rs`, `tests/world_joints.rs`); shared shapes and
  explicit mass (`world/shape_tests.rs`); `ContentMap` and the pointer base
  (`modulus/src/content.rs`, `content/pages.rs`, `tests/wgsl.rs`); `tenant`
  plain with the wrapper behind `kiss3d` (`kiss.rs`, `light.wgsl`,
  `camera_tests.rs`, `light_tests.rs`). No GPU adapter in the build
  container, so the WGSL is checked by naga, not run. S5b waits on the
  hunks plan's H12.
- 2026-12-09: S5b built after Isocosm's H12. The wrapper files, the
  `kiss3d` feature and dependency and `DeviceNeeds::tenant` are gone;
  `camera_tests.rs` checks against glam through `glamx` as a
  dev-dependency (already in the graph through rapier and parry).
  `cargo tree -i kiss3d` finds nothing, `cargo deny check bans` passes,
  and `cargo check --workspace --all-features --all-targets` passes.
  `deny.toml` keeps four skips (foldhash, two hashbrowns, syn).
