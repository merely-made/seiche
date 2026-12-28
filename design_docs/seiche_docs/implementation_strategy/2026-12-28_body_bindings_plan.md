# Body bindings: a product's keys against Conatus bodies

**Status:** 2026-12-28: plan, approved to build (`body_bindings D1`).
Nothing built and no question open. Read at
Seiche `750ecc6` and Isocosm `ee52adf`.

**For:** phase BB of the [Conatus engine plan](2026-10-28_conatus_engine_plan.md),
Isocosm's BO13: one module in `conatus` that keeps a product's own key
against each body standing for it, and turns accepted state into body
changes. Isocosm rulings 346 to 352 set its shape; the design behind them
is `isocosm/mesocosm/design_docs/archive_docs/2026-10-28/2026-09-26_body_binding_plan.md`
§4 and §6. That shape was written before Conatus had joints, shared shapes,
explicit mass or keyed transfer, so this plan restates it against the crate
as it is now. Written for an implementer working without the project's
conversation: the implementer builds from the plan and the work is reviewed
in the project.

Not here: Isocosm's adoption, which is BO14 of
`isocosm/mesocosm/design_docs/2026-10-28_bodies_plan.md` and starts when B1
is on `main`; terrain (T2); bodies jointed and driven by muscle (Isocosm's
BO17), which need this table and add no requirement to it here.

Signatures below are the contract; private fields and bodies are
illustrative.

## Constraints

- **Bodies only, on the caller's world** (349). Each call borrows the
  caller's `BodyWorld`; an `Engine` lends one through `bodies_mut`. The
  module holds no world, terrain, clock or joint.
- **T2 is not a prerequisite.** The terrain collider shares the world and is
  never in the table. T2's store half, source stamps and coverage are built;
  its adoption by the products is open and proceeds on its own.
- **Accepted state only.** Authorized product code calls it with state its
  authority has already accepted. It takes no intent.
- **Nothing durable.** The table is rebuilt from accepted state. It derives
  neither `Serialize` nor `Deserialize`, and no `BodyId` leaves it in a
  saved form.
- **No product type, no new dependency.** The key is generic. The module
  sits behind the existing `bodies` feature.
- **Additive on `main`.** Isocosm's workspaces follow `main` by branch.
- **House rules.** Files under 600 lines; no comments in Rust sources, and
  each new source file is listed in `SOURCE-NOTICES.md` under Notice 1;
  tests are seeded draws beside a hand-built control. Commit to `main`, no
  pull request, no attribution trailers. Before landing: `cargo clippy
  --all-targets`, `cargo deny check bans`, `cargo test --workspace` and
  `cargo check --workspace --all-features --all-targets`.

## Names

Working names, which Mark has not ruled on and can rename. Build under them.

| Name | What it is | From |
| --- | --- | --- |
| `BodyBindings` | The table | The placeholder of the 2026-09-26 shape |
| `BindingChanges` | What one update did, by key | The shape's `Changes`, too vague at the crate root |
| `BindingError` | Why an update was refused | The shape; follows `BodyError` |

The shape's fourth type, `BodySpec`, is dropped: `BodyDesc` already carries
everything it held, plus kind, mass and velocity. Module and file:
`bindings`.

## B1. The table

```rust
// crates/conatus/conatus/src/bindings.rs, re-exported at the root.
pub struct BodyBindings<K> {
    bodies: BTreeMap<K, Bound>,
    keys: BTreeMap<BodyId, K>,
}

struct Bound {
    body: BodyId,
    shape: u64,
    accepted: Transform, // as the caller gave it
    placed: Transform,   // as the world read it back
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindingChanges<K> {
    pub spawned: Vec<K>, // new keys and respawned ones
    pub moved: Vec<K>,
    pub removed: Vec<K>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum BindingError<K> {
    DuplicateKey(K),
    LostBody { key: K, body: BodyId },
    Body { key: K, error: BodyError },
}

impl<K: Ord + Clone> BodyBindings<K> {
    pub fn new() -> Self;
    pub fn reconcile(
        &mut self,
        world: &mut BodyWorld,
        accepted: impl IntoIterator<Item = (K, u64, BodyDesc)>, // key, shape revision, body
    ) -> Result<BindingChanges<K>, BindingError<K>>;
    pub fn set(
        &mut self,
        world: &mut BodyWorld,
        key: K,
        shape: u64,
        desc: BodyDesc,
    ) -> Result<BindingChanges<K>, BindingError<K>>;
    pub fn remove(
        &mut self,
        world: &mut BodyWorld,
        key: &K,
    ) -> Result<Option<BodyState>, BindingError<K>>;
    pub fn body(&self, key: &K) -> Option<BodyId>;
    pub fn shape(&self, key: &K) -> Option<u64>;
    pub fn key(&self, body: BodyId) -> Option<&K>;
    pub fn iter(&self) -> impl Iterator<Item = (&K, BodyId)>;
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
}
```

`Default` is hand-written so it asks nothing of `K`. `BindingError`
implements `Display` and `Error` for `K: Debug`.

**The shape revision** is the caller's number for everything in `BodyDesc`
except `transform` and `velocity`: kind, colliders, mass, damping, gravity
scale and continuous collision. The module never compares two descriptions.
A caller that changes one of these without changing the number keeps the old
body; that is the caller's error and is not detected.

**`reconcile`** takes the whole accepted set. For each key:

| The key is | Its shape revision | Its pose | What happens |
| --- | --- | --- | --- |
| New | any | any | Spawn |
| Bound | changed | any | Despawn, then spawn from the new `BodyDesc` |
| Bound | same | differs from `accepted` | `set_transform` with `wake`; the id stays (351) |
| Bound | same | equals `accepted` | Nothing |
| Bound and absent from the set | | | Despawn |

The pose is compared with the last accepted one, not with where the body is
now. A falling piece that physics has carried away from its accepted pose is
therefore left falling when some other key changes. Equality is exact: the
caller lowers the same accepted state to the same floats.

**`set`** says this one key changed. It follows the same table, except that
with the same shape revision it does nothing only if the pose equals
`accepted` and the body still stands at `placed`. Setting a body back to its
accepted pose after physics moved it therefore does move it. `placed` is
needed because the world normalizes a rotation when it stores it, so what it
reads back can differ from what the caller gave. In both calls `accepted`
becomes the given pose, `placed` the world's reading of it, and a moved body
keeps its velocity.

**`remove`** despawns the key's body and returns its last state, or `None`
for a key not in the table.

**Order.** Checks come first, in full: duplicate keys; then every bound body
still in the world, else `LostBody`; then each description to be spawned and
each pose to be set. Only then does the world change: removals, then moves
and spawns, each in key order, so the ids do not depend on the order the
caller listed them. The table is updated after each world call, so it always
names exactly the bodies the world holds.

Checking a description before spawning needs what `spawn` already does
(`validate_body`, then `ensure_shape` for each shared collider). Move those
lines into a crate-private `BodyWorld::check` that `spawn` calls too, rather
than writing them twice. `validate_transform` widens to `pub(crate)`.

**A body despawned behind the table.** `reconcile` and `set` refuse with
`LostBody` and change nothing. `remove` on that key also returns `LostBody`,
and drops the entry, so the caller can recover without discarding the table.

**Queries.** Each call that changed anything ends with one
`refresh_queries` (352), so a caller cannot forget it.

**Joints and shared shapes stay the caller's.** Despawning a body drops its
joints, which the world reports in `removed_joints`; a caller that joints
bodies puts them back for every key in `spawned`. A shared `ShapeId` is
released by the caller after the update that stopped using it.

**Driving a body between admissions** goes through `body()` and Conatus's own
calls (`set_next_kinematic_transform`, forces, velocity). The table does not
wrap them.

**Several bodies for one source** use a compound key such as `(source,
part)`.

**Done when**, in `tests/bindings.rs` (registered with `required-features =
["bodies"]`), over at least 64 seeds, each a drawn sequence of accepted sets
mixing fixed, dynamic and kinematic bodies, shared shapes and explicit mass:

1. A `reconcile` on an empty table and a new world, and the same history
   applied through `set` and `remove`, give the same keys, shape revisions
   and body states (all of `BodyState` but the id), and the same nearest
   distance for a drawn set of rays, with the same key where one body alone
   is nearest.
2. The same set listed in a shuffled order gives the same ids.
3. A moved key keeps its `BodyId`; a changed shape revision gives a new one.
4. A key removed and added back never resolves to its old body, and an old
   `BodyId`, including one whose slot was reused, resolves to no key.
5. A duplicate key, a lost body, a non-finite pose and an unknown shared
   shape are each refused, with the world's revision and the table unchanged
   (`remove` on a lost body excepted, as above).
6. After stepping a world with falling bodies, a `reconcile` that changes one
   other key leaves every falling body's state bit for bit as it was; `set`
   on one of them puts it at the given pose with its velocity kept.
7. Setting a key twice with the same revision and pose reports no change the
   second time, for drawn rotations that are not unit length.
8. After any update, a ray finds the new pose with no step taken and
   `tick()` unchanged.
9. `key()` of a terrain body spawned beside the table is `None`, and no call
   despawns it.
10. A respawned body's joint appears in `removed_joints` and its key in
   `spawned`.

One control for each of 1, 4 and 6 is a deliberate break, checked by hand
and recorded in the receipts: skip the respawn; leave the reverse entry on
removal; compare `reconcile`'s poses with the world instead of `accepted`.
Each must fail its test.

And: the crate's normal dependencies are unchanged (`cargo tree -p conatus
-e normal --depth 1`), and the engine plan's BB, its body-bindings constraint and
`design_docs/DOC_README.md` say built in the same change.

## B2. Adoption

Isocosm's BO14, once B1 is on `main`: the shared tactile adapter
(`isocosm/shared/isometer/crates/isometer-tactile`) keeps creatures and loose
pieces in one `BodyBindings`. B1 is not finished work until something a
product runs goes through it; the loose pieces are that path today
(`cosmograph-host/src/drive/hunks/region.rs`).

- Done when: BO14's done-condition holds and this plan's Progress names the
  Isocosm commit.

## Follow-ons, not in B1

- **Reporting a hit.** Isocosm's creatures join its loose pieces in the solver
  after B2, and need to know how hard two bodies met. The contract for
  `StepUpdate::impacts` and `BodyWorld::set_pair_response`, and a fall that
  goes through voxel ground, are F2 of
  `isocosm/design_docs/2026-12-28_falling_debris_plan.md`. It is built here,
  after or beside B1, and asks nothing of the table.
- **Keeping the table across a world change.** `transfer_group` moves a keyed
  group between worlds and mints new ids, so the old table then reports
  `LostBody`; `change_frame` moves every body and leaves the accepted poses
  in the old frame. Until a caller needs either, it empties the old table
  with `remove`, and reconciles a new table over the target world only where
  that world does not already hold the bodies. The retained neighbourhoods
  of the [local spatial work plan](2026-12-20_local_spatial_work_plan.md)
  need a transfer that carries the table with the group; that is a change to
  this module and is planned there first.

## Questions

None open. A question raised during the work takes the next `body_bindings
D<n>`.

## Decisions

- **D1, build the binding module (2026-12-28):** "I say yes." Mark, on being
  told that BO13 records which physics body belongs to which creature or
  token, that ruling 346 builds it when he says, and that the jointed bodies
  of BO17 come after it. Read as the build word for the module and its
  adoption in the shared adapter.

  Links: area Stack and engine · draws on isocosm:346, isocosm:348, isocosm:349, isocosm:350, isocosm:351, isocosm:352 · summary The body binding module is approved to build in Conatus, then adopted by Isocosm's shared tactile adapter.

## Findings

- 2026-12-28: `pose` in `world/rapier.rs` normalizes a rotation on the way in,
  so `BodyState::transform` is not always the transform that was set.
- 2026-12-28: Conatus left Mere for this repository on 2026-11-07, so ruling
  348's "mere's conatus" is this crate.
- 2026-12-28: no product table is left to merge. Isocosm's `TactileWorld`
  moved to `isometer-tactile`, which every host shares. It keeps two maps,
  creatures by `u64` and loose pieces by `HunkId`, and names a ray hit by
  scanning both. Only its tests set a creature body; the pieces run in play.
- 2026-12-28: `spawn` checks a description, shared shapes included, before it
  changes anything (`world/bodies.rs`), and `despawn` fails only for an
  unknown body. With the checks made first, no refusal can arrive partway
  through an update.
- 2026-12-28: `transfer_group` (`world/transfer.rs`) already takes and returns
  a `BTreeMap<K, BodyId>`.

## Progress

- 2026-12-28: plan written. Nothing built.
