# Local spatial work for a large editable world

**Status:** 2026-12-27, in progress. This is the Seiche side of the games work.
The [Conatus engine plan](2026-10-28_conatus_engine_plan.md) sets authority
and adoption rules. [Hunk seams](2026-12-08_hunk_seams_plan.md) S1–S5 are
built foundations, not the end state.

## What to replace

Cost should follow changed ground, possible interactions and data still
in use. A moving body should pay for the ground it can reach. It should
neither buy a fresh physics world each step nor load an entire site. A
reader should hold an immutable view without copying every previous edit.
A camera should be able to request a different picture without changing
the answer to a physical query.

| Retire from the repeated path | Keep | Replace it with |
|---|---|---|
| Clone all deviation maps and filter every changed brick to read a window | Nisus baseline, content identity, atomic edits, independent readers | Shared spatial roots, range reads, scoped change tracking |
| Recreate local colliders at every move, or build them for an entire site | Conatus body worlds, private Rapier, shape sharing and query refresh | Retained contact neighbourhoods with explicit coverage and a source stamp |
| Download every work plane to decide what changed | Borrowed device, resident views and exact integer rules | Atomic publication of a plane bundle and compact results for admission |
| A dense brick slot for every nonempty near brick | Modulus local traversal and device limits as data | Typed page references with uniform and packed representations and a dense escape |

These are feature targets, not a build order. The site, collision neighbourhood,
affected material and visible page can overlap without sharing a partition.
The same ground can participate in several contacts and views without any
of them owning it.

## Constraints and decisions

- Apply Isocosm Stack 5–9 and 15 in `isocosm/design_docs/doctrine.md`.
  Isometer supplies native addresses, substrate, topology and picking.
  Cosmograph admits outcomes and owns accounts, tick order and saves.
  Conatus advances local spatial state. It cannot decide whether a limb is
  lost or a door is locked. A proposal must retain enough identity for the
  caller to resolve those consequences.
- Apply `isocosm/design_docs/2026-12-20_isometer_landscape_plan.md`
  D1–D4. A playable span of 2³⁰ cells per axis does not require any one
  allocation or floating-point frame to cover it. Isometer protects
  examined ground and coarse coverage, drops middle detail first and reports
  a shortage. Seiche reports actual and required allocations. Vegetation
  can change cover independently of rigid collision. The shared 3D look
  belongs to the scene across cameras. Tenant supplies plain device, camera
  and light data, not an art direction.
- Apply `isocosm/design_docs/2026-12-07_hunks_plan.md` D12 and H22.
  The host decides what is at stake. Conatus must expose the coverage,
  time interval and limitations of a proposal. It never takes a viewer
  list to select the physical law.
- Retain Conatus BB's explicit authorization boundary for generic product
  bindings. Use product-owned matching where it already lives. Neither a
  new public solver interface nor a Nexus port fixes a wasteful caller.
  Compare backends on the same retained workload if the engine plan's
  NX condition is met. The records below specify proposed semantics, not
  public type names or stable cross-product interfaces.

## Phases by feature

### Shared reads and transactional edits (Nisus, T2)

Replace deep cloning in [SiteStore](../../../crates/conatus/nisus/src/store.rs).
An immutable root identifies extent, revision, a directory by signed brick
coordinate and the held content. The directory needs bounds on subtrees
for range traversal, including a tall narrow column. A shared pointer to a
flat map that clones the whole map on the first edit still fails. Use
immutable nodes and payloads; copy only affected paths, including the
content index and log. A root held by a reader or branch keeps its bytes
alive. Reclaim them after the last reference, not on removal from the live
directory. Report retained bytes separately from the current root.

The caller supplies the baseline and the branch and generator identity.
A read names a root and a half-open box. Enumerate intersecting deviations,
including negative coordinates, in stable order. Missing deviations mean
derive the baseline, **not air**. Indexing a void therefore cannot create
billions of baseline records. Support, standing water, matter accounts
and cross-page connections have different owners; a shared directory is
not a universal simulation graph.

Stage edits against an expected root; reject stale input, unavailable
baseline, bad extent or address, and overflow before publishing. Preserve
the existing duplicate-write order, old values and return to baseline.
Publish one changed revision per changed store and none for a no-op.
A staged root can join a host transaction across pages, sites, matter and
displaced objects. An aborted transaction releases its tentative references
without exposing an intermediate root. Retries cannot debit matter twice.

A subscription is a branch, covered ranges, read revision and property
dependencies. Nisus reports intersecting changes including removal of a
deviation. The product supplies separate versions for non-store inputs
such as resting objects, fluid level, permeability and canopy cover.
Readers keep independent cursors. On wrap of retained history or a changed
branch, rebuild only the subscribed cover from the new root. Equal counters
on different branches are not proof of freshness. Preserve existing saves
through the current logical wire representation or a verified versioned
reader. Never serialize pointers, history cursors or disposable indexes.

**Done when:** against a full materialization, compare changed roots, range
queries, old snapshots, branch divergence, undo and save/reopen. Exercise
a cross-site carve with a refused second half, two writers on one root,
overlapping writes, one slow reader and removing the last deviation.
Increasing distant edits with the local query fixed may add index depth,
not a walk, copy or allocation per distant edit. Count visited nodes,
baseline calls, copied payloads and peak live bytes, including retained
branches. One pour with unchanged solid ground must invalidate a fluid
reader. A remote pour must not rebuild this collider.

### Retained contact neighbourhoods (Conatus, RT and T2)

The host supplies each moving shape's swept extent through a fixed interval
plus support, contact prediction, angular travel, joints and a bound on
possible pushes. Extend or merge the requested cover before one interaction
can cross it. If an impulse invalidates the bound, stop before the uncovered
interval, enlarge and recompute from the last accepted state. Distinguish
unknown ground from an actual edge of the world. Never answer “clear” for
an incomplete query. A long joint or real collapse may require a large
connected solve. Clipping it to a page is not a budget strategy.

For H22 support an explicit negative answer to “can the simpler path be
used?” A candidate for isolated debris must supply the swept envelope,
possible landing cells, first and last possible arrival, and effects the
path can transmit. A product check can exclude hazards only within known
coverage, including scheduled changes through that interval. If contact
besides the bounded landing, unstable support, a wake, an interrupted
action or a changed transfer remains possible, request the detailed solve. Invalidate the
candidate if any source version in the envelope changed. Distinguish this
from a valid path that happens to contain zero contacts.

Keep the [body world](../../../crates/conatus/conatus/src/world.rs), static
colliders, contacts and sleeping bodies while the neighbourhood remains
valid. Share immutable shapes by content; edit mutable voxel colliders in
dirty ranges. Transform native position minus integer origin into a local
float only after checked subtraction. Rebase before the smallest required
clearance is lost. Restore the native frame when returning points, normals,
directions and travel. Wrapped copies cannot duplicate a contact. The
product supplies frame transforms; on a turned seam transform velocity,
gravity, joint axes and contact normals consistently.

Across a move keep live body IDs. Across an actual world transfer preserve
the caller's key; invalidate the old local handle, reconnect joints and
maintain contact continuity without manufacturing a second impact.
Split only after possible interactions separate. An owner change must not
lose sleep, relative velocity or a pending contact. Retain a cold rebuild
for recovery and comparison, not as the movement implementation.

A query carries required coverage, source generations, frame and interval.
After a batch, [refresh queries](../../../crates/conatus/conatus/src/world/queries.rs)
without incrementing time. Return the applied source stamp, distinct from
the collider's local revision, even when a material edit did not change
occupancy. A contact identifies the local body, collider and feature when
known, interval, point, normal and motion. The caller retains the mapping
to the specific part and source version until admission. Missing location
is explicit. A point cannot authorize a hit on some other part. A product
holds dependent acts until it has compatible coverage, then validates and
records accepted outcomes. Replay reads those outcomes.

**Done when:** compare a retained solve to a complete small world on a
doorway, fast projectile, jointed arch, two carriers and a sleeping body
whose support is cut. Move the origin, cross a turned or wrapped edge,
split then reunite interacting groups, evict a reader, and add a spectator.
Check admitted identities, support, order, transfer and timing, plus CPU
fallback trajectory checks under the engine plan. Repeated queries cause
zero steps and zero events. An unchanged walk must stop constructing worlds
per step. Increasing empty site width must not increase collider area.
Report constructions, active shapes, rebuilt cells, interacting pairs,
missed contacts, cache lifetime and time to an admitted result. Check a
simplified fall against its detailed bounds. Move one body into its sweep,
remove the support, then introduce a queued flood separately. Each must
invalidate the shortcut before it can publish a result.

### Resident work with bounded results (Conatus, RV and FS)

Use [resident planes](../../../crates/conatus/conatus/src/resident/chunk.rs)
for state advanced there. Keep physical rules, scheduling and credit to a
material account with the product. A work request has input generations,
interval, layout and bounds, affected cells and boundary neighbours.
Use compact active indices on a narrow front and contiguous ranges on a
dense one. Use [cell lists](../../../crates/conatus/conatus/src/resident/exclusion.rs)
only for a finite interaction radius. An all-pairs field is not a contact
search. Seiche's planar layouts and Numen's field laws remain independent
of the game. Preserve [the engine-free model](../../../crates/conatus/seiche-model/src/lib.rs)
for reading a scene without running a solver.

Extend [publication](../../../crates/conatus/conatus/src/resident/chunk/publication.rs)
to one checked batch across affected planes. Validate identity, device,
suballocation range, type, alignment, overlaps, old stamp and new read
epoch before writing. A candidate cannot overwrite bytes still visible to
an earlier reader. Use disjoint storage or wait for that reader to finish.
Expose the new generation through one publication after the appropriate
queue dependency. Reclaim previous bytes only after outstanding readers
retire. A stamp check alone cannot undo a GPU write.

Treat a single contiguous tensor as one page. Spatial planes can have
many independently leased pages. One publisher serves both. An immutable
view must be cheap to take; a publication must not copy the directory of
every resident page. Include temporary upload and scratch buffers in the
space needed beyond the current residents and older readers. The host
decides what grant is still available after its protected views.

**Done when:** a small edit with a retained reader pays only for touched
pages, one reusable scratch region and changed bytes as the atlas grows.
Check cross-page ranges, a short last page, an insufficient grant, an
invalid final plane and previous pictures after publication. The tracer
must read disjoint pages without assembling a second contiguous atlas.

Between passes keep material, quantity, heat and work buffers resident.
Compact dirty addresses, transfers across faces, credited amounts, events
and the exact differences the authority needs. Match both ends of a transfer
at one interval, even when the destination sleeps. Include overflow state:
retry a bounded batch or recompute from the unchanged inputs; dropping the
tail or counting a prefix twice is corruption. Keep the CPU computation
when transfer and admission dominate. Moving a computation must not change
which law runs, when material arrives, or whose account it reaches.

**Done when:** an invalid last plane leaves every previous plane and stamp
untouched. A stale reader, overflow, interrupted submission or lost device
cannot publish a partial result. Restore from admitted data. Compare exact
integer results, including delayed boundary transfers and totals, after
permuting partition size and adding distant active bricks. Compare native
CPU and device work at equal inputs over sparse and dense fronts. Report
host bytes each way, transient buffers, fences, retries, latency to admission
and sustained accepted work. Kernel time by itself cannot qualify a path.

### Page costs and exact local tracing (Modulus and Tenant)

The [trace space](../../../crates/conatus/modulus/src/lib.rs) is local.
Isometer owns refinement, visibility, far meshes, camera placement and
priority. Modulus owns the page format, cost calculation, bounds checks
and matching [CPU](../../../crates/conatus/modulus/src/trace.rs) and
[shader](../../../crates/conatus/modulus/src/brick_dda.wgsl) walks. Keep
the crate GPU-free. Pass device limits as data. Keep separate directories
and budgets for terrain and moving content. A duplicated placement can
reuse content without reusing its world origin or access rights.

A page reference needs a generation, representation and a checked local
payload address. Distinguish missing, empty, uniform material, packed mixed
and dense mixed. For 8³ cells, compare mask, palette, bit planes, alignment
and directory share with the 512-byte dense payload. Preserve material IDs
and Y-Z-X order. A mixed representation that expands back into one dense
GPU slot saves no slot. Retain dense for noise or cheaper reads. An estimate
must include old pages, in-flight replacements, directory capacity, padding,
unusable fragments and outstanding readers. Refuse or report missing bytes
before a partial page can displace a working generation.

Return first hit, material, face, distance and local cell, or distinguish
clear, missing coverage and walk exhaustion. Advance across missing and
empty 8³ bricks to the next brick face in one macro-step, resolve uniform
bricks without cell iteration, and carry a 64-bit `4×4×4` (`2×2×2`-cell
octant) occupancy bitmask on mixed bricks (`Packed` and `Dense`) so empty
sub-bricks skip before individual cell steps. Support a skipped-material
parameter on the shared walk so optical water and translucent media can
record a surface hit and continue to the bed or submerged geometry in a
second walk with identical tie order (`X` before `Y` before `Z`). A
renderer may draw a coarser parent while waiting. A pick that depends on
unresolved cells cannot infer a legal target. Propagate the selected page
generation and placement into the product's depth and pick result.
[Tenant](../../../crates/conatus/tenant/src/lib.rs) shares the light
description, not the decision to reveal a hidden subject.

**Done when:** compare every representation with dense and test both walks
on the same data, including an origin inside matter, edge and corner ties,
a grazing ray, a one-cell ridge, cuts, a removed brick and a wrapped copy.
Set one explicit tie policy for any CPU/GPU rounding disagreement. Force
missing, stale, exhausted and oversized pages. Test Isometer's 1 MiB and
8 MiB terrain budgets, edge clamps, two cameras and out-of-order completion.
Verify actual allocations against estimates through retirement. Report
quality, working bytes and native frame and query cost at equal content.
A packed result must justify itself after address decoding and publication.

## Findings

- 2026-12-27. Audit of built capabilities and traversal bottlenecks:
  [pages](../../../crates/conatus/modulus/src/pages.rs) (`PAGE_DDA_WGSL`,
  `Directory`) and [PagedView](../../../crates/conatus/conatus/src/resident/chunk/pages.rs)
  were built and verified in Seiche, while Isometer's shipping tracer and
  body march still bound `texture_3d<u32>` via `BRICK_DDA_WGSL`. Both
  [brick_dda.wgsl](../../../crates/conatus/modulus/src/brick_dda.wgsl) and
  [trace.rs](../../../crates/conatus/modulus/src/trace.rs) stepped one single
  voxel per iteration up to 1,024 iterations even across empty 8³ bricks,
  creating a 1,024-cell grazing-ray cliff. Hierarchical brick macro-stepping
  and 64-bit `2×2×2`-octant occupancy skipping remove single-cell empty walks
  across both `PAGE_DDA_WGSL` and `BRICK_DDA_WGSL`.
- 2026-12-21. The publisher originally replaced and staged a complete
  plane even for a single word. [PlaneBundle](../../../crates/conatus/conatus/src/resident/chunk/bundle.rs)
  now groups writes by touched page, including ranges crossing a boundary,
  and rejects an inadequate grant before allocating replacement storage.
  Its extra bytes cover the upload buffers, replacements and largest scratch
  page. They exclude already-held readers, allocator reserve, driver overhead,
  command memory and the consuming texture. Grant only what remains after
  those costs. An unfunded edit leaves the current view usable.
- 2026-12-21. Use [insert_plane](../../../crates/conatus/conatus/src/resident/chunk/publication.rs)
  for a binding that must be contiguous. Use `insert_paged_plane` with
  copy-aligned byte counts for a spatial plane. A
  [PagedView](../../../crates/conatus/conatus/src/resident/chunk/pages.rs)
  holds an immutable root. A read can span several device slices; a writer
  replaces only changed paths. Keep the view alive through queue submission.
  A multi-page view deliberately cannot become a single raw or Burn binding.
  All edits use `commit_bundle` with an identity, stamps, typed writes,
  dirty regions and `max_extra_bytes`. Current and retired memory still
  count even when reuse is expected.

The first five entries describe the pre-replacement callers and engines.

- 2026-12-20. [Nisus](../../../crates/conatus/nisus/src/store.rs) owns
  both maps, boxed payloads and a bounded log in a derived clone. In
  `isocosm/shared/isometer/crates/isometer-space/src/store.rs` and
  `isocosm/shared/isometer/crates/isometer-space/src/hunks/islands.rs`,
  `deviations()` is a site-wide iterator, not a window query.
- 2026-12-20. `isocosm/eponym/crates/eponym-motion/src/solver.rs`
  already subtracts an integer origin. It constructs a world and checks a
  7 × 9 × 7 box per move. In the opposite direction,
  `isocosm/cosmograph-host/src/drive/hunks.rs` asks for ground over the
  full site and branches on viewed sites. Neither operation bounds work
  by the set of possible contacts.
- 2026-12-20. [Voxel edits](../../../crates/conatus/conatus/src/world/bodies.rs)
  carry local collider revisions. The [query result](../../../crates/conatus/conatus/src/world/queries.rs)
  identifies a collider and contact geometry, not its product source stamp.
  [Shape reuse](../../../crates/conatus/conatus/src/world/joints.rs) is
  already available.
- 2026-12-20. Resident plane patches support several ranges but only one
  plane. `isocosm/shared/isometer/crates/isometer-fields/src/lib.rs` reads
  moved and credit arrays per fall or level, plus the spread result. Two
  falls, one level and one spread imply seven 32-bit planes, or 7 MiB for
  262,144 cells before state download. This is a property of the optional
  API, not measured traffic. `isocosm/shared/cosmograph/src/cells/step.rs`
  calls CPU routines and switches to basins at the site cap.
- 2026-12-20. [Modulus](../../../crates/conatus/modulus/src/lib.rs) keys
  are signed 16-bit triples. Its [map](../../../crates/conatus/modulus/src/map.rs)
  uses a pointer volume over slots. The CPU walk distinguishes exhaustion
  from clear. None of these are a native world address.

- 2026-12-20. [Store reads](../../../crates/conatus/nisus/src/store/reads.rs)
  distinguish branch and generator from a particular immutable root.
  `deviations_in` accepts half-open brick bounds. Only explicit whole-store
  enumeration and serialization need the complete list. A clone shares
  immutable paths. A stale or detached reader rebuilds its own cover.
- 2026-12-20. [Coverage](../../../crates/conatus/conatus/src/world/local.rs)
  uses half-open space and time, source stamps and signed frame axes.
  `isolated_fall` is a refusal check. The host must bound future motion,
  account for effects through arrival and repeat the check on changed
  inputs. A query miss outside the requested cover is an error. A
  [transfer](../../../crates/conatus/conatus/src/world/transfer.rs)
  keeps the host's key and rejects dividing active contacts or joints.
- 2026-12-20. [Bundle publication](../../../crates/conatus/conatus/src/resident/chunk/bundle.rs)
  replaces touched handles after the device fence. A one-plane write uses
  the same publisher. Callers needing publication must register the queue
  and device together. The alternate registered-compute handle alone does
  not establish queue identity.
- 2026-12-20. [Page costs](../../../crates/conatus/modulus/src/pages.rs)
  count the aligned directory and payload through the last retained view.
  The same [walk](../../../crates/conatus/modulus/src/brick_dda.wgsl)
  samples dense textures and a packed storage buffer. Exact crossing ties
  take X before Y before Z. A missing page ends a pick before later matter.

## Progress

- 2026-12-20. Planned the replacement boundaries and reconciled the
  Conatus engine plan with the current callers. Runtime changes were open at that point.
- 2026-12-20. Replaced store cloning and range scans in Nisus. Added
  coverage, bounded fall checks, frame changes and grouped transfers to
  BodyWorld. Replaced resident in-place updates with immutable bundles.
  Added budgeted packed pages and device walk parity. The
  [measurements](../../archive_docs/receipts/2026-12-20_local_spatial_work_plan_receipts.md)
  cover these engines. Product adoption, complete-world trajectory
  comparisons, compact front admission with exact boundary accounts,
  device loss and native frame costs remain open.
- 2026-12-21. Added leased page views and bounded publication at the
  allocation owner. The [device comparison](../../archive_docs/receipts/2026-12-20_local_spatial_work_plan_receipts.md)
  found small pages expensive to initialize. Content-specific page
  selection belongs to the consumer. These measurements do not qualify
  a whole-scene budget or device loss.
