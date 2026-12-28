# Conatus Engine Plan

> Moved from Mere (`design_docs/mere_docs/implementation_strategy/2026-10-28_conatus_engine_plan.md`) on 2026-11-07 at revision `4fa1686da` under engine-split D25. Paths under `archive_docs/` and the other plans it names are Mere's `design_docs/`.

**Status:** 2026-12-21, in progress. Cut 2026-10-28 from the earlier engine plan in `archive_docs/2026-10-28/`. The body runtime, queries, Nisus site store, first resident planes, Modulus brick traversal and Tenant plain data are built. The [local spatial work plan](2026-12-20_local_spatial_work_plan.md) specifies the games' outstanding T2 and RV work and the cost and correctness conditions for retained contacts. BB, system access, spatial frames, field adapters, scripting and the conditional backend comparison remain here.

**For:** the shared spatial runtime that Mesocosm, Eponym, Isocosm and Mere projections consume through product-owned runtime profiles. Mark's ruling of 2026-08-23 set its scope: product profiles conduct, Conatus advances spatial state, reusable mechanics may move early under settled ownership, and cross-product contracts stay provisional until a second game proves them. The consolidation map of 2026-08-28 placed it among realms and the two engines.
Not here: product profiles, the composition acceptance ledger and gates C3 and C4 (projection grammar plan); the recipe's dynamics slot and the F199 pause that holds T2 (dynamics grammar plan); seiche's physics laws and GPU tier (physics catalog plan); Burn and CubeCL upkeep (distillery models plan); the games-wing decisions, whose canonical home is the Isometry and Mesocosm wing design record, and the Isocosm lane.

Follow [DOC_POLICY §8](../../DOC_POLICY.md) for evidence. Record durable findings here and keep runtime artifacts outside the repository.

## Constraints

Sources are lines of `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md`.

- Product profiles conduct; Conatus advances spatial state and owns no product clock, rules, input, durable identity, asset, scene, renderer policy, audio policy, checkpoint lifecycle or packaging. Mechanics may move early after one forcing consumer when authority is settled; contracts for the conductor, source bindings, spatial frame, trigger vocabulary and resident leases stay provisional until a second game proves them. Lines 34-93, 753-770.
- Command trust boundary: scripts and peers submit product intents; only authorized product code, the profile and its registered systems, lowers accepted consequences into local `BodyCommand`s; raw remote commands are not part of the architecture. Line 210.
- Rapier stays private. No public backend trait or selector until a named workload forces a second implementation; a backend must prove which game-facing behaviours it supports and may not silently approximate the rest. Lines 146-168.
- Nexus is decomposed, never adopted: its useful parts arrive as a Conatus backend behind the `BodyWorld` vocabulary when the first vessel gate needs dynamic bodies, never as a peer engine; licence diligence on the upstream source comes before any kernel is taken. Amended 2026-11-12 (Mark, Isocosm `sim-host` D8, "to not have gpu in the wgpu stack is insane"; he chose "C plus E where natural" and "Fine: the host is trusted"): a backend need not replay bit for bit across machines. A backend, the GPU included, proposes physical outcomes; the consuming sim admits an outcome only if it is possible and records it, and replay reads that record; voxel and crowd effects use whole-number kernels where that is easy, which are exact on every GPU. Wing ruling 604's bit-for-bit replay now binds only the CPU fallback, kept deterministic where that is cheap. Before this the line read: any backend must keep G8's bit-for-bit replay across machines (wing ruling 604). Lines 170-177, 1047-1062.
- Windowed demos, screenshots, receipt applications and benchmark gates are not the work queue; performance work starts from a named engine workload. Lines 89-92.
- Body bindings (wing rulings 346 to 352; approved to build 2026-12-28, `body_bindings D1`): calls borrow the caller's `BodyWorld` and the module owns no terrain, clock or durable state and never serializes a `BodyId`; a product key maps to one `BodyId` and the caller's shape revision; reconcile on an empty table is the cold rebuild and must agree with incremental set and remove; a new pose preserves identity and a changed shape revision respawns; duplicate keys and lost bodies refuse before mutation. Source meaning, admission, collider lowering, scene instances, resident slots and audio voices stay product-owned. Lines 235-288.
- T2 (wing rulings 330 to 335 and 363): `nisus` is the voxel world store; each consumer reads a revision log at 8-cubed brick grain and rebuilds if older than retained history; voxel edits take an optional source stamp that queries can report and the product holds dependent simulation until colliders reach it; navigation is a stamped search per query; retain the original integration checks across the engine split; existing saves need an explicit migration or preserved wire format. Lines 548-612.
- Allocation ownership follows advanced state: Conatus owns the allocations whose state it advances, the profile orders passes, Netrender's tenancy stays the device seam, and Conatus is not the global allocator for ESP, Renderling or other subsystems. Lines 641-651.
- The spatial frame carries no cameras, lights, sprites or presentation policy; its shared form stays provisional until a second game consumes it. Lines 657-690.
- Renderer: Isocosm 1313 and 1314 supersede the kiss3d wrapper and its scoped context. Tenant supplies plain data including a shared light block. The product hosts the renderer. WGSL and WESL raster, CubeCL compute and rust-gpu for Nexus-derived compute remain distinct. Near-tier ECS storage is rebuilt from the record and never saved (isocosm sim-execution D42). See TN and lines 930-950, 962-977, 1459-1478 for the earlier design.
- Realms own truth; the projection engine shows realms and the inference engine reads or proposes into them, never rendering; physics is a stratified capacity, not an engine. Lines 1014-1046.

## Phases

### RT. Runtime and systems, remaining work
The foundation is implemented: ordered phases (Ingest, field, before-physics, physics, after-physics, materialize, Publish), typed resources, a structural command buffer applied between phases, and frame changes on zero-step host frames.
- Done when: system access can be declared for parallel execution, the intent-lowering command boundary is enforced at the first product profile, and a lean spatial-frame resource exists (the sources state the remaining work, not a further condition).
- Needs: a first product profile; the spatial frame phase below.
- Rulings: command trust boundary (2026-08-23).
- From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:185-233,513-517`

### BB. Body bindings
A Conatus module generic over the product's key. Mark approved building it on 2026-12-28; the [body bindings plan](2026-12-28_body_bindings_plan.md) specifies it. Not built. Product bindings stay local in the meantime. Isometer's tactile adapter is shared by products; a shared adapter is not a generic binding contract.
- Done when: the module names no product type and adds no Conatus dependency and meets the body-binding plan's size and failure conditions; seeded accepted sets and edits give equivalent cold and incremental keys, shapes and transforms; removal and recreation invalidate the old body and reverse lookup; moved bodies retain their ids; duplicate keys and lost bodies refuse safely; product adoption preserves caller lowering and uses `refresh_queries` after its own verification and repin; Mesocosm's critter half then adopts the table (its terrain half belongs to T2); the VTT adopts only when accepted tokens need Conatus bodies, using the scene board's coordinate convention and not the retired runtime.
- Needs: nothing outside this crate; T2 is not a prerequisite. Eponym's per-move world construction is a cost to retire. A cold reconcile is a control and recovery path, not the recurring cost of movement.
- Rulings: 346 to 352.
- From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:235-288`

### T2. One edit, all spatial consumers (voxel world)
[Hunk seams S1](2026-12-08_hunk_seams_plan.md) built the site store. Isometer reads it. Shared roots, scoped reads and Conatus source stamps are still required. A product's lifted ground is a derived window, not another voxel authority.
- Done when: accepted patches advance the shared source revision and refused stale patches mutate nothing; independent consumers neither consume each other's changes nor silently miss edits and an out-of-retention consumer rebuilds correctly; the integration across Seiche and the product verifies removal and addition across storage, collider queries and `modulus`, source stamps included; Mesocosm's adoption verifies render, route and collision agree and holds dependent simulation while a required projection is behind, then removes or thins its terrain mirror and dirty protocol with save compatibility recorded. The voxel world is feature complete when terrain edits, body-volume edits, collision, queries and mesh or SDF preparation use one chunk and revision path and game crates carry no second voxel cache protocol.
- Needs: Seiche and Isocosm consumer compatibility. Keep the dynamics grammar's F199 condition for its integration. The store and current queries are already built; this does not open T1 material transactions, T3 work consequences or BB.
- Rulings: 330 to 335, 363.
- From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:519-612`

### RV. Resident spatial world
The position plane has stable generational slots. [ResidentChunk](../../../crates/conatus/conatus/src/resident/chunk/bundle.rs) publishes disjoint changes across planes at one stamp and keeps earlier device views intact. Spatial readers can take [page slices](../../../crates/conatus/conatus/src/resident/chunk/pages.rs) without assembling a contiguous copy. Isometer owns scene depth and occlusion. A shared lease still needs a shipped producer and consumer.
- Done when: CPU tactile bodies and GPU field bodies join through one versioned profile-local spatial view and coexist in one spatial world; the cross-product vocabulary becomes stable only after a second game consumes it.
- Needs: a second game; the lease trigger above.
- Rulings: -
- From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:614-655,732-739,1074-1077`; `archive_docs/2026-10-28/2026-07-03_archived_plan_tails_plan.md:1303`

### SF. Spatial frame
A lean frame: transforms addressable by runtime identity, removals, contacts, activity, sleeping and residency changes, voxel and geometry revisions, resident products. A Renderling or other 3D adapter is added only when a product lens demands it.
- Done when: a product selects render tenants and presentation settings in its profile while body transforms, activity and geometry revisions continue to originate in Conatus.
- Needs: a second game consuming the frame before its shared form is stable; today it is the Isometry profile's neutral-shaped seam, whose first tenant was retired with `isometry-runtime`.
- Rulings: -
- From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:657-690,741-744`

### FS. Procedural and field systems
Numen and the field evaluators stay independently callable; Conatus adds adapters only for field effects on the state it advances: field sampling over bodies and volumes, force and material couplings, particle and fluid systems, SDF composition and extraction, spatial trees, neighbourhood queries and large-body broad phase.
- Done when: a profile can select a field adapter for Conatus while Seiche and another consumer keep using the same Numen definitions and evaluation without depending on Conatus.
- Needs: -
- Rulings: -
- From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:692-708`

### SC. Scripting and content
Spatial queries, events, system parameters, body and voxel descriptors and recipes are exposed to the script host; scripts get no raw backend or GPU handles and no raw command buffer; content catalogs select and combine registered features.
- Done when: a data or script-defined rule can spawn and alter bodies, edit voxel regions, query space, react to interactions and configure fields through product intents that lower into the same command vocabulary native product systems use.
- Needs: -
- Rulings: command trust boundary.
- From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:710-722`

### TN. The kiss3d tenant's tails
**Closed 2026-12-09** (Progress): the crate keeps the name `tenant` (Isocosm case 1314) and the kiss3d wrapper left with the hunk seams plan's S5b (case 1313), taking the probe capture, planar reflectors, egui and the water field with it.

- The former naming and water-reader gates left with the wrapper. Earlier rulings: 471, 472, 606, 732 to 735, 745 to 748.
- From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:1366-1478`

### CR. Consumer adoption

The Isocosm workspaces consume Seiche on `main`. The shared tactile adapter calls `refresh_queries`; the Isometer lens and Eponym's stable residency take `AtlasLimits`; the lens ray wrapper calls the shared walk. The [Engine comment](../../../crates/conatus/conatus/src/engine.rs) assigns admission to the product and leaves durable bindings outside the runtime. These are not outstanding ports.

- Done when: the replacement paths in [local spatial work](2026-12-20_local_spatial_work_plan.md) are verified in their actual consumers, including independent stale readers and the cross-boundary edit and pick checks. Changing a manifest alone is insufficient.
- Needs: cross-repository checks against the Seiche revision actually resolved by each workspace.
- Rulings: 292, 336, 361.
- From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:304-305,1111-1127,1265-1271,1314-1322`

### NX. Nexus watch and fork upkeep
Nexus is reconsidered when a product's tactile body load outgrows CPU Rapier. Measure after removing world construction per move and whole-site work per hunk. Compare the same contacts, admission and data movement rather than isolated solver kernels. Renderling and crabslab archive work (“L7 first, then archive”) belongs to Isocosm. The local rust-gpu fork is retired by re-checking plain upstream.
- Done when: a Nexus seat, if taken, passes an isolated lifecycle and query receipt and the exact host-device receipt, with licence diligence, and its outcomes that become facts are admitted and recorded by the consuming sim (amended 2026-11-12, Isocosm `sim-host` D8; G8 replay is no longer a condition of the seat); the renderling and crabslab forks sit under `archive/`; the rust-gpu fork is retired or kept with a recorded reason.
- Needs: a named workload that exceeds the retained CPU solver's capacity or a vessel gate needing dynamic bodies. Archival of old supporting forks is separate.
- Rulings: 604 as narrowed by Isocosm `sim-host` D8 (2026-11-12); the 2026-10-02 archive-timing ruling.
- From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:170-177,958-961,1047-1062`; `archive_docs/2026-10-28/2026-07-03_archived_plan_tails_plan.md:1300-1302,1304`

## Open questions

- Where is the renderling and crabslab fork archive tracked? The current Isocosm manifests do not declare these dependencies. That is not evidence of archival. From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:955-961`
- Does the composition acceptance ledger take body binding and T2 as gates? This plan's side of the reconciliation is the `Engine` source comment; the ledger side is the projection grammar plan's. From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:1318-1322`

## Findings

- 2026-12-20: [BodyWorld queries](../../../crates/conatus/conatus/src/world/queries.rs) and [SiteStore](../../../crates/conatus/nisus/src/store.rs) are present. CR's callers are `isocosm/shared/isometer/crates/isometer-tactile/src/tactile.rs`, `isocosm/shared/isometer/crates/isometer-lens/src/bricks.rs`, `isocosm/shared/isometer/crates/isometer-lens/src/bricks/ray.rs` and `isocosm/eponym/crates/eponym-client/src/residency.rs`.

- 2026-10-09: `BodyWorld` gained `refresh_queries`, `colliders_at_point`, `voxel_filled`, `voxel_cells` and `contacts` returning `ShapeContact`; parry is asked for twice the prediction plus 1/64 and points beyond the prediction are dropped; parry's contact quirk is item 12 of the upstream-candidates ledger and is not raised upstream. No crate in mere uses `BodyWorld`. From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:1324-1364`
- 2026-09-28: the T2 starting points are `crates/conatus/nisus/src/lib.rs` (`VoxelPatch`, `VoxelChunk`, revision-gated `apply_edits`) and `crates/conatus/conatus/src/engine.rs` (`bodies_mut`) with `world.rs` (`edit_voxels`, `raycast`, `overlaps`, `step`); the document read them at an earlier checkout. From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:1300-1322`
- 2026-09-26: `modulus` sizes its atlas by `AtlasLimits` (`crates/conatus/modulus/src/limits.rs`); 8 MiB holds 16,383 bricks at wgpu's default 2,048-texel edge and 8,191 at the 256-texel web tier; the atlas stays under 4 GiB because texel offsets are 32-bit in `modulus` and in isometer's slot uploads, so widening the 16 by 16 slot plane needs that arithmetic widened first. From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:1079-1127`
- 2026-10-09: kiss3d's tonemap gamma-encodes in the shader, so an sRGB target must list `Rgba8Unorm` in its `view_formats`; uniforms reach the GPU through `Queue::write_buffer`, so a caller submits each tenant frame before recording another; entering another device while surfaces built on the current one live panics. From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:1366-1453`
- 2026-10-01: Nexus kernels execute on the development machine when built with the rust-gpu fork's cargo-gpu 0.10.0-alpha.1, which locks its install (the earlier Windows build failure was a race on the shared codegen install under cargo-gpu 0.1.0); the installed default is now cargo-gpu 0.10.0 from crates.io; shared buffer ownership with the host's device is still unproven. The rust-gpu version-gate bug has no upstream fix but is latent. From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:793-850`
- 2026-08-31: `quint` was folded into `conatus::resident`, `numen` and `seiche`; `conatus-brick` became `modulus` (2026-08-28); `conatus-voxel` became `nisus` (2026-08-28). Read "Quint" in the old plan as those owners. From: `archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md:94-118`

## Progress

- 2026-12-28: BB approved to build and given its own [plan](2026-12-28_body_bindings_plan.md). Nothing built.

- 2026-12-21: RV uses one checked bundle with a host grant, persistent page tables and one publication fence. The [local plan](2026-12-20_local_spatial_work_plan.md) owns the limits and remaining device work.

- 2026-12-20: reconciled the store, body queries, Tenant retirement and adoption status. The local spatial work plan owns the outstanding games contracts. Documentation only.

- 2026-12-09: TN closed. The hunk seams plan's S5b deleted the kiss3d wrapper (`body.rs`, `frame.rs`, `kiss.rs`), the `kiss3d` feature and dependency and `DeviceNeeds::tenant`; `tenant` is plain data whose only dependency is wgpu. Isocosm's Eponym draws its room and body through Isometer's shared body pass (hunks plan H12). The water field and the fork's in-kiss3d submissions leave with it.
- 2026-12-08: T2's store half (`nisus` as the world store with a chunk map, one revision, a revision log and additive writes; rulings 330 and 331, refined by Isocosm case 1312) is S1 of `2026-12-08_hunk_seams_plan.md`; T2's conatus half (ruling 332's source stamp) and the consumer adoption stay here. TN's name question is answered by Isocosm case 1314 (the crate keeps `tenant`), and TN closes with that plan's S5b, where the kiss3d wrapper leaves (Isocosm case 1313). Nothing built.
- 2026-11-12: the backend constraint and NX's done-condition amended to Isocosm `sim-host` D8 (`isocosm/mesocosm/design_docs/2026-10-28_sim_host_plan.md`): a backend proposes, the sim admits and records, and 604 binds the CPU fallback only. Nothing built. The dynamics grammar plan (G8), now in graphshell (`design_docs/graphshell_docs/implementation_strategy/2026-10-28_dynamics_grammar_plan.md`), is amended to match (graphshell e13bb95e).
- 2026-10-28: cut from `2026-08-22_conatus_engine_plan.md`; nothing new landed.
