# conatus

The portable spatial-physics family: fields and their forces for canvases,
plus the shared spatial runtime the games wing consumes. This directory is
not itself a crate; the crates below are workspace members of this repository,
cut from Mere on 2026-11-07 under the engine split plan (P2).

| Crate | Contents | Depends on |
|---|---|---|
| [`numen`](numen) | Field truth and evaluation: `ScalarField` / `VectorField`, `Field`, `Coupling`, `EdgePath`, `FieldRegistry`, `FieldProjection`, analytic evaluation, plus opt-in Rhai and Burn lowering. | serde, uuid, strum, optional burn + rhai |
| [`seiche`](seiche) | Force integration and laws: a Rapier `Simulation`, built-in layout forces, tensorized repulsion, field couplings, scenes, fluid. | rapier2d, petgraph, numen, euclid, tracing, optional burn |
| [`seiche-model`](seiche-model) | The rapier-free model of seiche: `NodeKey`, `NodeCollider` and `NodeMaterial`, scene specs, arrangement roles, `FieldClock`, `EdgeTopology`, the fluid data and the position-only `LayoutView` and `LayoutSnapshot`. `seiche` re-exports all of it under its old paths. Split out 2026-11-07 (Graphshell host plan T7, the lazy physics Worker). | petgraph, euclid, optional serde |
| [`conatus`](conatus) | Host-neutral 3D body, collision, query, and fixed-step runtime, with impulse joints (`JointDesc`: fixed, hinge, ball), voxel shapes inserted once and shared by `ShapeId`, and explicit `MassProperties`. Its opt-in `resident` module owns `ResidentChunk`, CubeCL allocation, and the device-resident spatial lane. | nisus, rapier3d, serde, optional burn + wgpu + cubecl |
| [`nisus`](nisus) | Generic revisioned voxel chunk and edit mechanics — the *nisus formativus*, the striving by which the world's matter takes and re-takes shape; consumed by Mesocosm's `GroundVoxelProfile` as the disposable view beside its record; and `SiteStore`, a site's deviation bricks over a baseline the product derives, contents deduplicated by SHA-256 address, with a revision log each consumer reads at its own cadence. Renamed from `conatus-voxel` and claimed on crates.io 2026-08-28. | serde, sha2, postcard |
| [`modulus`](modulus) | Product-neutral sparse-brick presentation ABI: deterministic `BrickMap`, `BrickTraceSpace` (with a pointer base), classed `pages` (`Encoding::{Missing, Empty, Uniform, Packed, Dense}`, `Directory`, `PAGE_DDA_WGSL`), hierarchical brick and `2x2x2`-octant occupancy-mask traversal (`BRICK_DDA_WGSL`) with material-filter continuation, a capacity-fixed retargeting mode, and `ContentMap`, content grids in atlas rows above terrain's with their pointer grids paged in a shared pool. Camera, appearance, and composition stay in product lenses. | bytemuck |
| [`tenant`](tenant) | The stack's plain render data: `HostDevice`, `Camera`, and `LightBlock` with its GPU form (`packed`, `LIGHT_BLOCK_WGSL`). The lit body wrapper over the kiss3d fork left with the hunk seams plan's S5b (Isocosm cases 1313, 1314). | wgpu |

`modulus` is the sixth member, landed from the `codex/conatus-brick-lift`
branch on 2026-09-02. Renamed from `conatus-brick` and claimed on crates.io
2026-08-28 (the classical architect's base unit of measure, and the layout
math is literally modular arithmetic), it is the shared sparse-brick
presentation ABI, which Isocosm, Mesocosm, and Eponym consume from `main`.

The resident lane is the explicit-regime half of the spatial compute
plan (`design_docs/archive_docs/2026-10-06_completed_plans/2026-08-13_spatial_compute_plan.md`):
positions and velocities live in GPU buffers as padded 3D `vec4f`, three
dispatches advance them, and the only per-frame readback is a four-byte
settle word. It sits beside the Burn lane rather than replacing it. Burn
serves dense field evaluation and semantic couplings; the resident lane
serves the n-body step, where the tensor formulation's `[n, n]`
intermediates are the wrong shape. The device is always the host's:
Conatus never boots one, because a second device on the same adapter
cannot share a buffer with the renderer.

Dependency direction is numen to seiche on the field side, seiche-model beneath seiche, with Conatus
resident state adjacent to its spatial runtime, and nisus to conatus on the
runtime side. Each crate publishes under its
own name and stays independent of any graph kernel or renderer. All of them
are MPL-2.0 (see LICENSE).

Fields are treated as a third canvas primitive beside nodes and edges. Node and
edge truth lives in the content substrate
([chartulary](https://github.com/merely-made/eidetic)); the field *vocabulary* lives here
because a field is spatial, while field truth itself belongs to the graph
realm, persisted beside nodes and edges (the consolidation map's realms
clause in the conatus engine plan).

The name: a conatus is the instantaneous striving that, integrated over time,
becomes motion. Definition, evaluation, integration.

Merged from three sibling repos on 2026-07-21 with histories preserved, absorbed
into mere's workspace on 2026-07-23, and cut into Seiche on 2026-11-07 at Mere
revision `4fa1686da`.

Background:
[`design_docs/mere_docs/technical_architecture/2026-05-30_field_system_extraction.md`](https://github.com/merely-made/mere/blob/main/design_docs/mere_docs/technical_architecture/2026-05-30_field_system_extraction.md) (in Mere).
