# Seiche Documentation Index

Seiche is the family's spatial runtime: bodies, voxels, fields, force
integration and the plain render data. Its consumers host the scene; Seiche
integrates it.

## Required reading order

1. [DOC_POLICY.md](DOC_POLICY.md) — the canonical core and the Seiche addendum.
2. [`crates/conatus/README.md`](../crates/conatus/README.md) — the crates and how
   they depend on one another.
3. `seiche_docs/` — the spatial runtime (index below), the conatus engine plan
   first.

The engine plan and alignment brief moved here from Mere on 2026-11-07
under the engine split plan, D25.

## seiche_docs/ — the spatial runtime

It describes `crates/conatus/`: `numen`, `seiche`, `seiche-model`, `conatus`,
`nisus`, `modulus`, `tenant`.

### seiche_docs/implementation_strategy/

- [conatus_engine_plan](seiche_docs/implementation_strategy/2026-10-28_conatus_engine_plan.md) — **in progress, 2026-12-21**: Conatus runtime, body bindings, source stamps, resident views and backend conditions. Tenant is plain data.
- [body_bindings_plan](seiche_docs/implementation_strategy/2026-12-28_body_bindings_plan.md) — **plan, 2026-12-28; approved to build, nothing built**: one module in `conatus` keeping a product's key against each of its bodies (the engine plan's BB, Isocosm's BO13).
- [local_spatial_work_plan](seiche_docs/implementation_strategy/2026-12-20_local_spatial_work_plan.md) — **in progress, 2026-12-27**: shared spatial roots, retained contact neighbourhoods, resident plane bundles, page costs, and hierarchical brick + `2x2x2`-octant occupancy-mask DDA for the games.
- [hunk_seams_plan](seiche_docs/implementation_strategy/2026-12-08_hunk_seams_plan.md) — **plan, 2026-12-08; S1 to S5 built 2026-12-09**: the five seams Isocosm's hunks plan waits on: the site store in `nisus` (T2's store half), joints, shared voxel shapes and explicit mass in `conatus`, content grids in `modulus`'s atlas, `tenant` as plain data (TN's close).

### seiche_docs/research/

- [conatus_nexus_alignment_brief](seiche_docs/research/2026-08-10_conatus_nexus_alignment_brief.md) — **dated research and rulings, 2026-08-10 through 2026-10-08**. Preserves the field-evaluation/integrator/game-physics distinction and Mark's fact-boundary authority model, which does not require identical local trajectories. Later annotations supersede the initial claim that only Seiche uses Rapier: Conatus has the tactile-body seam and Seiche the planar canvas. Both current manifests select Rapier 0.36. Nexus remains a consumer-gated backend comparison; current work and the separate wing cleanup gates are in the [Conatus engine plan](seiche_docs/implementation_strategy/2026-10-28_conatus_engine_plan.md).

## In Mere

These stay in [merely-made/mere](https://github.com/merely-made/mere), because
their subjects span Mere's canvas as well as this runtime (path citations,
core §5):

- `mere_docs/implementation_strategy/2026-10-28_dynamics_grammar_plan.md`
- `mere_docs/implementation_strategy/2026-10-28_physics_catalog_plan.md`
- `mere_docs/technical_architecture/2026-05-30_field_system_extraction.md`
- `mere_docs/implementation_strategy/2026-11-07_engine_split_plan.md` (P2; D5, D6, D12, D25)
