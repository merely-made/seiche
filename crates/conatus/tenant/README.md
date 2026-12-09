# tenant

The stack's plain render data: `HostDevice`, the handles of the device a
host shares among its passes; `Camera`, the caller's view and projection;
and `LightBlock`, the sun, ambient and point lights every pass reads (wing
ruling 472), with its one GPU form (`LightBlock::packed` and
`LIGHT_BLOCK_WGSL`) so terrain, bodies and hunks are lit alike. Without
the `kiss3d` feature its only dependency is wgpu.

The `kiss3d` feature, on by default, keeps the lit body wrapper that drew
Eponym's room and body: rigid palette meshes on the host's device, into
the host's colour target and encoder, depth-joined with a tracer through a
depth pre-pass. Beneath it is kiss3d, reshaped in a mark-ik fork (branch
`mark-ik/tenant` over upstream v0.47.0): an explicit context handle over a
host-owned device, a render-into-caller-targets entry with no window and
no submission of its own, a depth pre-pass, and exports of the shadow
atlas and light buffer (wing rulings 471, 606, 735). Isocosm cases 1313
and 1314 retire the wrapper; it leaves once no consumer draws through it
(Seiche's hunk seams plan, S5). The crate keeps the name `tenant`.

| Module | Contents |
|---|---|
| `device` | `DeviceNeeds`, what a pass asks of a shared device, and `HostDevice`, the handles passes borrow. |
| `light` | `LightBlock`: sun, ambient and point lights, owned by the stack; `packed`, `LIGHT_BLOCK_WGSL` and `LightError`, its GPU form. |
| `camera` | `Camera`: the caller's view and projection, the same `clip_from_world` the tracer is given. |
| `body` (`kiss3d`) | `Palette`, `PaletteMesh`, `Pose` and `BodyId`: rigid bodies whose colours are a palette texture addressed by UV. |
| `frame` (`kiss3d`) | `Tenant`, `FrameReport` and `Exports`: the wrapper's frame entry and what it hands back. |
| `kiss` (`kiss3d`) | The camera and light block in kiss3d's shape. |

The plan and its progress live in mere's conatus engine plan
(`design_docs/archive_docs/2026-10-28/2026-08-22_conatus_engine_plan.md`),
under the engine-component comparison of 2026-10-02.

MPL-2.0.
