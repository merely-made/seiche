# tenant

The stack's plain render data: `HostDevice`, the handles of the device a
host shares among its passes; `Camera`, the caller's view and projection;
and `LightBlock`, the sun, ambient and point lights every pass reads (wing
ruling 472), with its one GPU form (`LightBlock::packed` and
`LIGHT_BLOCK_WGSL`) so terrain, bodies and hunks are lit alike. Its only
dependency is wgpu.

The crate once wrapped a reshaped kiss3d fork that drew Eponym's room and
body. Isocosm cases 1313 and 1314 retired the wrapper and kept the name;
Eponym now draws through Isometer's shared body pass, and the wrapper left
with Seiche's hunk seams plan, S5b.

| Module | Contents |
|---|---|
| `device` | `DeviceNeeds`, what a pass asks of a shared device, and `HostDevice`, the handles passes borrow. |
| `light` | `LightBlock`: sun, ambient and point lights, owned by the stack; `packed`, `LIGHT_BLOCK_WGSL` and `LightError`, its GPU form. |
| `camera` | `Camera`: the caller's view and projection, the same `clip_from_world` the tracer is given. |

The plan and its progress live in Seiche's conatus engine plan
(`design_docs/seiche_docs/implementation_strategy/2026-10-28_conatus_engine_plan.md`)
and its hunk seams plan (`2026-12-08_hunk_seams_plan.md`, S5).

MPL-2.0.
