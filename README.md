# Seiche

Seiche is the experimental spatial runtime of the Merely stack: 2D and 3D
rigid-body integration, voxel chunks and deviation-brick site stores, sparse
WGSL brick traversal, scalar and vector fields, and plain GPU camera/light
data. A host supplies node keys, positions, and a `wgpu` device; nothing here
depends on a graph kernel, GUI canvas, or 2D renderer.

## Workspace

| Path | Package | Role |
| --- | --- | --- |
| `crates/conatus/numen` | `numen` | Scalar and vector fields, couplings, edge paths, registry, and projection; opt-in Rhai authoring and Burn lowering |
| `crates/conatus/seiche` | `seiche` | Rapier 2D force integration (`enhanced-determinism`): layout forces, tensorized repulsion, field couplings, fluid, optional actor thread and GPU evaluator |
| `crates/conatus/seiche-model` | `seiche-model` | Rapier-free model types (node keys, colliders, scene specs, roles, field clock, layout view), re-exported by `seiche` |
| `crates/conatus/conatus` | `conatus` | Host-neutral Rapier 3D body, collision, joint, query, and fixed-step runtime (`enhanced-determinism`), plus opt-in CubeCL lane |
| `crates/conatus/nisus` | `nisus` | Revisioned voxel chunk/edit mechanics and deviation-brick site store |
| `crates/conatus/modulus` | `modulus` | Sparse-brick presentation ABI and WGSL voxel traversal for terrain and content grids |
| `crates/conatus/tenant` | `tenant` | Plain shared render data (host `wgpu` device, camera, and light block) |

Dependency direction across the seven crates is documented in
[`crates/conatus/README.md`](crates/conatus/README.md), and active plans live
in [`design_docs/DOC_README.md`](design_docs/DOC_README.md).

## Where it sits

Split out of [Mere](https://github.com/merely-made/mere) on 2026-11-07 with git
history preserved (`state-witness` moved to
[Eidetic](https://github.com/merely-made/eidetic) so Seiche keeps zero edges
back into Mere). Consumed via git on `main` by
[Isocosm](https://github.com/merely-made/isocosm) (`conatus`, `modulus`,
`nisus`, `tenant`), [Emblem](https://github.com/merely-made/emblem)'s
`pictograph`, [Graphshell](https://github.com/merely-made/graphshell),
`merelyllc.com`, Cleromancy, Knot Editor, and Retinue's `signalman-desktop`.

## Build and check

```sh
cargo check --workspace --all-targets
cargo test --workspace
```

Builds on stable Rust (`rust-toolchain.toml`, MSRV 1.97.1). `Cargo.lock` is
untracked (`house resolved show <commit>`); enable commit hooks with
`prek install` and run `prek run --all-files`.

## License

MPL-2.0 ([`LICENSE`](LICENSE) and [`LICENSES.md`](LICENSES.md)).

---

*This readme is periodically refreshed with an automated workflow. I edit as needed but take it with a grain of salt!*
