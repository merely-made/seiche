# Local spatial work

## 2026-12-20 · Windows, Vulkan

From Seiche main based on a4bf671, unmodified dependency pins, run:

```
cargo test --offline -p conatus -p nisus -p modulus --features conatus/burn --test neighborhood --test resident_chunk --test pages --test wgsl --test windows --no-fail-fast -- --nocapture
```

15 passed. The first wider run stalled in concurrent adapter setup. Stopped
that test binary and reran the adapter fixtures serially. The fixtures now
take a test-only device lock. The command above passed with normal test
parallelism. The full rerun with `cargo test --offline -p nisus -p modulus
-p conatus --features conatus/burn --no-fail-fast -- --nocapture`
passed 132 tests with 4 existing manual probes ignored.

A support ray terminating exactly on the face first missed;
querying across it and checking the measured distance corrected the case.

### Shared reads

[Windows](../../../crates/conatus/nisus/tests/windows.rs) compares the same
20-brick signed column with a full filter, then changes a single payload
while holding the previous store. The local edit made zero baseline calls.

| Distant bricks | Nodes visited | Current bytes | Additional retained bytes |
|---:|---:|---:|---:|
| 32 | 24 | 16,952 | 1,384 |
| 4,096 | 36 | 1,284,920 | 2,488 |
| 32,768 | 42 | 10,230,584 | 3,040 |

These are summed unique tree nodes, reference headers and inline payloads
for u16. They exclude allocator rounding, application state and any heap
storage a cell type might own. This is a held snapshot comparison, not
a process peak. The refused second site, stale writer, equal revision on
a different branch, overwritten history, removal and resume all exercised
distinct refusal or refresh paths.

### Local bodies

[Neighbourhood tests](../../../crates/conatus/conatus/tests/neighborhood.rs)
made 128 reads of the same collider near a signed 2³⁰ origin at tick zero.
A material generation change without a voxel change invalidated the read.
Detailed motion reached the proposed interval. An undersized sweep,
missing evidence, an intruder, a pending change and a removed support
refused the shortcut. A split joint transfer failed before either world
changed; transferring the pair kept its joint and rotated its positions.

### Pages and publication

[Pages](../../../crates/conatus/modulus/tests/pages.rs) compared the dense
answer across 512 cells. With 16-byte alignment and directory included:

| Distinct material IDs | 1 | 2 | 3 | 8 | 16 | 32 | 64 | 65 | 127 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bytes | 16 | 96 | 160 | 224 | 288 | 368 | 464 | 528 | 528 | 528 |

[Device walk](../../../crates/conatus/conatus/tests/resident_chunk/page_trace.rs)
compared five Vulkan results with CPU results: clear, a one-cell ridge,
uniform, dense, missing. Directory and payload occupied 672 bytes, with
80 result bytes. The [resident test](../../../crates/conatus/conatus/tests/resident_chunk.rs)
failed an invalid last write before publication, then changed two planes.
Upload 8 bytes, replacement 16, scratch 16, one fence. The old view still
read the original bytes. These runs do not establish native frame costs,
hardware loss recovery or cross-page material admission.
