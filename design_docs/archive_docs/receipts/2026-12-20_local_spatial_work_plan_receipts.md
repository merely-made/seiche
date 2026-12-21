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

## 2026-12-21 · Held readers and bounded publication

Windows, RTX 4060 Laptop GPU, Vulkan, debug profile. From Seiche main
based on 4c37026, existing pins:

```
cargo test --offline -p conatus -p modulus -p nisus --features conatus/burn --no-fail-fast -- --test-threads=1 --nocapture
```

134 passed, four manual probes ignored. The [atlas tests](../../../crates/conatus/conatus/tests/resident_chunk/paged.rs)
held the original snapshot while publishing nine aligned four-byte edits
to the same word. Times in microseconds, median and maximum through the
publication fence; cold creation includes building the page table.
Separate runs varied with machine load.

| Atlas bytes | Page bytes | Create | Median | Max | Extra working bytes |
|---:|---:|---:|---:|---:|---:|
| 393216 | 512 | 63044 | 874 | 2047 | 1028 |
| 393216 | 4096 | 5809 | 579 | 1021 | 8196 |
| 393216 | 16384 | 2233 | 610 | 883 | 32772 |
| 3145728 | 512 | 1072048 | 1292 | 1527 | 1028 |
| 3145728 | 4096 | 56485 | 969 | 1657 | 8196 |
| 3145728 | 16384 | 12383 | 652 | 848 | 32772 |

CubeCL in-use bytes increased by one page with the previous view held
and returned to baseline after release. The extra working column adds one
scratch page and the four-byte upload to that observed overlap. It is
requested buffer space, not a driver high-water reading. Both old and new
views read back byte-exactly after the publishing chunk was changed or
dropped. A second test touched three pages including a short tail plus
another plane. The malformed last write, overlapping spans and grant of
75 bytes failed before mutation. With 76 bytes, 40 replacement, 16 scratch
and 20 upload bytes passed together at one fence.

After moving directory preparation before the fence and splitting upload
buffers at page boundaries, all eight `resident_chunk` tests passed again.
The same 4096-byte pages retained 8196 extra bytes of working space.
Median admission was 975 µs at 393216 bytes and 3777 µs at 3145728 bytes
with concurrent compilation. Constant space does not imply constant
wall-clock latency.
