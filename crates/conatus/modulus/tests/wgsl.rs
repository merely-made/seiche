// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! `BRICK_DDA_WGSL` validates under wgpu's naga, and its `BrickTraceSpace`
//! lays out as the Rust struct does (S4's pointer base, 64 bytes).

use std::mem::{offset_of, size_of};

use modulus::{BRICK_DDA_WGSL, BrickTraceSpace};
use naga::valid::{Capabilities, ValidationFlags, Validator};

#[test]
fn the_shared_wgsl_validates_and_matches_the_trace_space() {
    let module = naga::front::wgsl::parse_str(BRICK_DDA_WGSL).expect("the WGSL parses");
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .expect("the WGSL validates");
    let (_, ty) = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some("BrickTraceSpace"))
        .expect("the WGSL declares BrickTraceSpace");
    let naga::TypeInner::Struct { members, span } = &ty.inner else {
        panic!("BrickTraceSpace is a struct");
    };
    let layout: Vec<_> = members
        .iter()
        .map(|member| (member.name.as_deref().unwrap_or(""), member.offset))
        .collect();
    assert_eq!(
        layout,
        [
            ("world_min", 0),
            ("pointer_extent", 16),
            ("atlas_slots", 32),
            ("pointer_base", 48),
        ]
    );
    assert_eq!(*span, 64);
    assert_eq!(size_of::<BrickTraceSpace>(), 64);
    assert_eq!(
        [
            offset_of!(BrickTraceSpace, world_min),
            offset_of!(BrickTraceSpace, pointer_extent),
            offset_of!(BrickTraceSpace, atlas_slots),
            offset_of!(BrickTraceSpace, pointer_base),
        ],
        [0, 16, 32, 48]
    );
}
