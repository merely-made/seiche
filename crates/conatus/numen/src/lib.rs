pub mod eval;
#[cfg(feature = "field-burn")]
pub mod lower_burn;
pub mod projection;
pub mod registry;
pub mod responsive_path;
#[cfg(feature = "field-rhai")]
pub mod rhai_bindings;

pub use fieldbook::{coupling, edge_path, field, field_ast};
pub use fieldbook::coupling::{COUPLING_VOCAB, Coupling, CouplingResponse, NodeSelector};
pub use fieldbook::edge_path::{EdgePath, EdgePathRule};
pub use eval::{eval_scalar, eval_vector, grad_scalar};
pub use fieldbook::field::{CouplingId, Field, FieldDefinition, FieldExtent, FieldId, FieldLifecycle};
pub use fieldbook::field_ast as ast;
pub use fieldbook::field_ast::{Falloff, ScalarField, VectorField};
pub use projection::{FieldProjection, FieldProjectionBuilder};
pub use registry::{FieldDef, FieldRegistry};
pub use responsive_path::{
    MAX_COMPATIBILITY_KEY_BYTES, MAX_CONTROL_POINTS, MAX_FIELD_AST_DEPTH, MAX_FIELD_AST_NODES,
    MAX_FIELDS, MAX_ITERATIONS, MAX_LINKS, PathField, ResponsiveLink, ResponsivePath,
    ResponsivePathConfig, ResponsivePathError, evaluate_responsive_paths,
};
