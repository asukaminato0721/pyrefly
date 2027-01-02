/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! Type checker cases that use only the test harness, not compiler internals.

#[path = "../lib/test/harness.rs"]
pub mod harness;

#[path = "check"]
mod test {
    pub(crate) use pyrefly::library::library::library::library as api;

    use crate::harness as util;

    mod abstract_methods;
    mod annotation;
    mod assign;
    mod assign_any;
    mod attribute_narrow;
    mod callable;
    mod calls;
    mod class_overrides;
    mod class_subtyping;
    mod class_super;
    mod contextual;
    mod dataclass_transform;
    mod dataclasses;
    mod decorators;
    mod delayed_inference;
    mod descriptors;
    mod dict;
    mod docstring_param_types;
    mod explicit_any;
    mod flow_branching;
    mod generic_basic;
    mod generic_callable_degeneracy;
    mod generic_legacy;
    mod generic_restrictions;
    mod generic_sub;
    mod higher_order;
    mod index_shape;
    mod intersection_calls;
    mod literal;
    mod map_int_tuples;
    mod map_int_tuples_evaluation;
    mod named_ints;
    mod named_tuple;
    mod natural;
    mod new_type;
    mod nn_module;
    mod operators;
    mod overload;
    mod paramspec;
    mod paramspec_variance;
    mod pattern_match;
    mod protocol;
    mod pytorch_efficiency_lint;
    mod recursive_alias;
    mod redundant_cast;
    mod regular_nested_list;
    mod returns;
    mod scope;
    mod self_cls_default;
    mod semantic_syntax_errors;
    mod sentinel;
    mod shaped;
    mod shaped_comments;
    mod simple;
    mod slots;
    mod sqlalchemy;
    mod struct_format;
    mod subscript_narrow;
    mod sys_info;
    mod type_lookup;
    mod type_lookup_popen;
    mod type_projections;
    mod type_var_tuple;
    mod type_var_tuple_variance;
    mod type_var_use;
    mod type_variable_scope;
    mod typeform;
    mod typing_self;
    mod unhashable;
    mod unittest_mock_patch;
    mod unnecessary_comparison;
    mod unnecessary_type_conversion;
    mod unsafe_multiple_inheritance;
    mod unused_call_result;
    mod var_resolution;
    mod yields;
}
