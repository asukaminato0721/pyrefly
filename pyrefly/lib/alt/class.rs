/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

pub(crate) mod attrs;
pub(crate) mod class_field;
mod class_metadata;
mod classdef;
mod dagster;
pub(crate) mod dataclass;
pub(crate) mod django;
pub(crate) mod enums;
mod factory_boy;
mod named_tuple;
mod new_type;
mod pydantic;
mod pydantic_lax;
mod synthesized_classes_shared;
pub(crate) mod targs;
mod targs_cursor;
mod total_ordering;
mod tparams;
mod tuple;
pub(crate) mod typed_dict;
pub(crate) mod variance_inference;
