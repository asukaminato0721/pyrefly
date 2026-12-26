/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use std::fmt;
use std::fmt::Debug;
use std::path::PathBuf;
use std::sync::Arc;

use pyrefly_derive::TypeEq;
use pyrefly_derive::Visit;
use pyrefly_derive::VisitMut;
use pyrefly_python::module::Module;
use pyrefly_python::module_name::ModuleName;
use pyrefly_python::module_path::ModulePath;
use pyrefly_types::callable::Param;
use pyrefly_types::class::Class;
use pyrefly_types::class::ClassType;
use pyrefly_types::def_path::DefPath;
use pyrefly_types::env::TypeEnv;
use pyrefly_types::function::Deprecation;
use pyrefly_types::function::FuncDefIndex;
use pyrefly_types::function::FuncMetadata;
use pyrefly_types::keywords::TypeMap;
use pyrefly_types::quantified::Quantified;
use pyrefly_types::type_level_dsl::ParsedTypeShapeDslFunction;
use pyrefly_types::types::TParams;
use pyrefly_types::types::Type;
use pyrefly_util::display::DisplayWith;
use pyrefly_util::display::DisplayWithCtx;
use ruff_python_ast::name::Name;
use starlark_map::small_map::SmallMap;

/// Information about the function def before decorators are applied. The metadata stored here
/// includes information from decorators, like @classmethod.
#[derive(Clone, Debug, Visit, VisitMut, TypeEq, PartialEq, Eq)]
pub(crate) struct UndecoratedFunction {
    pub(crate) def_index: FuncDefIndex,
    pub(crate) metadata: FuncMetadata,
    /// The decorators applied to the function, with their position in its decorator list.
    pub(crate) decorators: Box<[(Type, usize)]>,
    pub(crate) tparams: Arc<TParams>,
    pub(crate) params: Vec<Param>,
    pub(crate) paramspec: Option<Quantified>,
    pub(crate) defining_cls: Option<Class>,
    pub(crate) type_shape_dsl_def: Option<Arc<ParsedTypeShapeDslFunction>>,
    /// Maps parameter names to their resolved types - used to connect
    /// FunctionParameter and KeyUndecoratedFunction.
    pub(crate) resolved_param_types: SmallMap<Name, Type>,
}

/// Answer for BindingDecorator
#[derive(Clone, Debug, Visit, VisitMut, TypeEq, PartialEq, Eq)]
pub(crate) struct Decorator {
    pub(crate) ty: Type,
    pub(crate) deprecation: Option<Deprecation>,
}

impl<'e> DisplayWith<dyn TypeEnv + 'e> for Decorator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>, env: &(dyn TypeEnv + 'e)) -> fmt::Result {
        write!(f, "Decorator[{}]", self.ty.display_with(env))
    }
}

/// Decorators that need special handling
pub(crate) enum SpecialDecorator<'a> {
    Overload,
    StaticMethod(Name),
    ClassMethod(Name),
    Property(Name, Option<ClassType>),
    CachedProperty(Name, Option<ClassType>),
    EnumMember,
    Override,
    Final,
    Deprecated(&'a Deprecation),
    PropertySetter(&'a Type),
    PropertyDeleter(&'a Type),
    DataclassTransformCall(&'a TypeMap),
    EnumNonmember,
    AbstractMethod,
    NoTypeCheck,
    DefinesAssertShape,
    DisjointBase,
    SingleDispatchMethod,
}

impl UndecoratedFunction {
    pub(crate) fn recursive() -> Self {
        UndecoratedFunction {
            def_index: FuncDefIndex::new(DefPath::top_level()),
            metadata: FuncMetadata::synthesized(
                &Module::new(
                    ModuleName::from_str("__undecorated_function_recursive__"),
                    ModulePath::filesystem(PathBuf::default()),
                    Arc::new("".to_owned()),
                ),
                None,
                Name::default(),
            ),
            decorators: Box::from([]),
            tparams: Arc::new(TParams::default()),
            params: Vec::new(),
            paramspec: None,
            defining_cls: None,
            type_shape_dsl_def: None,
            resolved_param_types: SmallMap::new(),
        }
    }
}

impl<'e> DisplayWith<dyn TypeEnv + 'e> for UndecoratedFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>, env: &(dyn TypeEnv + 'e)) -> fmt::Result {
        write!(f, "def {}: ...", self.metadata.kind.function_name(env))
    }
}
