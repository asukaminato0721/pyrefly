/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use std::borrow::Cow;

use dupe::Clone_;
use dupe::Copy_;
use dupe::Dupe_;
use pyrefly_python::module_key::ModuleKey;
use pyrefly_types::callable::Required;
use pyrefly_types::class::Class;
use pyrefly_types::class::ClassDef;
use pyrefly_types::class::ClassType;
use pyrefly_types::declaration::DeclarationId;
use pyrefly_types::declaration::DeclarationRow;
use pyrefly_types::env::TypeEnv;
use pyrefly_types::function::FuncDef;
use pyrefly_types::function::FuncDefId;
use pyrefly_types::literal::LitEnum;
use pyrefly_types::literal::LitStyle;
use pyrefly_types::quantified::TParamDecl;
use pyrefly_types::sentinel::Sentinel;
use pyrefly_types::stdlib::Stdlib;
use pyrefly_types::type_alias::TypeAlias;
use pyrefly_types::type_alias::TypeAliasData;
use pyrefly_types::type_alias::TypeAliasDef;
use pyrefly_types::type_alias::TypeAliasIndex;
use pyrefly_types::type_alias::TypeAliasRef;
use pyrefly_types::type_var::PreInferenceVariance;
use pyrefly_types::type_var::Restriction;
use pyrefly_types::typed_dict::ExtraItems;
use pyrefly_types::typed_dict::TypedDictField;
use pyrefly_types::types::BoundMethod;
use pyrefly_types::types::Forall;
use pyrefly_types::types::Forallable;
use pyrefly_types::types::TParams;
use pyrefly_types::types::Type;
use ruff_python_ast::name::Name;
use starlark_map::small_map::SmallMap;
use starlark_map::small_set::SmallSet;

use crate::alt::answers::LookupAnswer;
use crate::alt::answers_solver::AnswersSolver;
use crate::alt::callable::CallArg;
use crate::alt::callable::CallKeyword;
use crate::alt::class::variance_inference::VarianceMap;
use crate::alt::overload::ArgsExpander;
use crate::binding::binding::KeyVariance;
use crate::error::collector::ErrorCollector;
use crate::solver::solver::QuantifiedHandle;
use crate::solver::solver::SubsetError;

/// `TypeOrder` provides a minimal API allowing `Subset` to request additional
/// information about types that may be required for solving bindings
///
/// This is needed for cases like the nominal type order and structural types where
/// the `Type` object itself does not contain enough information to determine
/// subset relations.
#[derive(Clone_, Copy_, Dupe_)]
pub(crate) struct TypeOrder<'solver, Ans: LookupAnswer>(
    &'solver AnswersSolver<'solver, 'solver, Ans>,
);

/// Every method delegates to the solver, so a `TypeOrder` reads the same data as its solver.
impl<Ans: LookupAnswer> TypeEnv for TypeOrder<'_, Ans> {
    fn stdlib(&self) -> &Stdlib {
        self.0.stdlib
    }

    fn raw_monomorphic_alias_body(&self, alias: &TypeAliasRef) -> Option<&Type> {
        self.0.raw_monomorphic_alias_body(alias)
    }

    fn class_def<'a>(&'a self, cls: &'a Class) -> &'a ClassDef {
        self.0.class_def(cls)
    }

    fn class_tparams<'a>(&'a self, cls: &'a Class) -> &'a TParams {
        self.0.class_tparams(cls)
    }

    fn func_def<'a>(&'a self, id: &'a FuncDefId) -> &'a FuncDef {
        self.0.func_def(id)
    }

    fn type_alias_def(&self, module: ModuleKey, index: TypeAliasIndex) -> &TypeAliasDef {
        self.0.type_alias_def(module, index)
    }

    fn declaration(&self, module: ModuleKey, id: DeclarationId) -> &DeclarationRow {
        self.0.declaration(module, id)
    }

    fn sentinel_name(&self, sentinel: &Sentinel) -> &Name {
        self.0.sentinel_name(sentinel)
    }

    fn declared_restriction<'a>(&'a self, decl: &'a TParamDecl) -> &'a Restriction {
        self.0.declared_restriction(decl)
    }

    fn declared_variance(&self, decl: &TParamDecl) -> PreInferenceVariance {
        self.0.declared_variance(decl)
    }

    fn declared_default<'a>(&'a self, decl: &'a TParamDecl) -> Option<&'a Type> {
        self.0.declared_default(decl)
    }
}

impl<'solver, Ans: LookupAnswer> TypeOrder<'solver, Ans> {
    pub(crate) fn new(solver: &'solver AnswersSolver<'solver, 'solver, Ans>) -> Self {
        Self(solver)
    }

    #[allow(dead_code)]
    pub(crate) fn is_debug(self) -> bool {
        self.0.is_debug()
    }

    pub(crate) fn has_active_scc(self) -> bool {
        self.0.has_active_scc()
    }

    pub(crate) fn scc_local_reads(self) -> u64 {
        self.0.stack().scc_local_reads()
    }

    pub(crate) fn stdlib(self) -> &'solver Stdlib {
        self.0.stdlib
    }

    pub(crate) fn has_superclass(self, got: &Class, want: &Class) -> bool {
        self.0.has_superclass(got, want)
    }

    pub(crate) fn as_superclass(self, class: &ClassType, want: &Class) -> Option<ClassType> {
        self.0.as_superclass(class, want)
    }

    pub(crate) fn as_class_type_unchecked(self, class: &Class) -> ClassType {
        self.0.as_class_type_unchecked(class)
    }

    pub(crate) fn has_metaclass(self, cls: &Class, metaclass: &ClassType) -> bool {
        let metadata = self.0.get_metadata_for_class(cls);
        self.0
            .as_superclass(metadata.metaclass(self.stdlib()), metaclass.class_object())
            .as_ref()
            == Some(metaclass)
    }

    pub(crate) fn is_protocol(self, cls: &Class) -> bool {
        cls.is_protocol(&self)
    }

    pub(crate) fn is_subclassable(self, cls: &Class) -> bool {
        self.0.is_subclassable(cls)
    }

    pub(crate) fn is_provably_disjoint(self, left: &Type, right: &Type) -> bool {
        self.0.is_provably_disjoint(left, right)
    }

    pub(crate) fn is_new_type(self, cls: &Class) -> bool {
        self.0.get_metadata_for_class(cls).is_new_type()
    }

    pub(crate) fn get_protocol_member_names(self, cls: &Class) -> SmallSet<Name> {
        let meta = self.0.get_metadata_for_class(cls);
        if let Some(proto) = meta.protocol_metadata() {
            proto.members.clone()
        } else {
            SmallSet::new()
        }
    }

    pub(crate) fn enum_literal_covers_class(self, cls: &Class, member: &Name) -> bool {
        self.0.enum_literal_covers_class(cls, member)
    }

    pub(crate) fn get_expandable_enum_member_count(self, cls: &Class) -> Option<usize> {
        self.0.get_expandable_enum_member_count(cls)
    }

    pub(crate) fn has_attr(self, ty: &Type, name: &Name) -> bool {
        self.0.has_attr(ty, name)
    }

    pub(crate) fn instance_as_dunder_call(self, class_type: &ClassType) -> Option<Type> {
        self.0.instance_as_dunder_call(class_type)
    }

    pub(crate) fn enum_literal_as_dunder_call(
        self,
        lit: &LitEnum,
        style: LitStyle,
    ) -> Option<Type> {
        self.0.enum_literal_as_dunder_call(lit, style)
    }

    pub(crate) fn is_protocol_subset_at_attr(
        self,
        got: &Type,
        protocol: &ClassType,
        name: &Name,
        is_subset: &mut dyn FnMut(&Type, &Type) -> Result<(), SubsetError>,
    ) -> Result<(), SubsetError> {
        self.0
            .is_protocol_subset_at_attr(got, protocol, name, is_subset)
    }

    pub(crate) fn coinductive_assumptions_used(self) -> bool {
        self.0.coinductive_assumptions_used()
    }

    pub(crate) fn set_coinductive_assumptions_used(self, value: bool) {
        self.0.set_coinductive_assumptions_used(value)
    }

    pub(crate) fn as_tuple_type(self, cls: &ClassType) -> Option<Type> {
        self.0.as_tuple(cls).map(Type::Tuple)
    }

    pub(crate) fn extends_any(self, cls: &Class) -> bool {
        self.0.extends_any(cls)
    }

    pub(crate) fn promote_silently(self, cls: &Class) -> Type {
        self.0.promote_silently(cls)
    }

    pub(crate) fn is_typed_dict_class(self, cls: &Class) -> bool {
        self.0.is_typed_dict_class(cls)
    }

    pub(crate) fn typed_dict_fields(
        self,
        typed_dict: &ClassType,
    ) -> SmallMap<Name, TypedDictField> {
        self.0.typed_dict_fields(typed_dict)
    }

    pub(crate) fn typed_dict_field(
        self,
        typed_dict: &ClassType,
        name: &Name,
    ) -> Option<TypedDictField> {
        self.0.typed_dict_field(typed_dict, name)
    }

    pub(crate) fn typed_dict_field_requiredness(
        self,
        typed_dict: &ClassType,
    ) -> SmallMap<Name, bool> {
        self.0.typed_dict_field_requiredness(typed_dict)
    }

    pub(crate) fn typed_dict_kw_param_info(
        self,
        typed_dict: &ClassType,
    ) -> Vec<(Name, Type, Required)> {
        self.0.typed_dict_kw_param_info(typed_dict)
    }

    pub(crate) fn typed_dict_extra_items(self, typed_dict: &ClassType) -> ExtraItems {
        self.0.typed_dict_extra_items(typed_dict)
    }

    pub(crate) fn get_typed_dict_value_type(self, typed_dict: &ClassType) -> Type {
        self.0.get_typed_dict_value_type(typed_dict)
    }

    pub(crate) fn get_typed_dict_value_type_as_builtins_dict(
        self,
        typed_dict: &ClassType,
    ) -> Option<Type> {
        self.0
            .get_typed_dict_value_type_as_builtins_dict(typed_dict)
    }

    pub(crate) fn get_variance_from_class(self, cls: &Class) -> &'solver VarianceMap {
        self.0
            .get_from_class(cls, &KeyVariance(cls.index()))
            .unwrap_or(VarianceMap::empty())
    }

    pub(crate) fn constructor_to_callable(self, cls: &ClassType) -> Type {
        self.0.constructor_to_callable(cls)
    }

    pub(crate) fn constructor_to_callable_for_class_def(self, cls: &Class) -> Type {
        self.0.constructor_to_callable_for_class_def(cls)
    }

    pub(crate) fn constructor_to_callable_for_type_of(self, inner: &Type) -> Option<Type> {
        self.0.constructor_to_callable_for_type_of(inner)
    }

    pub(crate) fn instantiate_fresh_forall(
        self,
        forall: Forall<Forallable>,
    ) -> (QuantifiedHandle, Type) {
        self.0.instantiate_fresh_forall(forall)
    }

    pub(crate) fn bind_boundmethod(
        self,
        m: &BoundMethod,
        is_subset: &mut dyn FnMut(&Type, &Type) -> bool,
    ) -> Option<Type> {
        self.0.bind_boundmethod(m, is_subset)
    }

    pub(crate) fn get_type_alias<'b>(self, ta: &'b TypeAliasData) -> Cow<'b, TypeAlias>
    where
        'solver: 'b,
    {
        self.0.get_type_alias(ta)
    }

    pub(crate) fn untype_alias(self, ta: &TypeAliasData) -> Type {
        self.0.untype_alias(ta)
    }

    pub(crate) fn args_expander(
        self,
        posargs: Vec<CallArg<'solver>>,
        keywords: Vec<CallKeyword<'solver>>,
    ) -> ArgsExpander<'solver, Ans> {
        ArgsExpander::new(posargs, keywords, self.0)
    }

    pub(crate) fn error_swallower(self) -> ErrorCollector {
        self.0.error_swallower()
    }
}
