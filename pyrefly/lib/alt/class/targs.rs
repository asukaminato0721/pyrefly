/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use std::sync::Arc;

use dupe::Dupe;
use pyrefly_config::error_kind::ErrorKind;
use pyrefly_types::callable::Callable;
use pyrefly_types::callable::Param;
use pyrefly_types::callable::ParamList;
use pyrefly_types::callable::Params;
use pyrefly_types::callable::PrefixParam;
use pyrefly_types::callable::Required;
use pyrefly_types::class::Class;
use pyrefly_types::class::ClassType;
use pyrefly_types::dimension::Int;
use pyrefly_types::dimension::gradual_size;
use pyrefly_types::display::TypeDisplayContext;
use pyrefly_types::function::Function;
use pyrefly_types::literal::Lit;
use pyrefly_types::quantified::AnchorIndex;
use pyrefly_types::quantified::Quantified;
use pyrefly_types::quantified::QuantifiedAnchor;
use pyrefly_types::quantified::QuantifiedId;
use pyrefly_types::quantified::QuantifiedIdentity;
use pyrefly_types::quantified::QuantifiedKind;
use pyrefly_types::quantified::QuantifiedOrigin;
use pyrefly_types::simplify::unions;
use pyrefly_types::tuple::Tuple;
use pyrefly_types::type_alias::TypeAliasData;
use pyrefly_types::type_var::PreInferenceVariance;
use pyrefly_types::type_var::Restriction;
use pyrefly_types::type_var::Variance;
use pyrefly_types::types::BoundMethodType;
use pyrefly_types::types::Forall;
use pyrefly_types::types::Forallable;
use pyrefly_types::types::OverloadType;
use pyrefly_types::types::Substitution;
use pyrefly_types::types::TArgs;
use pyrefly_types::types::TParams;
use pyrefly_types::types::Type;
use pyrefly_types::types::TypeProjection;
use pyrefly_util::display::commas_iter;
use pyrefly_util::display::count;
use pyrefly_util::prelude::SliceExt;
use pyrefly_util::visit::VisitMut;
use ruff_python_ast::name::Name;
use ruff_text_size::TextRange;
use starlark_map::small_map::SmallMap;

use crate::alt::answers::LookupAnswer;
use crate::alt::answers_solver::AnswersSolver;
use crate::alt::class::targs_cursor::TArgsCursor;
use crate::alt::solve::AliasExpansionBudget;
use crate::alt::solve::AliasTooComplex;
use crate::error::collector::ErrorCollector;
use crate::error::context::TypeCheckContext;
use crate::error::context::TypeCheckKind;
use crate::solver::shape::type_as_intvar_solution;
use crate::solver::solver::QuantifiedHandle;

/// Polarity of a type position when substituting use-site type projections.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProjectionPolarity {
    Covariant,
    Contravariant,
}

impl ProjectionPolarity {
    fn flip(self) -> Self {
        match self {
            Self::Covariant => Self::Contravariant,
            Self::Contravariant => Self::Covariant,
        }
    }
}

enum ProjectedArg {
    Exact(Type),
    Projected { lower: Type, upper: Type },
}

/// Format a generic entity for implicit-any error messages, e.g.
/// `` class `Foo[T, *Ts]` `` (or `` class `Foo` `` when there are no tparams).
fn format_generic_entity(noun: &str, name: &Name, tparams: &TParams) -> String {
    if tparams.is_empty() {
        format!("{noun} `{name}`")
    } else {
        format!(
            "{noun} `{name}[{}]`",
            commas_iter(|| tparams.iter().map(|t| t.display_name_with_prefix()))
        )
    }
}

impl<'ctx, 'answer, Ans: LookupAnswer> AnswersSolver<'ctx, 'answer, Ans> {
    /// Silently promotes a Class to a ClassType, using default type arguments. It is up to the
    /// caller to ensure they are not calling this method on a TypedDict class, which should be
    /// promoted to TypedDict instead of ClassType.
    pub(crate) fn promote_nontypeddict_silently_to_classtype(&self, cls: &Class) -> ClassType {
        ClassType::new(
            cls.dupe(),
            self.get_class_tparams(cls)
                .map_or_else(TArgs::default, |tparams| {
                    self.create_default_targs(tparams.dupe(), None)
                }),
        )
    }

    fn specialize_impl(
        &self,
        cls: &Class,
        targs: Vec<Type>,
        range: TextRange,
        validate_restriction: bool,
        errors: &ErrorCollector,
    ) -> Type {
        let tparams = self.get_class_tparams(cls);

        // We didn't find any type parameters for this class, but it may have ones we don't know about if:
        // - the class inherits from Any, or
        // - the class inherits from Generic[...] or Protocol [...]. We probably dropped the type
        //   arguments because we found an error in them.
        let has_unknown_tparams = tparams.is_none() && {
            let metadata = self.get_metadata_for_class(cls);
            metadata.has_base_any() || metadata.has_generic_base_class()
        };

        let targs = if !targs.is_empty() && has_unknown_tparams {
            // Accept any number of arguments (by ignoring them).
            TArgs::default()
        } else {
            self.create_targs(
                cls.name(self),
                tparams.unwrap_or(TParams::empty_arc()).dupe(),
                targs,
                range,
                validate_restriction,
                errors,
            )
        };
        self.type_of_instance(cls, targs)
    }

    /// Given a class or typed dictionary and some (explicit) type arguments, construct a `Type`
    /// that represents the type of an instance of the class or typed dictionary with those `targs`.
    ///
    /// Note how this differs from `promote` and `instantiate`:
    /// specialize(list, [int]) == list[int]
    /// promote(list) == list[Any]
    /// instantiate(list) == list[T]
    pub(crate) fn specialize(
        &self,
        cls: &Class,
        targs: Vec<Type>,
        range: TextRange,
        errors: &ErrorCollector,
    ) -> Type {
        self.specialize_impl(cls, targs, range, true, errors)
    }

    pub(crate) fn specialize_in_base_class(
        &self,
        cls: &Class,
        targs: Vec<Type>,
        range: TextRange,
        errors: &ErrorCollector,
    ) -> Type {
        self.specialize_impl(cls, targs, range, false, errors)
    }

    fn specialize_forall_impl(
        &self,
        forall: Forall<Forallable>,
        targs: Vec<Type>,
        range: TextRange,
        validate_restriction: bool,
        errors: &ErrorCollector,
    ) -> Type {
        let mut budget = AliasExpansionBudget::new();
        let name = forall.body.name(self);
        let Ok(targs) = self.try_create_targs(
            &name,
            forall.tparams.dupe(),
            targs,
            range,
            validate_restriction,
            errors,
            matches!(forall.body, Forallable::TypeAlias(_)).then_some(&mut budget),
        ) else {
            return self.alias_specialization_limit(&name, range, errors);
        };
        self.apply_forall_targs(forall, targs, range, errors, &mut budget)
    }

    fn apply_forall_targs(
        &self,
        forall: Forall<Forallable>,
        targs: TArgs,
        range: TextRange,
        errors: &ErrorCollector,
        budget: &mut AliasExpansionBudget,
    ) -> Type {
        let Forallable::TypeAlias(TypeAliasData::Value(mut alias)) = forall.body else {
            return forall.apply_targs(targs);
        };
        if self.has_projected_targs(&targs) {
            self.substitute_projected_targs_into_type(
                &targs,
                alias.as_type_mut(),
                None,
                ProjectionPolarity::Covariant,
                false,
            );
            return Forallable::TypeAlias(TypeAliasData::Value(alias)).as_type();
        }
        if budget.substitute(alias.as_type_mut(), &targs, 0).is_err() {
            return self.alias_specialization_limit(&alias.name, range, errors);
        }
        Forallable::TypeAlias(TypeAliasData::Value(alias)).as_type()
    }

    pub(crate) fn has_projected_targs(&self, targs: &TArgs) -> bool {
        targs.as_slice().iter().any(|ty| match ty {
            Type::Projection(_) => true,
            Type::Var(v) => self.solver().var_is_projection(*v),
            _ => false,
        })
    }

    /// Substitute `targs` into an ancestor `ClassType` (for superclass lookup), preserving
    /// soundness when `targs` contains use-site type projections.
    #[inline(never)]
    pub(crate) fn substitute_class_type_with_targs(
        &self,
        ancestor: &ClassType,
        targs: &TArgs,
    ) -> ClassType {
        if !self.has_projected_targs(targs) {
            return ancestor.substitute_with(&targs.substitution(), self);
        }
        let mut ty = self.heap.mk_class_type(ancestor.clone());
        self.substitute_projected_targs_into_type(
            targs,
            &mut ty,
            None,
            ProjectionPolarity::Covariant,
            false,
        );
        match ty {
            Type::ClassType(cls) => cls,
            _ => unreachable!("covariant projection substitution of a ClassType stays a ClassType"),
        }
    }

    /// Substitute `targs` into `ty` with variance-aware handling of use-site projections.
    ///
    /// When `skip_first_param_flip` is `true`, the first parameter (`self`) of a top-level
    /// method signature is substituted at `pol` rather than `pol.flip()`, because the receiver
    /// shares the existential type argument of the projected instance.
    pub(crate) fn substitute_projected_targs_into_type(
        &self,
        targs: &TArgs,
        ty: &mut Type,
        receiver: Option<&Type>,
        pol: ProjectionPolarity,
        skip_first_param_flip: bool,
    ) {
        if !self.has_projected_targs(targs) {
            match receiver {
                Some(receiver) => targs.substitute_into_member(ty, receiver),
                None => targs.substitute_into_mut(ty),
            }
            return;
        }
        let map: SmallMap<QuantifiedId<'_>, ProjectedArg> = targs
            .iter_paired()
            .map(|(param, arg)| {
                let arg = if matches!(arg, Type::Var(_)) {
                    self.solver().expand(arg.clone(), self)
                } else {
                    arg.clone()
                };
                let entry = match arg {
                    Type::Projection(TypeProjection::Out(upper)) => ProjectedArg::Projected {
                        lower: self.heap.mk_never(),
                        upper: *upper,
                    },
                    Type::Projection(TypeProjection::In(lower)) => ProjectedArg::Projected {
                        lower: *lower,
                        upper: param.upper_bound(self, self.heap),
                    },
                    Type::Projection(TypeProjection::Star) => ProjectedArg::Projected {
                        lower: self.heap.mk_never(),
                        upper: param.upper_bound(self, self.heap),
                    },
                    other => ProjectedArg::Exact(other),
                };
                (param.id(), entry)
            })
            .collect();
        self.subst_type_projected(ty, targs, &map, receiver, pol, skip_first_param_flip);
    }

    fn subst_callable_projected(
        &self,
        callable: &mut Callable,
        targs: &TArgs,
        map: &SmallMap<QuantifiedId<'_>, ProjectedArg>,
        receiver: Option<&Type>,
        pol: ProjectionPolarity,
        skip_first_param_flip: bool,
    ) {
        match &mut callable.params {
            Params::List(params) | Params::Partial(params) => {
                for (i, param) in params.items_mut().iter_mut().enumerate() {
                    let param_pol = if i == 0 && skip_first_param_flip {
                        pol
                    } else {
                        pol.flip()
                    };
                    match param {
                        Param::PosOnly(_, ty, req)
                        | Param::Pos(_, ty, req)
                        | Param::KwOnly(_, ty, req) => {
                            self.subst_type_projected(ty, targs, map, receiver, param_pol, false);
                            if let Required::Optional(Some(default)) = req
                                && let Some(default_ty) = &mut default.ty
                            {
                                self.subst_type_projected(
                                    default_ty, targs, map, receiver, param_pol, false,
                                );
                            }
                        }
                        Param::Varargs(_, ty) | Param::Kwargs(_, ty) => {
                            self.subst_type_projected(ty, targs, map, receiver, param_pol, false);
                        }
                    }
                }
            }
            Params::ParamSpec(prefix, pspec) => {
                for (i, param) in prefix.iter_mut().enumerate() {
                    let param_pol = if i == 0 && skip_first_param_flip {
                        pol
                    } else {
                        pol.flip()
                    };
                    match param {
                        PrefixParam::PosOnly(_, ty, req) | PrefixParam::Pos(_, ty, req) => {
                            self.subst_type_projected(ty, targs, map, receiver, param_pol, false);
                            if let Required::Optional(Some(default)) = req
                                && let Some(default_ty) = &mut default.ty
                            {
                                self.subst_type_projected(
                                    default_ty, targs, map, receiver, param_pol, false,
                                );
                            }
                        }
                    }
                }
                self.subst_type_projected(pspec, targs, map, receiver, pol.flip(), false);
            }
            Params::Ellipsis | Params::Materialization => {}
        }
        self.subst_type_projected(&mut callable.ret, targs, map, receiver, pol, false);
    }

    fn subst_type_projected(
        &self,
        ty: &mut Type,
        targs: &TArgs,
        map: &SmallMap<QuantifiedId<'_>, ProjectedArg>,
        receiver: Option<&Type>,
        pol: ProjectionPolarity,
        skip_first_param_flip: bool,
    ) {
        match ty {
            Type::SelfType(_) => {
                if let Some(receiver) = receiver {
                    *ty = receiver.clone();
                }
            }
            Type::Quantified(q) => {
                if let Some(entry) = map.get(&q.id()) {
                    *ty = match entry {
                        ProjectedArg::Exact(t) => t.clone(),
                        ProjectedArg::Projected { lower, upper } => match pol {
                            ProjectionPolarity::Covariant => upper.clone(),
                            ProjectionPolarity::Contravariant => lower.clone(),
                        },
                    };
                }
            }
            Type::Callable(callable) => {
                self.subst_callable_projected(
                    callable,
                    targs,
                    map,
                    receiver,
                    pol,
                    skip_first_param_flip,
                );
            }
            Type::Function(func) => {
                self.subst_callable_projected(
                    &mut func.signature,
                    targs,
                    map,
                    receiver,
                    pol,
                    skip_first_param_flip,
                );
                if let Some(meta) = &mut func.metadata.flags.property_metadata {
                    self.subst_type_projected(&mut meta.getter, targs, map, receiver, pol, true);
                }
            }
            Type::Forall(forall) => match &mut forall.body {
                Forallable::Function(func) => {
                    self.subst_callable_projected(
                        &mut func.signature,
                        targs,
                        map,
                        receiver,
                        pol,
                        skip_first_param_flip,
                    );
                    if let Some(meta) = &mut func.metadata.flags.property_metadata {
                        self.subst_type_projected(
                            &mut meta.getter,
                            targs,
                            map,
                            receiver,
                            pol,
                            true,
                        );
                    }
                }
                Forallable::Callable(callable) => {
                    self.subst_callable_projected(
                        callable,
                        targs,
                        map,
                        receiver,
                        pol,
                        skip_first_param_flip,
                    );
                }
                Forallable::TypeAlias(ta) => match ta {
                    TypeAliasData::Value(alias) => {
                        self.subst_type_projected(
                            alias.as_type_mut(),
                            targs,
                            map,
                            receiver,
                            pol,
                            false,
                        );
                    }
                    TypeAliasData::Ref(r) => {
                        r.args = Some(targs.clone().without_specialization());
                    }
                },
            },
            Type::Overload(overload) => {
                for sig in overload.signatures.iter_mut() {
                    match sig {
                        OverloadType::Function(func) => {
                            self.subst_callable_projected(
                                &mut func.signature,
                                targs,
                                map,
                                receiver,
                                pol,
                                skip_first_param_flip,
                            );
                        }
                        OverloadType::Forall(forall) => {
                            self.subst_callable_projected(
                                &mut forall.body.signature,
                                targs,
                                map,
                                receiver,
                                pol,
                                skip_first_param_flip,
                            );
                        }
                    }
                }
                if let Some(meta) = &mut overload.metadata.flags.property_metadata {
                    self.subst_type_projected(&mut meta.getter, targs, map, receiver, pol, true);
                }
            }
            Type::BoundMethod(bm) => {
                self.subst_type_projected(&mut bm.obj, targs, map, receiver, pol, false);
                match &mut bm.func {
                    BoundMethodType::Function(func) => {
                        self.subst_callable_projected(
                            &mut func.signature,
                            targs,
                            map,
                            receiver,
                            pol,
                            true,
                        );
                    }
                    BoundMethodType::Forall(forall) => {
                        self.subst_callable_projected(
                            &mut forall.body.signature,
                            targs,
                            map,
                            receiver,
                            pol,
                            true,
                        );
                    }
                    BoundMethodType::Overload(overload) => {
                        for sig in overload.signatures.iter_mut() {
                            match sig {
                                OverloadType::Function(func) => {
                                    self.subst_callable_projected(
                                        &mut func.signature,
                                        targs,
                                        map,
                                        receiver,
                                        pol,
                                        true,
                                    );
                                }
                                OverloadType::Forall(forall) => {
                                    self.subst_callable_projected(
                                        &mut forall.body.signature,
                                        targs,
                                        map,
                                        receiver,
                                        pol,
                                        true,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            Type::ClassType(cls) | Type::SpecializedClassDef(cls) => {
                let class_obj = cls.class_object().dupe();
                let mentions_projected = |t: &Type| {
                    t.any(|leaf| {
                        matches!(leaf, Type::Quantified(q)
                            if matches!(map.get(&q.id()), Some(ProjectedArg::Projected { .. })))
                    })
                };
                let any_projected_in_args = cls.targs().as_slice().iter().any(mentions_projected);
                if !any_projected_in_args {
                    cls.visit_mut(&mut |child| {
                        self.subst_type_projected(child, targs, map, receiver, pol, false);
                    });
                    return;
                }
                let variances = self.type_order().get_variance_from_class(&class_obj);
                let mut collapse_to_never = false;
                for (param, arg) in cls.targs_mut().iter_paired_mut() {
                    if !mentions_projected(arg) {
                        self.subst_type_projected(arg, targs, map, receiver, pol, false);
                        continue;
                    }
                    match arg {
                        Type::Projection(TypeProjection::Out(inner)) => {
                            self.subst_type_projected(inner, targs, map, receiver, pol, false);
                        }
                        Type::Projection(TypeProjection::In(inner)) => {
                            self.subst_type_projected(
                                inner,
                                targs,
                                map,
                                receiver,
                                pol.flip(),
                                false,
                            );
                        }
                        Type::Projection(TypeProjection::Star) => {}
                        _ => {
                            let variance = variances.get(param.name());
                            match variance {
                                Variance::Covariant => {
                                    self.subst_type_projected(
                                        arg, targs, map, receiver, pol, false,
                                    );
                                }
                                Variance::Contravariant => {
                                    self.subst_type_projected(
                                        arg,
                                        targs,
                                        map,
                                        receiver,
                                        pol.flip(),
                                        false,
                                    );
                                }
                                Variance::Invariant | Variance::Bivariant => {
                                    let mut lo = arg.clone();
                                    let mut hi = arg.clone();
                                    self.subst_type_projected(
                                        &mut lo,
                                        targs,
                                        map,
                                        receiver,
                                        ProjectionPolarity::Contravariant,
                                        false,
                                    );
                                    self.subst_type_projected(
                                        &mut hi,
                                        targs,
                                        map,
                                        receiver,
                                        ProjectionPolarity::Covariant,
                                        false,
                                    );
                                    if lo == hi {
                                        *arg = hi;
                                    } else if pol == ProjectionPolarity::Covariant {
                                        *arg = if lo.is_never() {
                                            if hi == param.upper_bound(self, self.heap) {
                                                self.heap.mk_star_projection()
                                            } else {
                                                self.heap.mk_out_projection(hi)
                                            }
                                        } else {
                                            self.heap.mk_in_projection(lo)
                                        };
                                    } else {
                                        collapse_to_never = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                if collapse_to_never {
                    *ty = self.heap.mk_never();
                    return;
                }
                for arg in cls.targs_mut().as_mut() {
                    arg.transform_mut(&mut |x| {
                        if let Type::Union(u) = x {
                            *x = u.map_members(|members| unions(members, self, self.heap));
                        }
                    });
                }
            }
            Type::Union(u) => {
                for member in &mut u.members {
                    self.subst_type_projected(member, targs, map, receiver, pol, false);
                }
                *ty = u.map_members(|members| unions(members, self, self.heap));
            }
            Type::TypeAlias(ta) | Type::UntypedAlias(ta)
                if matches!(**ta, TypeAliasData::Ref(_)) =>
            {
                if let TypeAliasData::Ref(r) = &mut **ta {
                    r.args = Some(targs.clone().without_specialization());
                } else {
                    unreachable!("guarded by matches! above");
                }
            }
            _ => {
                ty.recurse_mut(&mut |child| {
                    self.subst_type_projected(child, targs, map, receiver, pol, false);
                });
            }
        }
    }

    fn alias_specialization_limit(
        &self,
        name: &Name,
        range: TextRange,
        errors: &ErrorCollector,
    ) -> Type {
        self.error(
            errors,
            range,
            ErrorKind::TypeAliasTooComplex,
            format!("Type alias `{name}` exceeds the checker's specialization complexity limit"),
        )
    }

    pub(crate) fn specialize_forall(
        &self,
        forall: Forall<Forallable>,
        targs: Vec<Type>,
        range: TextRange,
        errors: &ErrorCollector,
    ) -> Type {
        self.specialize_forall_impl(forall, targs, range, true, errors)
    }

    pub(crate) fn specialize_forall_in_base_class(
        &self,
        forall: Forall<Forallable>,
        targs: Vec<Type>,
        range: TextRange,
        errors: &ErrorCollector,
    ) -> Type {
        self.specialize_forall_impl(forall, targs, range, false, errors)
    }

    /// Given a class or typed dictionary, create a `Type` that represents to an instance annotated
    /// with the class or typed dictionary's bare name. This will either have empty type arguments if the
    /// class or typed dictionary is not generic, or type arguments populated with gradual types if
    /// it is (e.g. applying an annotation of `list` to a variable means
    /// `list[Any]`).
    ///
    /// We require a range because depending on the configuration we may raise
    /// a type error when a generic class or typed dictionary is promoted using gradual types.
    ///
    /// Note how this differs from `specialize` and `instantiate`:
    /// specialize(list, [int]) == list[int]
    /// promote(list) == list[Any]
    /// instantiate(list) == list[T]
    pub(crate) fn promote(&self, cls: &Class, range: TextRange, errors: &ErrorCollector) -> Type {
        self.promote_impl(cls, range, errors, None)
    }

    /// Promote a bare generic class while omitting the implicit-Any diagnostic for one parameter.
    pub(crate) fn promote_ignoring_implicit_any_for(
        &self,
        cls: &Class,
        range: TextRange,
        errors: &ErrorCollector,
        ignored: &Quantified,
    ) -> Type {
        self.promote_impl(cls, range, errors, Some(ignored))
    }

    fn promote_impl(
        &self,
        cls: &Class,
        range: TextRange,
        errors: &ErrorCollector,
        ignored_implicit_any: Option<&Quantified>,
    ) -> Type {
        let Some(tparams) = self.get_class_tparams(cls).map(Dupe::dupe) else {
            return self.type_of_instance(cls, TArgs::default());
        };
        let tparams_for_error = tparams.dupe();
        let targs = self.create_default_targs(
            tparams,
            Some(&|tparam: &Quantified| {
                if ignored_implicit_any != Some(tparam) {
                    Self::add_implicit_any_error(
                        errors,
                        range,
                        format_generic_entity("class", cls.name(self), &tparams_for_error),
                        Some(tparam.name().as_str()),
                    );
                }
            }),
        );
        self.type_of_instance(cls, targs)
    }

    pub(crate) fn promote_forall(
        &self,
        forall: Forall<Forallable>,
        range: TextRange,
        errors: &ErrorCollector,
    ) -> Type {
        let tparams = forall.tparams.dupe();
        let tparams_for_error = tparams.dupe();
        let alias_name = forall.body.name(self);
        let mut budget = AliasExpansionBudget::new();
        let Ok(targs) = self.try_create_default_targs(
            tparams,
            Some(&|tparam: &Quantified| {
                Self::add_implicit_any_error(
                    errors,
                    range,
                    format_generic_entity("type alias", &alias_name, &tparams_for_error),
                    Some(tparam.name().as_str()),
                );
            }),
            matches!(forall.body, Forallable::TypeAlias(_)).then_some(&mut budget),
        ) else {
            return self.alias_specialization_limit(&alias_name, range, errors);
        };
        self.apply_forall_targs(forall, targs, range, errors, &mut budget)
    }

    /// Version of `promote` that does not potentially raise errors.
    /// Should only be used for unusual scenarios.
    pub(crate) fn promote_silently(&self, cls: &Class) -> Type {
        let targs = self
            .get_class_tparams(cls)
            .map_or_else(TArgs::default, |tparams| {
                self.create_default_targs(tparams.dupe(), None)
            });
        self.type_of_instance(cls, targs)
    }

    fn targs_of_tparams(&self, class: &Class) -> TArgs {
        self.get_class_tparams(class)
            .map_or_else(TArgs::default, |tparams| {
                TArgs::new(
                    tparams.dupe(),
                    tparams
                        .iter()
                        .map(|q| q.clone().to_type(self.heap))
                        .collect(),
                )
            })
    }

    /// Given a class or typed dictionary, create a `Type` that represents a generic instance of
    /// the class or typed dictionary.
    ///
    /// Note how this differs from `specialize` and `promote`:
    /// specialize(list, [int]) == list[int]
    /// promote(list) == list[Any]
    /// instantiate(list) == list[T]
    pub(crate) fn instantiate(&self, cls: &Class) -> Type {
        self.type_of_instance(cls, self.targs_of_tparams(cls))
    }

    pub(crate) fn instantiate_type_var_tuple(&self) -> (TParams, Type) {
        // Synthetic quantified with no user-visible source location. The anchor is
        // TextRange::default() as a sentinel for "no source position". Alpha-equivalence
        // in TypeEqCtx handles pairing with other synthetic quantifieds correctly.
        let identity = QuantifiedIdentity::new(
            self.module().key(),
            AnchorIndex::first(QuantifiedAnchor::None),
            QuantifiedOrigin::synthetic(),
        );
        let quantified = Quantified::new(
            identity,
            Name::new_static("Ts"),
            QuantifiedKind::TypeVarTuple,
            PreInferenceVariance::Covariant,
        );
        let tparams = TParams::new(vec![quantified.clone()]);
        let tuple_ty = self.heap.mk_tuple(Tuple::unpacked(
            Vec::new(),
            self.heap.mk_quantified(quantified),
            Vec::new(),
        ));
        (tparams, tuple_ty)
    }

    pub(crate) fn instantiate_unbounded_tuple(&self) -> (TParams, Type) {
        // Synthetic quantified with no user-visible source location. The anchor is
        // TextRange::default() as a sentinel for "no source position". Alpha-equivalence
        // in TypeEqCtx handles pairing with other synthetic quantifieds correctly.
        let identity = QuantifiedIdentity::new(
            self.module().key(),
            AnchorIndex::new(QuantifiedAnchor::None, 1),
            QuantifiedOrigin::synthetic(),
        );
        let quantified = Quantified::new(
            identity,
            Name::new_static("T"),
            QuantifiedKind::TypeVar,
            PreInferenceVariance::Covariant,
        );
        let tparams = TParams::new(vec![quantified.clone()]);
        let tuple_ty = self.heap.mk_tuple(Tuple::Unbounded(Box::new(
            self.heap.mk_quantified(quantified),
        )));
        (tparams, tuple_ty)
    }

    /// Gets this Class as a ClassType with its tparams as the arguments. For non-TypedDict
    /// classes, this is the type of an instance of this class. Unless you specifically need the
    /// ClassType inside the Type and know you don't have a TypedDict, you should instead use
    /// AnswersSolver::instantiate() to get an instance type.
    pub(crate) fn as_class_type_unchecked(&self, class: &Class) -> ClassType {
        ClassType::new(class.dupe(), self.targs_of_tparams(class))
    }

    /// Instantiates a class or typed dictionary with fresh variables for its type parameters.
    pub(crate) fn instantiate_fresh_class(&self, cls: &Class) -> (QuantifiedHandle, Type) {
        let ty = self.instantiate(cls);
        match self.get_class_tparams(cls) {
            Some(tparams) => self
                .solver()
                .fresh_quantified(tparams, ty, self.uniques, self),
            None => (QuantifiedHandle::empty(), ty),
        }
    }

    pub(crate) fn instantiate_fresh_forall(
        &self,
        forall: Forall<Forallable>,
    ) -> (QuantifiedHandle, Type) {
        self.solver()
            .fresh_quantified(&forall.tparams, forall.body.as_type(), self.uniques, self)
    }

    pub(crate) fn instantiate_fresh_function(
        &self,
        tparams: &TParams,
        func: Function,
    ) -> (QuantifiedHandle, Function) {
        let (qs, t) = self.solver().fresh_quantified(
            tparams,
            self.heap.mk_function(func),
            self.uniques,
            self,
        );
        match t {
            Type::Function(func) => (qs, *func),
            // We passed a Function to fresh_quantified(), so we know we get a Function back out.
            _ => unreachable!(),
        }
    }

    pub(crate) fn instantiate_fresh_callable(
        &self,
        tparams: &TParams,
        c: Callable,
    ) -> (QuantifiedHandle, Callable) {
        let (qs, t) = self.solver().fresh_quantified(
            tparams,
            self.heap.mk_callable_from(c),
            self.uniques,
            self,
        );
        match t {
            Type::Callable(c) => (qs, *c),
            // We passed a Function to fresh_quantified(), so we know we get a Function back out.
            _ => unreachable!(),
        }
    }

    /// Creates default type arguments for a class, falling back to Any for type parameters without defaults.
    fn create_default_targs(
        &self,
        tparams: Arc<TParams>,
        on_fallback_to_gradual: Option<&dyn Fn(&Quantified)>,
    ) -> TArgs {
        self.try_create_default_targs(tparams, on_fallback_to_gradual, None)
            .expect("type argument defaults with no alias budget cannot exhaust it")
    }

    fn try_create_default_targs(
        &self,
        tparams: Arc<TParams>,
        on_fallback_to_gradual: Option<&dyn Fn(&Quantified)>,
        mut budget: Option<&mut AliasExpansionBudget>,
    ) -> Result<TArgs, AliasTooComplex> {
        if tparams.is_empty() {
            Ok(TArgs::default())
        } else {
            let tys = tparams
                .iter()
                .map(|x| {
                    // TODO(grievejia): This is actually not a 100% accurate way of detecting graudal fallbacks:
                    // it will trigger when the tparam doesn't have a default, but won't trigger if
                    // - The tparam has a default, but that default is another type var without a default.
                    // - The tparam has a default, but part of that default type requires another fallback (e.g. the
                    //   default is `list[Foo]`, where `Foo` is a generic class whose tparam doesn't have a default).
                    //
                    // To make it 100% accurate, we actually need to hook the callback into `as_graudal_type()`. It's doable
                    // but could add a lot of complexities so let's keep it as an exercise in the future.
                    if let Some(f) = on_fallback_to_gradual
                        && x.default(self).is_none()
                    {
                        f(x);
                    }
                    match budget.as_deref_mut() {
                        Some(budget) => budget.gradual_default(x, self),
                        None => Ok(x.as_gradual_type(self)),
                    }
                })
                .collect::<Result<_, _>>()?;
            Ok(TArgs::new(tparams, tys))
        }
    }

    /// Deliberately does not consult `ClassMetadata`. A TypedDict instance is an ordinary
    /// `ClassType`; the sites that need TypedDict behavior check the metadata themselves. This
    /// keeps a class used only as an annotation from forcing its metadata, which would resolve
    /// its bases and cascade up the MRO.
    fn type_of_instance(&self, cls: &Class, targs: TArgs) -> Type {
        self.heap.mk_class_type(ClassType::new(cls.dupe(), targs))
    }

    fn create_targs(
        &self,
        name: &Name,
        tparams: Arc<TParams>,
        targs: Vec<Type>,
        range: TextRange,
        validate_restriction: bool,
        errors: &ErrorCollector,
    ) -> TArgs {
        self.try_create_targs(
            name,
            tparams,
            targs,
            range,
            validate_restriction,
            errors,
            None,
        )
        .expect("type arguments with no alias budget cannot exhaust it")
    }

    fn try_create_targs(
        &self,
        name: &Name,
        tparams: Arc<TParams>,
        targs: Vec<Type>,
        range: TextRange,
        validate_restriction: bool,
        errors: &ErrorCollector,
        budget: Option<&mut AliasExpansionBudget>,
    ) -> Result<TArgs, AliasTooComplex> {
        let nparams = tparams.len();
        let mut targs_cursor = TArgsCursor::new(targs);
        let mut checked_targs = Vec::new();
        for (param_idx, param) in tparams.iter().enumerate() {
            if let Some(arg) = targs_cursor.peek() {
                // Get next type argument
                match param.kind() {
                    QuantifiedKind::TypeVarTuple => {
                        checked_targs.push(self.create_next_typevartuple_arg(
                            targs_cursor.consume_for_typevartuple_arg(param_idx, &tparams),
                            range,
                            errors,
                        ));
                    }
                    QuantifiedKind::ParamSpec if nparams == 1 && !arg.is_kind_param_spec() => {
                        // If the only type param is a ParamSpec and the type argument
                        // is not a parameter expression, then treat the entire type argument list
                        // as a parameter list
                        checked_targs.push(self.create_paramspec_value(
                            targs_cursor.consume_for_paramspec_value(),
                            range,
                            errors,
                        ));
                    }
                    QuantifiedKind::ParamSpec => {
                        checked_targs.push(self.create_next_paramspec_arg(
                            targs_cursor.consume_for_paramspec_arg(),
                            range,
                            errors,
                        ));
                    }
                    QuantifiedKind::TypeVar => {
                        checked_targs.push(self.create_next_typevar_arg(
                            param,
                            targs_cursor.consume_for_typevar_arg(),
                            range,
                            validate_restriction,
                            errors,
                        ));
                    }
                    QuantifiedKind::IntVar => {
                        checked_targs.push(self.create_next_intvar_arg(
                            param,
                            targs_cursor.consume_for_typevar_arg(),
                            range,
                            errors,
                        ));
                    }
                }
            } else {
                // We've run out of arguments, and we have type parameters left to consume.
                self.consume_remaining_tparams(
                    name,
                    &tparams,
                    param_idx,
                    &mut checked_targs,
                    targs_cursor.nargs(),
                    range,
                    errors,
                    budget,
                )?;
                break;
            }
        }
        if targs_cursor.nargs_unconsumed(targs_cursor.nargs()) > 0 {
            self.error(
                errors,
                range,
                ErrorKind::BadSpecialization,
                format!(
                    "Expected {} for `{}`, got {}",
                    count(nparams, "type argument"),
                    name,
                    targs_cursor.nargs()
                ),
            );
        }
        Ok(TArgs::new(tparams, checked_targs))
    }

    fn create_next_typevartuple_arg(
        &self,
        args: &[Type],
        range: TextRange,
        errors: &ErrorCollector,
    ) -> Type {
        let mut prefix = Vec::new();
        let mut middle = Vec::new();
        let mut suffix = Vec::new();
        for arg in args {
            match arg {
                Type::Unpack(inner, ..) if let Type::Tuple(Tuple::Concrete(elts)) = &**inner => {
                    if middle.is_empty() {
                        prefix.extend_from_slice(elts);
                    } else {
                        suffix.extend_from_slice(elts);
                    }
                }
                Type::Unpack(t, ..) => {
                    if !suffix.is_empty() {
                        middle.push(self.heap.mk_unbounded_tuple(self.unions(suffix)));
                        suffix = Vec::new();
                    } else {
                        middle.push((**t).clone())
                    }
                }
                arg => {
                    let arg = if matches!(arg, Type::Projection(_)) {
                        self.error(
                            errors,
                            range,
                            ErrorKind::BadSpecialization,
                            "Type projections cannot be used for a `TypeVarTuple` parameter"
                                .to_owned(),
                        )
                    } else if arg.is_kind_type_var_tuple() {
                        self.error(
                            errors,
                            range,
                            ErrorKind::InvalidTypeVarTuple,
                            "`TypeVarTuple` must be unpacked".to_owned(),
                        )
                    } else {
                        arg.clone()
                    };
                    if middle.is_empty() {
                        prefix.push(arg);
                    } else {
                        suffix.push(arg);
                    }
                }
            }
        }
        match middle.as_slice() {
            [] => self.heap.mk_concrete_tuple(prefix),
            [middle] => self.heap.mk_unpacked_tuple(prefix, middle.clone(), suffix),
            // We can't precisely model unpacking two unbounded iterables, so we'll keep any
            // concrete prefix and suffix elements and merge everything in between into an unbounded tuple
            _ => {
                let middle_types: Vec<Type> = middle
                    .iter()
                    .map(|t| {
                        self.unwrap_iterable(t)
                            .unwrap_or(self.heap.mk_class_type(self.stdlib.object().clone()))
                    })
                    .collect();
                self.heap.mk_unpacked_tuple(
                    prefix,
                    self.heap.mk_unbounded_tuple(self.unions(middle_types)),
                    suffix,
                )
            }
        }
    }

    fn create_paramspec_value(
        &self,
        targs: &[Type],
        range: TextRange,
        errors: &ErrorCollector,
    ) -> Type {
        let params: Vec<Param> = targs.map(|t| {
            let ty = if matches!(t, Type::Projection(_)) {
                self.error(
                    errors,
                    range,
                    ErrorKind::BadSpecialization,
                    "Type projections cannot be used for a `ParamSpec` parameter".to_owned(),
                )
            } else {
                t.clone()
            };
            Param::PosOnly(None, ty, Required::Required)
        });
        self.heap.mk_param_spec_value(ParamList::new(params))
    }

    fn create_next_paramspec_arg(
        &self,
        arg: &Type,
        range: TextRange,
        errors: &ErrorCollector,
    ) -> Type {
        if arg.is_kind_param_spec() {
            arg.clone()
        } else if arg.is_any() {
            // Any is the universal type that is compatible with any ParamSpec.
            // Convert it to Ellipsis, which is the gradual type for ParamSpec.
            Type::Ellipsis
        } else {
            self.error(
                errors,
                range,
                ErrorKind::InvalidParamSpec,
                format!(
                    "Expected a valid ParamSpec expression, got `{}`",
                    self.display(arg.clone())
                ),
            );
            Type::Ellipsis
        }
    }

    fn create_next_typevar_arg(
        &self,
        param: &Quantified,
        arg: &Type,
        range: TextRange,
        validate_restriction: bool,
        errors: &ErrorCollector,
    ) -> Type {
        match arg {
            Type::Unpack(..) => self.error(
                errors,
                range,
                ErrorKind::BadUnpacking,
                format!(
                    "Unpacked argument cannot be used for type parameter {}",
                    param.name()
                ),
            ),
            _ => {
                if arg.is_kind_type_var_tuple() {
                    self.error(
                        errors,
                        range,
                        ErrorKind::InvalidTypeVarTuple,
                        "`TypeVarTuple` must be unpacked".to_owned(),
                    )
                } else if matches!(arg, Type::Ellipsis) {
                    self.error(
                        errors,
                        range,
                        ErrorKind::InvalidAnnotation,
                        "`...` cannot be used for type parameter".to_owned(),
                    )
                } else if arg.is_kind_param_spec() {
                    self.error(
                        errors,
                        range,
                        ErrorKind::InvalidParamSpec,
                        "`ParamSpec` cannot be used for type parameter".to_owned(),
                    )
                } else {
                    // Match the cheap `arg` literal shape before materializing the
                    // parameter's upper bound, so only an integer literal argument
                    // pays for computing the bound.
                    let arg =
                        if let Type::Literal(lit) = arg
                            && let Lit::Int(i) = &lit.value
                            && matches!(param.upper_bound(self, self.heap), Type::Int(_))
                        {
                            Type::Int(i.as_i64().map(Int::Literal).unwrap_or_else(|| {
                                Int::Symbolic(Box::new(Type::Literal(lit.clone())))
                            }))
                        } else {
                            arg.clone()
                        };
                    if validate_restriction {
                        self.validate_restriction(&arg, param, range, errors);
                    }
                    arg
                }
            }
        }
    }

    fn validate_restriction(
        &self,
        arg: &Type,
        param: &Quantified,
        range: TextRange,
        errors: &ErrorCollector,
    ) {
        let (arg, is_projection) = match arg {
            Type::Projection(TypeProjection::Star) => return,
            Type::Projection(TypeProjection::Out(inner) | TypeProjection::In(inner)) => {
                (inner.as_ref(), true)
            }
            _ => (arg, false),
        };
        let tcc = &|| {
            TypeCheckContext::of_kind(TypeCheckKind::TypeVarSpecialization(param.name().clone()))
        };
        // In a legacy type alias, one old-style TypeVar can be specialized with
        // another, which we handle by checking their upper bounds against each other.
        let arg_for_check = || {
            let arg = arg.clone();
            arg.transform(&mut |x| match x {
                Type::TypeVar(tv) => {
                    *x = tv.upper_bound(self, self.heap);
                }
                Type::TypeLevelDslCall(call) => *x = call.type_for_generic_bound_check(self),
                _ => {}
            })
        };
        match &*param.restriction(self) {
            Restriction::Unrestricted => {}
            Restriction::Bound(_) | Restriction::ShapeExtension(_) => {
                self.check_type(
                    &arg_for_check(),
                    &param.upper_bound(self, self.heap),
                    range,
                    errors,
                    tcc,
                );
            }
            Restriction::Constraints(cs) => {
                let is_constraint = |ty: &Type| cs.iter().any(|c| self.is_consistent(ty, c));
                // A type variable argument can later be specialized to any of its own
                // constraints, so each of them must be one of `cs`. A bounded or unrestricted
                // type variable can be specialized to a subtype of a constraint, so it is invalid.
                let has_valid_constraints = |restriction: &Restriction| {
                    matches!(restriction, Restriction::Constraints(arg_cs)
                        if arg_cs.iter().all(is_constraint))
                };
                let is_valid = if is_projection {
                    self.is_subset_eq(&arg_for_check(), &param.upper_bound(self, self.heap))
                } else {
                    match arg {
                        Type::TypeVar(tv) => has_valid_constraints(tv.restriction(self)),
                        Type::Quantified(q) => has_valid_constraints(&q.restriction(self)),
                        _ => is_constraint(&arg_for_check()),
                    }
                };
                if !is_valid {
                    let cs = cs.map(|c| self.for_display(c.clone()));
                    let arg = self.for_display(arg.clone());
                    let ctx =
                        TypeDisplayContext::new(self, &cs.iter().chain([&arg]).collect::<Vec<_>>());
                    self.error(
                        errors,
                        range,
                        ErrorKind::BadSpecialization,
                        format!(
                            "Expected one of constraints {} of type variable `{}`, got `{}`",
                            commas_iter(|| cs.iter().map(|c| format!("`{}`", ctx.display(c)))),
                            param.name(),
                            ctx.display(&arg)
                        ),
                    );
                }
            }
        }
    }

    fn create_next_intvar_arg(
        &self,
        param: &Quantified,
        arg: &Type,
        range: TextRange,
        errors: &ErrorCollector,
    ) -> Type {
        match arg {
            Type::Unpack(..) => {
                // Shape argument parsing normally rejects this first; keep the
                // targ-level recovery path for callers that bypass that parser.
                self.error(
                    errors,
                    range,
                    ErrorKind::BadUnpacking,
                    format!(
                        "Unpacked argument cannot be used for type parameter {}",
                        param.name()
                    ),
                );
                gradual_size()
            }
            _ => type_as_intvar_solution(arg, self).unwrap_or_else(|| {
                // Shape argument parsing normally rejects concrete source errors
                // first; this is the class-targ recovery path for invalid values
                // that reach specialization directly.
                self.error(
                    errors,
                    range,
                    ErrorKind::BadSpecialization,
                    format!(
                        "Expected a valid Int expression for type parameter `{}`, got `{}`",
                        param.name(),
                        self.display(arg.clone())
                    ),
                );
                gradual_size()
            }),
        }
    }

    /// Consume all remaining type parameters after we've run out of arguments.
    fn consume_remaining_tparams(
        &self,
        name: &Name,
        tparams: &TParams,
        param_idx: usize,
        checked_targs: &mut Vec<Type>,
        nargs: usize,
        range: TextRange,
        errors: &ErrorCollector,
        mut budget: Option<&mut AliasExpansionBudget>,
    ) -> Result<(), AliasTooComplex> {
        // Whether a parameter declares a default decides the arity, without computing the default,
        // which can be in progress when a default names its own class.
        let all_remaining_params_can_be_empty = tparams
            .iter()
            .skip(param_idx)
            .all(|x| x.is_type_var_tuple() || x.has_default());
        if !all_remaining_params_can_be_empty {
            self.error(
                errors,
                range,
                ErrorKind::BadSpecialization,
                format!(
                    "Expected {} for `{}`, got {}",
                    count(tparams.len(), "type argument"),
                    name,
                    nargs,
                ),
            );
        }
        for (index, x) in tparams.iter().enumerate().skip(param_idx) {
            // A TypeVarTuple with no remaining args captures zero types when
            // the specialization is otherwise valid. In error recovery (not
            // enough args for non-defaulted params), keep the gradual type
            // to avoid cascading errors.
            let targ = if all_remaining_params_can_be_empty && x.is_type_var_tuple() {
                self.heap.mk_concrete_tuple(Vec::new())
            } else {
                // `default_in_scope` also copies the declared type when resolving
                // legacy names. Inspect that borrowed declaration first.
                if let Some(budget) = budget.as_deref_mut()
                    && let Some(default) = x.default(self)
                {
                    budget.charge(default, 0)?;
                }
                match tparams.default_in_scope(index, self, self.heap, &mut |_| {}) {
                    Some(mut default) => match budget.as_deref_mut() {
                        Some(budget) => {
                            budget.substitute_prefix(&mut default, tparams, checked_targs, 0)?;
                            default
                        }
                        None => Substitution::for_prefix(tparams, checked_targs)
                            .substitute_into(default),
                    },
                    None => match budget.as_deref_mut() {
                        Some(budget) => budget.gradual_default(x, self)?,
                        None => x.as_gradual_type(self),
                    },
                }
            };
            checked_targs.push(targ);
        }
        Ok(())
    }
}
