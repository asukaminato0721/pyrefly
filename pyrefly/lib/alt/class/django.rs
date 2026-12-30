/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use std::iter;

use pyrefly_config::error_kind::ErrorKind;
use pyrefly_python::dunder;
use pyrefly_python::module_name::ModuleName;
use pyrefly_python::module_name::is_python_identifier;
use pyrefly_types::annotation::Annotation;
use pyrefly_types::annotation::Qualifier;
use pyrefly_types::callable::Callable;
use pyrefly_types::callable::Param;
use pyrefly_types::callable::ParamList;
use pyrefly_types::callable::Required;
use pyrefly_types::class::Class;
use pyrefly_types::class::ClassFields;
use pyrefly_types::class::ClassType;
use pyrefly_types::class::DjangoSpecialization;
use pyrefly_types::function::DescriptorSetterMetadata;
use pyrefly_types::function::FuncMetadata;
use pyrefly_types::function::Function;
use pyrefly_types::function::PropertyMetadata;
use pyrefly_types::function::PropertyRole;
use pyrefly_types::heap::TypeHeap;
use pyrefly_types::known_class::KnownClass;
use pyrefly_types::literal::Lit;
use pyrefly_types::tuple::Tuple;
use pyrefly_types::typed_dict::AnonymousTypedDictInner;
use pyrefly_types::typed_dict::TypedDictField;
use pyrefly_types::types::AnyStyle;
use pyrefly_types::types::Overload;
use pyrefly_types::types::OverloadType;
use pyrefly_types::types::Type;
use pyrefly_util::suggest::Candidate;
use pyrefly_util::suggest::best_suggestion;
use pyrefly_util::visit::VisitMut;
use ruff_python_ast::Arguments;
use ruff_python_ast::Expr;
use ruff_python_ast::ExprCall;
use ruff_python_ast::ExprDict;
use ruff_python_ast::ExprStringLiteral;
use ruff_python_ast::name::Name;
use ruff_text_size::Ranged;
use ruff_text_size::TextRange;
use starlark_map::Hashed;
use starlark_map::small_map::SmallMap;
use starlark_map::small_set::SmallSet;
use vec1::vec1;

use crate::alt::answers::LookupAnswer;
use crate::alt::answers_solver::AnswersSolver;
use crate::alt::callable::AnyTypeSite;
use crate::alt::callable::CallArg;
use crate::alt::callable::CallKeyword;
use crate::alt::class::class_field::ClassAttribute;
use crate::alt::class::class_field::ClassField;
use crate::alt::class::class_metadata::inherits_known_class;
use crate::alt::class::enums::VALUE_PROP;
use crate::alt::types::class_metadata::ClassMetadata;
use crate::alt::types::class_metadata::ClassSynthesizedField;
use crate::alt::types::class_metadata::ClassSynthesizedFields;
use crate::alt::types::class_metadata::DjangoModelMetadata;
use crate::alt::types::class_metadata::DjangoReverseRelationIndex;
use crate::alt::types::instance::Instance;
use crate::alt::unwrap::HintRef;
use crate::binding::binding::Binding;
use crate::binding::binding::BindingClass;
use crate::binding::binding::BindingDjangoRelations;
use crate::binding::binding::ClassFieldDefinition;
use crate::binding::binding::ExprOrBinding;
use crate::binding::binding::KeyClassField;
use crate::binding::django::DjangoDefaultManagerName;
use crate::binding::django::DjangoFieldInfo;
use crate::binding::django::DjangoForeignKeyTargetField;
use crate::error::collector::ErrorCollector;
use crate::error::context::TypeCheckContext;
use crate::error::context::TypeCheckKind;

/// Django stubs use this attribute to specify the Python type that a field should infer to
const DJANGO_PRIVATE_GET_TYPE: Name = Name::new_static("_pyi_private_get_type");
const DJANGO_PRIVATE_SET_TYPE: Name = Name::new_static("_pyi_private_set_type");
const COMBINABLE: Name = Name::new_static("Combinable");

pub(crate) fn is_django_choices_subclass(bases_with_metadata: &[(Class, &ClassMetadata)]) -> bool {
    inherits_known_class(bases_with_metadata, KnownClass::DjangoChoices, |metadata| {
        metadata
            .enum_metadata()
            .as_ref()
            .is_some_and(|meta| meta.is_django)
    })
}

/// The metadata of a class that is a Django model, given the fields it defines.
pub(crate) fn django_model_metadata(
    bases_with_metadata: &[(Class, &ClassMetadata)],
    django_field_info: &DjangoFieldInfo,
) -> Option<DjangoModelMetadata> {
    if !inherits_known_class(
        bases_with_metadata,
        KnownClass::DjangoModel,
        ClassMetadata::is_django_model,
    ) {
        return None;
    }
    Some(DjangoModelMetadata {
        // Prefer the first base that has a custom primary key field, so a later base without one
        // doesn't overwrite it.
        custom_primary_key_field: django_field_info.primary_key_field.clone().or_else(|| {
            bases_with_metadata.iter().find_map(|(_, metadata)| {
                metadata
                    .django_model_metadata()?
                    .custom_primary_key_field
                    .clone()
            })
        }),
        foreign_key_like_fields: django_field_info.foreign_key_like_fields.clone(),
        foreign_key_to_fields: django_field_info.foreign_key_to_fields.clone(),
        fields_with_choices: django_field_info.fields_with_choices.clone(),
        manager_meta: django_field_info.manager_meta.clone(),
    })
}

/// Whether `cls` is `Manager` or `BaseManager`, rather than a custom manager.
fn is_standard_django_manager(cls: &ClassType) -> bool {
    cls.is(KnownClass::DjangoManager) || cls.is(KnownClass::DjangoBaseManager)
}

/// Strip the label element from a Django enum tuple value.
/// Django `Choices` enums use `(value, label)` tuples; this strips the last
/// element (the label) and returns the remaining value portion.
pub(crate) fn transform_django_enum_value(ty: Type, heap: &TypeHeap) -> Type {
    match ty {
        Type::Tuple(Tuple::Concrete(elements)) if elements.len() >= 2 => {
            let value_len = elements.len() - 1;
            heap.mk_concrete_tuple(elements.into_iter().take(value_len).collect())
        }
        ty => ty,
    }
}
const CHOICES: Name = Name::new_static("choices");
const LABEL: Name = Name::new_static("label");
const LABELS: Name = Name::new_static("labels");
const VALUES: Name = Name::new_static("values");
const ID: Name = Name::new_static("id");
const PK: Name = Name::new_static("pk");
const ORDER: Name = Name::new_static("_order");
const AUTO_FIELD: Name = Name::new_static("AutoField");
const INTEGER_FIELD: Name = Name::new_static("IntegerField");
const AUTO_FIELD_MIXIN: Name = Name::new_static("AutoFieldMixin");
const NULL: Name = Name::new_static("null");
const BLANK: Name = Name::new_static("blank");
const MODEL: Name = Name::new_static("Model");
const MANYRELATEDMANAGER: Name = Name::new_static("ManyRelatedManager");
const SYMMETRICAL: Name = Name::new_static("symmetrical");
const FROM_QUERYSET: Name = Name::new_static("from_queryset");
const DESCRIPTOR_CLASS: Name = Name::new_static("descriptor_class");
const ATTR_CLASS: Name = Name::new_static("attr_class");
const THROUGH_DEFAULTS: Name = Name::new_static("through_defaults");
const GENERIC_FOREIGN_KEY: Name = Name::new_static("GenericForeignKey");
const GENERIC_RELATION: Name = Name::new_static("GenericRelation");

/// Find an argument expression by keyword name or positional index (unless preceded by `*args`).
fn find_expr_arg<'a>(arguments: &'a Arguments, position: usize, name: &str) -> Option<&'a Expr> {
    if let Some(kw) = arguments
        .keywords
        .iter()
        .find(|kw| kw.arg.as_ref().is_some_and(|arg| arg.as_str() == name))
    {
        return Some(&kw.value);
    }
    let arg = arguments.args.get(position)?;
    if arguments.args[..=position]
        .iter()
        .any(Expr::is_starred_expr)
    {
        return None;
    }
    Some(arg)
}

fn django_app_label(module: &ModuleName) -> Option<&str> {
    let mut parts = module.as_str().rsplit('.');
    parts.find(|part| *part == "models")?;
    parts.next()
}

/// Find a keyword argument by name and return its value expression.
fn find_keyword<'a>(call_expr: &'a ExprCall, name: &Name) -> Option<&'a Expr> {
    call_expr
        .arguments
        .keywords
        .iter()
        .find(|kw| kw.arg.as_ref().is_some_and(|n| n.as_str() == name.as_str()))
        .map(|kw| &kw.value)
}

/// Check if a keyword argument with the given name exists and has value `True`.
fn has_keyword_true(call_expr: &ExprCall, name: &Name) -> bool {
    find_keyword(call_expr, name)
        .is_some_and(|v| matches!(v, Expr::BooleanLiteral(lit) if lit.value))
}

const RELATED_NAME: Name = Name::new_static("related_name");

const RELATED_MANAGER: Name = Name::new_static("RelatedManager");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DjangoRelationKind {
    ForeignKey,
    OneToOne,
    ManyToMany,
}

/// What to do when the field does not explicitly name its reverse accessor.
enum DjangoDefaultRelatedName<'a> {
    Implicit,
    Literal(&'a str),
    Suppressed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExpressionTypeRule {
    Reference,
    Value,
    When,
    Case,
    Sources,
    Sum,
    Numeric,
    OutputField,
}

#[derive(Clone, Copy)]
enum SqlNullRule {
    Never,
    AnySource,
    AllSources,
    Default,
}

/// A call whose result type or arguments the Django hooks specialize or validate.
#[derive(Clone, Copy)]
pub(crate) enum DjangoCall {
    Annotate,
    Aggregate,
    AsManager,
    Prefetch,
    PrefetchRelated,
    FromQueryset,
    GetUserModel,
    Expression(ExpressionTypeRule),
    ModelInit,
    ModelCreate { allow_through_defaults: bool },
    ModelUpdate,
    ModelGetOrCreate,
    ModelUpdateOrCreate,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DjangoFieldWriteKind {
    /// `Model(...)`, `create()`, `acreate()`, `defaults=`, `create_defaults=`
    Init,
    /// `update()`, `aupdate()`
    Update,
}

impl<'ctx, 'answer, Ans: LookupAnswer> AnswersSolver<'ctx, 'answer, Ans> {
    /// Identify expressions and select their value and SQL NULL rules in MRO order.
    fn django_expression_rule(&self, cls: &Class) -> Option<(ExpressionTypeRule, SqlNullRule)> {
        // One mapping defines both value types and SQL NULL behavior.
        let rule = |cls: &Class| {
            Some(match cls.known()? {
                KnownClass::DjangoF => (ExpressionTypeRule::Reference, SqlNullRule::Never),
                KnownClass::DjangoValue => (ExpressionTypeRule::Value, SqlNullRule::AnySource),
                KnownClass::DjangoWhen => (ExpressionTypeRule::When, SqlNullRule::AnySource),
                KnownClass::DjangoCase => (ExpressionTypeRule::Case, SqlNullRule::AnySource),
                KnownClass::DjangoSum => (ExpressionTypeRule::Sum, SqlNullRule::Default),
                KnownClass::DjangoMin | KnownClass::DjangoMax => {
                    (ExpressionTypeRule::Sources, SqlNullRule::Default)
                }
                KnownClass::DjangoAvg | KnownClass::DjangoStdDev | KnownClass::DjangoVariance => {
                    (ExpressionTypeRule::Numeric, SqlNullRule::Default)
                }
                KnownClass::DjangoCount
                | KnownClass::DjangoConcat
                | KnownClass::DjangoBaseExpression => {
                    (ExpressionTypeRule::OutputField, SqlNullRule::Never)
                }
                KnownClass::DjangoAggregate => {
                    (ExpressionTypeRule::OutputField, SqlNullRule::Default)
                }
                KnownClass::DjangoCoalesce => {
                    (ExpressionTypeRule::Sources, SqlNullRule::AllSources)
                }
                KnownClass::DjangoFunc
                | KnownClass::DjangoCast
                | KnownClass::DjangoExpressionWrapper => {
                    (ExpressionTypeRule::OutputField, SqlNullRule::AnySource)
                }
                _ => return None,
            })
        };
        rule(cls).or_else(|| {
            self.get_mro_for_class(cls)
                .ancestors(self.stdlib)
                .find_map(|base| rule(base.class_object()))
        })
    }

    fn django_function_call(&self, metadata: &FuncMetadata) -> Option<DjangoCall> {
        let symbol = metadata.kind.to_func_symbol(self)?;
        if symbol.cls.is_none()
            && symbol.module.name().as_str() == "django.contrib.auth"
            && symbol.name.as_str() == "get_user_model"
        {
            return Some(DjangoCall::GetUserModel);
        }
        let cls = symbol.cls.as_ref()?;
        if cls.is(KnownClass::DjangoQuerySet) || cls.is(KnownClass::DjangoManager) {
            match symbol.name.as_str() {
                "annotate" => Some(DjangoCall::Annotate),
                "aggregate" => Some(DjangoCall::Aggregate),
                "as_manager" if cls.is(KnownClass::DjangoQuerySet) => Some(DjangoCall::AsManager),
                "prefetch_related" => Some(DjangoCall::PrefetchRelated),
                "create" | "acreate" => Some(DjangoCall::ModelCreate {
                    allow_through_defaults: false,
                }),
                "update" | "aupdate" => Some(DjangoCall::ModelUpdate),
                "get_or_create" | "aget_or_create" => Some(DjangoCall::ModelGetOrCreate),
                "update_or_create" | "aupdate_or_create" => Some(DjangoCall::ModelUpdateOrCreate),
                _ => None,
            }
        } else if cls.is(KnownClass::DjangoManyRelatedManager) {
            match symbol.name.as_str() {
                "create" | "acreate" => Some(DjangoCall::ModelCreate {
                    allow_through_defaults: true,
                }),
                "get_or_create" | "aget_or_create" => Some(DjangoCall::ModelGetOrCreate),
                "update_or_create" | "aupdate_or_create" => Some(DjangoCall::ModelUpdateOrCreate),
                _ => None,
            }
        } else if cls.is(KnownClass::DjangoBaseManager) && symbol.name == FROM_QUERYSET {
            Some(DjangoCall::FromQueryset)
        } else {
            None
        }
    }

    /// Identify a Django call before it is checked, so that its arguments are inferred once.
    pub(crate) fn django_call(&self, callee: &Type) -> Option<DjangoCall> {
        if let Some(call) = callee
            .toplevel_func_metadata()
            .and_then(|metadata| self.django_function_call(metadata))
        {
            return Some(call);
        }
        let (_, inner) = self.unwrap_class_object_silently(callee)?;
        let (Type::ClassType(cls) | Type::SelfType(cls)) = inner else {
            return None;
        };
        // This hook also runs for ordinary constructors, including builtins.
        if cls.class_object().module_name() == ModuleName::builtins() {
            return None;
        }
        if self
            .django_known_base(&cls, KnownClass::DjangoPrefetch)
            .is_some()
        {
            return Some(DjangoCall::Prefetch);
        }
        if let Some((rule, _)) = self.django_expression_rule(cls.class_object()) {
            return Some(DjangoCall::Expression(rule));
        }
        if self.is_django_model_default_init(cls.class_object()) {
            return Some(DjangoCall::ModelInit);
        }
        None
    }

    /// Whether `cls` is a `Model` subclass that inherits `Model.__init__` and `object.__new__`
    /// rather than defining a custom constructor.
    fn is_django_model_default_init(&self, cls: &Class) -> bool {
        if cls.module_name() == ModuleName::builtins() || cls.is(KnownClass::DjangoModel) {
            return false;
        }
        if !self.get_metadata_for_class(cls).is_django_model() {
            return false;
        }
        self.get_class_member_with_defining_class(cls, &dunder::INIT)
            .is_some_and(|m| m.defining_class.is(KnownClass::DjangoModel))
            && self
                .get_class_member_with_defining_class(cls, &dunder::NEW)
                .is_none_or(|m| {
                    m.defining_class.is(KnownClass::Object)
                        || m.defining_class.is(KnownClass::DjangoModel)
                })
    }

    /// Extract the target concrete `Model` class from a manager or queryset receiver.
    fn django_model_from_receiver(&self, callee: &Type) -> Option<Class> {
        let Type::BoundMethod(method) = callee else {
            return None;
        };
        let (Type::ClassType(receiver) | Type::SelfType(receiver)) = &method.obj else {
            return None;
        };
        let base = match receiver.effective_base() {
            Some(base)
                if base.is(KnownClass::DjangoQuerySet)
                    || base.is(KnownClass::DjangoManager)
                    || base.is(KnownClass::DjangoBaseManager) =>
            {
                base.clone()
            }
            _ => self
                .django_known_base(receiver, KnownClass::DjangoQuerySet)
                .or_else(|| self.django_known_base(receiver, KnownClass::DjangoBaseManager))?,
        };
        let model_ty = base.targs().as_slice().first()?;
        let (Type::ClassType(model) | Type::SelfType(model)) = model_ty else {
            return None;
        };
        let model = model.class_object();
        if model.is(KnownClass::DjangoModel)
            || !self.get_metadata_for_class(model).is_django_model()
        {
            return None;
        }
        Some(*model)
    }

    /// Validate keyword arguments and literal `defaults` dicts against a Django model's fields.
    pub(crate) fn check_django_model_keyword_call(
        &self,
        call: DjangoCall,
        callee: &Type,
        arguments: &Arguments,
        kws: &[CallKeyword],
        errors: &ErrorCollector,
    ) {
        let model = match call {
            DjangoCall::ModelInit => {
                let Some((_, Type::ClassType(cls) | Type::SelfType(cls))) =
                    self.unwrap_class_object_silently(callee)
                else {
                    return;
                };
                *cls.class_object()
            }
            DjangoCall::ModelCreate { .. }
            | DjangoCall::ModelUpdate
            | DjangoCall::ModelGetOrCreate
            | DjangoCall::ModelUpdateOrCreate => {
                let Some(model) = self.django_model_from_receiver(callee) else {
                    return;
                };
                model
            }
            _ => return,
        };

        // Calls that instantiate the model delegate to `Model.__init__`, so skip validation when
        // the model defines a custom constructor that may accept extra keywords.
        let uses_model_init = !matches!(call, DjangoCall::ModelUpdate);
        if uses_model_init && !self.is_django_model_default_init(&model) {
            return;
        }

        match call {
            DjangoCall::ModelInit | DjangoCall::ModelCreate { .. } | DjangoCall::ModelUpdate => {
                let kind = if matches!(call, DjangoCall::ModelUpdate) {
                    DjangoFieldWriteKind::Update
                } else {
                    DjangoFieldWriteKind::Init
                };
                let allow_through_defaults = matches!(
                    call,
                    DjangoCall::ModelCreate {
                        allow_through_defaults: true
                    }
                );
                self.check_django_model_keywords(
                    &model,
                    arguments,
                    kws,
                    kind,
                    allow_through_defaults,
                    errors,
                );
            }
            DjangoCall::ModelGetOrCreate | DjangoCall::ModelUpdateOrCreate => {
                if let Some(Expr::Dict(dict_expr)) = find_expr_arg(arguments, 0, "defaults") {
                    self.check_django_defaults_dict(&model, dict_expr, errors);
                }
                if matches!(call, DjangoCall::ModelUpdateOrCreate)
                    && let Some(Expr::Dict(dict_expr)) =
                        find_expr_arg(arguments, 1, "create_defaults")
                {
                    self.check_django_defaults_dict(&model, dict_expr, errors);
                }
            }
            _ => {}
        }
    }

    fn check_django_model_keywords(
        &self,
        model: &Class,
        arguments: &Arguments,
        kws: &[CallKeyword],
        kind: DjangoFieldWriteKind,
        allow_through_defaults: bool,
        errors: &ErrorCollector,
    ) {
        let has_base_any = self.get_metadata_for_class(model).has_base_any();
        for (ast_kw, typed_kw) in arguments.keywords.iter().zip(kws) {
            let Some(field_identifier) = ast_kw.arg.as_ref() else {
                // Arguments unpacked through `**kwargs` of unknown keys stay unchecked.
                continue;
            };
            let field_name = &field_identifier.id;
            if allow_through_defaults && *field_name == THROUGH_DEFAULTS {
                continue;
            }
            match self.django_model_field_setter_type(model, field_name, kind) {
                Some(expected_ty) => {
                    let got_ty = typed_kw.value.infer(self, errors);
                    self.check_django_field_value(
                        field_name,
                        &got_ty,
                        &ast_kw.value,
                        &expected_ty,
                        kind,
                        false,
                        errors,
                    );
                }
                None if !has_base_any => {
                    self.emit_unexpected_django_field(
                        model,
                        field_name,
                        field_identifier.range(),
                        kind,
                        false,
                        errors,
                    );
                }
                None => {}
            }
        }
    }

    fn check_django_defaults_dict(
        &self,
        model: &Class,
        dict_expr: &ExprDict,
        errors: &ErrorCollector,
    ) {
        let has_base_any = self.get_metadata_for_class(model).has_base_any();
        // `CallWithTypes` already inferred the dict literal with `errors`, so infer item values
        // with a swallower to avoid duplicating diagnostics inside value expressions.
        let swallower = self.error_swallower();
        for item in &dict_expr.items {
            let Some(key_expr) = &item.key else {
                continue;
            };
            let Some(key_lit) = key_expr.as_string_literal_expr() else {
                continue;
            };
            let field_name = Name::new(key_lit.value.to_str());
            match self.django_model_field_setter_type(
                model,
                &field_name,
                DjangoFieldWriteKind::Init,
            ) {
                Some(expected_ty) => {
                    let got_ty = self.expr_infer(&item.value, &swallower);
                    self.check_django_field_value(
                        &field_name,
                        &got_ty,
                        &item.value,
                        &expected_ty,
                        DjangoFieldWriteKind::Init,
                        true,
                        errors,
                    );
                }
                None if !has_base_any => {
                    self.emit_unexpected_django_field(
                        model,
                        &field_name,
                        key_expr.range(),
                        DjangoFieldWriteKind::Init,
                        true,
                        errors,
                    );
                }
                None => {}
            }
        }
    }

    fn check_django_field_value(
        &self,
        field_name: &Name,
        got_ty: &Type,
        value_expr: &Expr,
        expected_ty: &Type,
        kind: DjangoFieldWriteKind,
        allow_callable: bool,
        errors: &ErrorCollector,
    ) {
        let callable_ty = allow_callable.then(|| {
            self.heap.mk_callable_from(Callable::list(
                ParamList::new(Vec::new()),
                expected_ty.clone(),
            ))
        });
        let mut accepted_members = vec![expected_ty.clone()];
        if kind == DjangoFieldWriteKind::Update {
            self.extend_with_django_sql_expression_types(&mut accepted_members);
        }
        if let Some(callable_ty) = &callable_ty {
            accepted_members.push(callable_ty.clone());
        }
        let accepted_ty = self.unions(accepted_members);
        if self.is_subset_eq(got_ty, &accepted_ty) {
            return;
        }
        // Re-check under contextual typing so literals like TypedDict dicts or empty containers
        // are accepted when they match the field's assignment type.
        let swallower = self.error_swallower();
        let hint_errors = self.error_collector();
        let hinted = self.expr_infer_with_hint(
            value_expr,
            Some(HintRef::new(&accepted_ty, Some(&hint_errors))),
            &swallower,
        );
        if hint_errors.is_empty() && self.is_subset_eq(&hinted, &accepted_ty) {
            return;
        }
        let check_expected = match callable_ty {
            Some(callable_ty) if got_ty.toplevel_callable_signatures().next().is_some() => {
                self.union(expected_ty.clone(), callable_ty)
            }
            _ => expected_ty.clone(),
        };
        self.check_type(got_ty, &check_expected, value_expr.range(), errors, &|| {
            TypeCheckContext::of_kind(TypeCheckKind::CallArgument(Some(field_name.clone()), None))
        });
    }

    fn extend_with_django_sql_expression_types(&self, out: &mut Vec<Type>) {
        if let Some(combinable) =
            self.try_get_from_export(ModuleName::django_models_expressions(), COMBINABLE)
        {
            out.push(self.class_def_to_instance_type(combinable));
        }
        if let Some(base_expr) = self.try_get_from_export(
            ModuleName::django_models_expressions(),
            Name::new_static("BaseExpression"),
        ) {
            out.push(self.class_def_to_instance_type(base_expr));
        }
        if let Some(Type::ClassDef(qs)) = self.try_get_from_export(
            ModuleName::from_str("django.db.models.query"),
            Name::new_static("QuerySet"),
        ) {
            let targs = vec![
                self.heap.mk_any_explicit();
                self.get_class_tparams(qs)
                    .map_or(0, |tparams| tparams.len())
            ];
            out.push(self.specialize(qs, targs, TextRange::default(), &self.error_swallower()));
        }
        if let Some(q) = self.try_get_from_export(
            ModuleName::from_str("django.db.models.query_utils"),
            Name::new_static("Q"),
        ) {
            out.push(self.class_def_to_instance_type(q));
        }
    }

    fn emit_unexpected_django_field(
        &self,
        model: &Class,
        field_name: &Name,
        range: TextRange,
        kind: DjangoFieldWriteKind,
        is_dict_key: bool,
        errors: &ErrorCollector,
    ) {
        let message = if is_dict_key {
            format!(
                "Unexpected field `{field_name}` for model `{}`",
                model.name(self)
            )
        } else {
            format!(
                "Unexpected keyword argument `{field_name}` for model `{}`",
                model.name(self)
            )
        };
        let mut builder = errors.error_builder(range, ErrorKind::UnexpectedKeyword, message);
        let candidates = self.django_model_valid_field_names(model, kind);
        if let Some(suggestion) = best_suggestion(
            field_name,
            candidates
                .iter()
                .map(|candidate| Candidate::measured(candidate, 0)),
        ) {
            builder = builder.with_detail(format!("Did you mean `{suggestion}`?"));
        }
        builder.emit();
    }

    /// Collect valid keyword names for `model` on the error path for typo suggestions.
    fn django_model_valid_field_names(
        &self,
        model: &Class,
        kind: DjangoFieldWriteKind,
    ) -> SmallSet<Name> {
        let mut names = SmallSet::new();
        names.insert(PK);
        let django_metadata = self.get_metadata_for_class(model).django_model_metadata();
        let has_custom_pk = django_metadata.is_some_and(|dm| dm.custom_primary_key_field.is_some());
        if !has_custom_pk {
            names.insert(ID);
        }
        if self.django_model_has_order_with_respect_to(model) {
            names.insert(ORDER);
        }
        let mro = self.get_mro_for_class(model);
        for cls in iter::once(model).chain(
            mro.ancestors_no_object()
                .iter()
                .map(|ancestor| ancestor.class_object()),
        ) {
            if cls.is(KnownClass::DjangoModel) {
                break;
            }
            for (name, field) in self.get_class_field_map(cls) {
                if self
                    .django_model_field_setter_type(model, &name, kind)
                    .is_some()
                {
                    if self.is_django_foreign_key_like_type(&field.ty()) {
                        names.insert(Name::new(format!("{name}_id")));
                    }
                    names.insert(name);
                }
            }
        }
        names
    }

    /// Return the accepted assignment type for `name` on `model`, or `None` if `name` is not
    /// a writable field for `kind`.
    fn django_model_field_setter_type(
        &self,
        model: &Class,
        name: &Name,
        kind: DjangoFieldWriteKind,
    ) -> Option<Type> {
        self.django_model_field_setter_type_impl(model, name, kind, 0)
    }

    fn django_model_field_setter_type_impl(
        &self,
        model: &Class,
        name: &Name,
        kind: DjangoFieldWriteKind,
        depth: usize,
    ) -> Option<Type> {
        if depth > 8 {
            return Some(self.heap.mk_any_implicit());
        }
        let metadata = self.get_metadata_for_class(model);
        let custom_pk = metadata
            .django_model_metadata()
            .and_then(|dm| dm.custom_primary_key_field.as_ref());

        if *name == PK {
            if let Some(pk_field_name) = custom_pk
                && *pk_field_name != PK
            {
                if let Some(member) =
                    self.get_non_synthesized_class_member_and_defining_class(model, pk_field_name)
                    && self.is_django_foreign_key_like_type(&member.value.ty())
                {
                    return self
                        .django_fk_target_setter_type(
                            &member.defining_class,
                            pk_field_name,
                            &member.value.ty(),
                            depth,
                        )
                        .or_else(|| self.get_pk_field_type(model).map(|(ty, _)| ty));
                }
                return self.django_model_field_setter_type_impl(
                    model,
                    pk_field_name,
                    kind,
                    depth + 1,
                );
            }
            // Fall through when the model declares its own `pk` field (e.g. `CompositePrimaryKey`);
            // otherwise `pk` aliases the default `AutoField`.
            if !self
                .get_non_synthesized_class_member_and_defining_class(model, &PK)
                .is_some_and(|m| {
                    !m.defining_class.is(KnownClass::DjangoModel)
                        && !m.defining_class.is(KnownClass::Object)
                })
            {
                return Some(self.default_django_auto_field_set_type(model, kind));
            }
        }

        if let Some(member) = self.get_non_synthesized_class_member_and_defining_class(model, name)
            && !member.defining_class.is(KnownClass::DjangoModel)
            && !member.defining_class.is(KnownClass::Object)
            && !member.value.is_class_var()
        {
            let ty = member.value.ty();
            if self.is_django_non_assignable_field_type(&ty) {
                return None;
            }
            if let Some(set_type) = self
                .django_field_instance_types(&ty)
                .or_else(|| self.get_django_field_types(&ty, model, Some(name), None))
                .map(|(_, set_type)| set_type)
                .or_else(|| self.django_field_descriptor_set_type(&ty))
            {
                let set_type =
                    if kind == DjangoFieldWriteKind::Init && self.is_django_auto_field_type(&ty) {
                        self.union(set_type, self.heap.mk_none())
                    } else if kind == DjangoFieldWriteKind::Update
                        && self.is_django_foreign_key_like_type(&ty)
                    {
                        // `QuerySet.update()` accepts either a related model instance or the raw
                        // value accepted by the target field (PK or `to_field`).
                        let id_name = Name::new(format!("{name}_id"));
                        let raw_type = self
                            .django_fk_target_setter_type(&member.defining_class, name, &ty, depth)
                            .or_else(|| self.get_class_member(model, &id_name).map(|f| f.ty()))
                            .or_else(|| self.get_foreign_key_id_type(&ty));
                        match raw_type {
                            Some(raw_type) => self.union(set_type, raw_type),
                            None => set_type,
                        }
                    } else {
                        set_type
                    };
                return Some(set_type);
            }
            if self.is_django_generic_foreign_key_type(&ty) {
                return (kind == DjangoFieldWriteKind::Init).then(|| self.heap.mk_any_explicit());
            }
            if member.value.is_property() {
                if kind == DjangoFieldWriteKind::Init {
                    let model_cls = self.as_class_type_unchecked(model);
                    let instance = Instance::of_class(&model_cls);
                    if let ClassAttribute::Property(_, Some(setter), _) =
                        self.as_instance_attribute(name, &member.value, &instance)
                    {
                        let setter_ty = setter
                            .toplevel_callable_signatures()
                            .next()
                            .and_then(|(sig, _)| sig.strip_first_param())
                            .and_then(|rest| rest.get_first_param().cloned())
                            .unwrap_or_else(|| self.heap.mk_any_implicit());
                        return Some(setter_ty);
                    }
                }
                return None;
            }
            if *name == ID && custom_pk.is_none() {
                return Some(ty);
            }
            // Third-party untyped fields resolve to `Any` or inherit from an `Any` base.
            if !name.as_str().starts_with('_')
                && !member.value.is_ordinary_instance_method()
                && !member.value.is_staticmethod()
                && !member.value.is_classmethod()
                && !matches!(ty, Type::ClassDef(_))
                && !self.is_django_manager_type(&ty)
                && (ty.is_any()
                    || matches!(&ty, Type::ClassType(cls) if self.get_metadata_for_class(cls.class_object()).has_base_any()))
            {
                return Some(self.heap.mk_any_implicit());
            }
        }

        if *name == ID && custom_pk.is_none() {
            return Some(self.default_django_auto_field_set_type(model, kind));
        }

        if *name == ORDER && self.django_model_has_order_with_respect_to(model) {
            return Some(self.default_django_field_set_type(model, INTEGER_FIELD));
        }

        if let Some(fk_name) = name.as_str().strip_suffix("_id")
            && !fk_name.is_empty()
            && let fk_name = Name::new(fk_name)
            && let Some(member) =
                self.get_non_synthesized_class_member_and_defining_class(model, &fk_name)
            && self.is_django_foreign_key_like_type(&member.value.ty())
        {
            return Some(
                self.django_fk_target_setter_type(
                    &member.defining_class,
                    &fk_name,
                    &member.value.ty(),
                    depth,
                )
                .or_else(|| self.get_class_member(model, name).map(|f| f.ty()))
                .or_else(|| self.get_foreign_key_id_type(&member.value.ty()))
                .unwrap_or_else(|| self.heap.mk_any_implicit()),
            );
        }

        if let Some(ptr_ty) = self.django_parent_pointer_field_type(model, name, depth) {
            return Some(ptr_ty);
        }

        None
    }

    fn django_model_has_order_with_respect_to(&self, model: &Class) -> bool {
        let mro = self.get_mro_for_class(model);
        iter::once(model)
            .chain(
                mro.ancestors_no_object()
                    .iter()
                    .map(|ancestor| ancestor.class_object()),
            )
            .take_while(|cls| !cls.is(KnownClass::DjangoModel))
            .any(|cls| {
                self.get_metadata_for_class(cls)
                    .django_model_metadata()
                    .and_then(|dm| dm.manager_meta.as_ref())
                    .is_some_and(|meta| meta.has_order_with_respect_to)
            })
    }

    /// Extract the assignment type of a Django `Field` (or union containing one) from its
    /// descriptor `__set__` method or `Field[_ST, _GT]` base. Newer `django-stubs` releases type
    /// fields via PEP 696 type parameter defaults instead of `_pyi_private_*` markers, and untyped
    /// Django installs omit both.
    fn django_field_descriptor_set_type(&self, ty: &Type) -> Option<Type> {
        match ty {
            Type::ClassType(cls) if self.inherits_from_django_field(cls.class_object()) => {
                if let Some(found) = self.get_instance_attribute(cls, &dunder::SET)
                    && let Ok(setter) = self.resolve_get_class_attr(
                        &dunder::SET,
                        found.attribute,
                        TextRange::default(),
                        &self.error_swallower(),
                        None,
                    )
                {
                    let param = self.get_callable_positional_param(&setter, 2);
                    return Some(self.solver().force(param, self));
                }
                if let Some(base) = self.django_known_base(cls, KnownClass::DjangoField)
                    && let [set_type, _] = base.targs().as_slice()
                {
                    return Some(self.solver().force(set_type.clone(), self));
                }
                Some(self.heap.mk_any_implicit())
            }
            Type::Union(union) => {
                let (index, set_type) =
                    union
                        .members
                        .iter()
                        .enumerate()
                        .find_map(|(index, member)| {
                            self.django_field_descriptor_set_type(member)
                                .map(|ty| (index, ty))
                        })?;
                let mut set_types = union.members[..index].to_vec();
                set_types.push(set_type);
                for member in &union.members[index + 1..] {
                    set_types.push(
                        self.django_field_descriptor_set_type(member)
                            .unwrap_or_else(|| member.clone()),
                    );
                }
                Some(self.intersect_guarantees(&set_types))
            }
            _ => None,
        }
    }

    /// Resolve the setter type accepted by the target field (`to_field`, or `pk` by default)
    /// of a `ForeignKey` / `OneToOneField`, preserving whether the relation itself is nullable.
    fn django_fk_target_setter_type(
        &self,
        defining_class: &Class,
        fk_name: &Name,
        fk_field_ty: &Type,
        depth: usize,
    ) -> Option<Type> {
        let target_field = match self
            .get_metadata_for_class(defining_class)
            .django_model_metadata()
            .and_then(|dm| dm.foreign_key_to_fields.get(fk_name))
        {
            Some(DjangoForeignKeyTargetField::Dynamic) => {
                return Some(self.heap.mk_any_implicit());
            }
            Some(DjangoForeignKeyTargetField::Named(field_name)) => field_name.clone(),
            None => PK,
        };
        let target_ty = self
            .django_field_instance_types(fk_field_ty)
            .map(|(get_type, _)| get_type)
            .or_else(|| self.django_field_descriptor_set_type(fk_field_ty))?;
        let related_cls = target_ty.as_unions().iter().find_map(|variant| {
            if let Type::ClassType(cls) = variant
                && self
                    .get_metadata_for_class(cls.class_object())
                    .is_django_model()
            {
                Some(cls.class_object())
            } else {
                None
            }
        })?;
        let is_nullable = target_ty.as_unions().iter().any(Type::is_none);
        let setter_ty = self.django_model_field_setter_type_impl(
            related_cls,
            &target_field,
            DjangoFieldWriteKind::Update,
            depth + 1,
        )?;
        Some(if is_nullable {
            self.union(setter_ty, self.heap.mk_none())
        } else {
            self.strip_none(setter_ty)
        })
    }

    fn strip_none(&self, ty: Type) -> Type {
        self.distribute_over_union(&ty, |member| {
            if member.is_none() {
                self.heap.mk_never()
            } else {
                member.clone()
            }
        })
    }

    fn default_django_field_set_type(&self, model: &Class, field_name: Name) -> Type {
        self.try_get_from_export(ModuleName::django_models_fields(), field_name)
            .and_then(|field| {
                self.get_django_field_types(field, model, None, None)
                    .map(|(_, set_type)| set_type)
                    .or_else(|| {
                        let instance = match field {
                            Type::ClassDef(cls) => self.promote_silently(cls),
                            other => other.clone(),
                        };
                        self.django_field_descriptor_set_type(&instance)
                    })
            })
            .unwrap_or_else(|| self.heap.mk_any_implicit())
    }

    fn default_django_auto_field_set_type(
        &self,
        model: &Class,
        kind: DjangoFieldWriteKind,
    ) -> Type {
        let set_type = self.default_django_field_set_type(model, AUTO_FIELD);
        if kind == DjangoFieldWriteKind::Init {
            self.union(set_type, self.heap.mk_none())
        } else {
            set_type
        }
    }

    fn django_type_matches_mro(&self, ty: &Type, matches: impl Fn(&Class) -> bool) -> bool {
        let mut found = false;
        self.map_over_union(ty, |member| {
            if !found && let Type::ClassType(cls) = member {
                let cls = cls.class_object();
                if matches(cls)
                    || self
                        .get_mro_for_class(cls)
                        .ancestors_no_object()
                        .iter()
                        .any(|ancestor| matches(ancestor.class_object()))
                {
                    found = true;
                }
            }
        });
        found
    }

    fn is_django_auto_field_type(&self, ty: &Type) -> bool {
        self.django_type_matches_mro(ty, |c| {
            c.is(KnownClass::DjangoAutoField)
                || (c.module_name() == ModuleName::django_models_fields()
                    && *c.name(self) == AUTO_FIELD_MIXIN)
        })
    }

    fn is_django_non_assignable_field_type(&self, ty: &Type) -> bool {
        self.django_type_matches_mro(ty, |c| {
            c.is(KnownClass::DjangoManyToManyField)
                || (c.module_name().as_str() == "django.contrib.contenttypes.fields"
                    && *c.name(self) == GENERIC_RELATION)
        })
    }

    fn is_django_generic_foreign_key_type(&self, ty: &Type) -> bool {
        self.django_type_matches_mro(ty, |c| {
            c.module_name().as_str() == "django.contrib.contenttypes.fields"
                && *c.name(self) == GENERIC_FOREIGN_KEY
        })
    }

    fn is_django_foreign_key_like_type(&self, ty: &Type) -> bool {
        self.django_type_matches_mro(ty, |c| self.is_foreign_key_like_field(c))
    }

    /// Resolve `<parent>_ptr` and `<parent>_ptr_id` links created by multi-table inheritance.
    fn django_parent_pointer_field_type(
        &self,
        model: &Class,
        name: &Name,
        depth: usize,
    ) -> Option<Type> {
        let (prefix, is_id) = if let Some(prefix) = name.as_str().strip_suffix("_ptr_id") {
            (prefix, true)
        } else {
            (name.as_str().strip_suffix("_ptr")?, false)
        };
        if prefix.is_empty()
            || self
                .get_metadata_for_class(model)
                .django_model_metadata()
                .and_then(|dm| dm.manager_meta.as_ref())
                .is_some_and(|meta| meta.is_proxy)
        {
            return None;
        }
        let mro = self.get_mro_for_class(model);
        let parent = mro
            .ancestors_no_object()
            .iter()
            .map(|ancestor| ancestor.class_object())
            .find(|ancestor| {
                !ancestor.is(KnownClass::DjangoModel)
                    && self
                        .get_metadata_for_class(ancestor)
                        .django_model_metadata()
                        .is_some_and(|dm| {
                            dm.manager_meta
                                .as_ref()
                                .is_none_or(|meta| meta.is_abstract != Some(true))
                        })
                    && ancestor.name(self).as_str().to_lowercase() == prefix
            })?;
        if is_id {
            Some(
                self.django_model_field_setter_type_impl(
                    parent,
                    &PK,
                    DjangoFieldWriteKind::Update,
                    depth + 1,
                )
                .map(|ty| self.strip_none(ty))
                .unwrap_or_else(|| self.heap.mk_any_implicit()),
            )
        } else {
            Some(self.instantiate(parent))
        }
    }

    /// Resolve a literal AUTH_USER_MODEL without importing Django at runtime.
    pub(crate) fn django_user_model(&self) -> Option<Class> {
        let settings = self.django_settings_module()?;
        self.exports.module_exists(settings).finding()?;
        let (app_label, model_name) =
            match self.try_get_from_export(settings, Name::new_static("AUTH_USER_MODEL")) {
                Some(Type::Literal(lit)) => {
                    let Lit::Str(value) = &lit.value else {
                        return None;
                    };
                    value.split_once('.')?
                }
                None => ("auth", "User"),
                _ => return None,
            };
        if !is_python_identifier(app_label) || !is_python_identifier(model_name) {
            return None;
        }
        let module = if app_label == "auth" {
            ModuleName::from_str("django.contrib.auth.models")
        } else {
            ModuleName::from_str(&format!("{app_label}.models"))
        };
        self.django_model_for_label(app_label, model_name, module)
    }

    fn django_model_for_label(
        &self,
        app_label: &str,
        model_name: &str,
        fallback_module: ModuleName,
    ) -> Option<Class> {
        let configured = self
            .django_model_modules()
            .filter(|module| django_app_label(module) == Some(app_label));
        for module in configured.chain([fallback_module]) {
            if let Some(Type::ClassDef(cls)) =
                self.try_get_from_export(module, Name::new(model_name))
                && self.get_metadata_for_class(cls).is_django_model()
            {
                return Some(*cls);
            }
        }
        None
    }

    /// Resolve aggregate values with the same expression rules as model annotations.
    pub(crate) fn infer_django_aggregate_call(
        &self,
        callee: &Type,
        args: &[CallArg],
        keywords: &[CallKeyword],
        errors: &ErrorCollector,
    ) -> Option<AnonymousTypedDictInner> {
        let Type::BoundMethod(method) = callee else {
            return None;
        };
        let receiver = method.obj.general_class_type(self)?;
        // Positional arguments require Django's generated expression aliases.
        if !args.is_empty() || keywords.is_empty() {
            return None;
        }
        let base = self
            .django_queryset_base(&receiver)
            .or_else(|| self.django_known_base(&receiver, KnownClass::DjangoBaseManager))?;
        let row = if base.is(KnownClass::DjangoQuerySet) {
            let [model, row] = base.targs().as_slice() else {
                return None;
            };
            // Model rows retain annotations. values() replaces the row, so only model fields
            // remain available for reference resolution after that operation.
            if matches!(row, Type::ClassType(cls) if self.get_metadata_for_class(cls.class_object()).is_django_model())
            {
                row.clone()
            } else {
                model.clone()
            }
        } else {
            base.targs().as_slice().first()?.clone()
        };
        let fields = keywords
            .iter()
            .map(|keyword| {
                let name = keyword.arg?.id.clone();
                let ty = self.django_expression_type(&keyword.value.infer(self, errors), &row);
                let ty = self.solver().force(ty, self);
                if ty.contains_implicit_any() {
                    return None;
                }
                Some((
                    name,
                    TypedDictField {
                        ty,
                        required: true,
                        read_only_reason: None,
                    },
                ))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(AnonymousTypedDictInner { fields })
    }

    /// Refine only the dictionary result declared by Django's aggregate stubs.
    pub(crate) fn apply_django_aggregate_call(
        &self,
        result: Type,
        fields: Option<AnonymousTypedDictInner>,
    ) -> Type {
        if let Some(fields) = fields
            && let Type::ClassType(cls) = &result
            && cls.is(KnownClass::Dict)
            && let [Type::ClassType(key), value] = cls.targs().as_slice()
            && key.is(KnownClass::Str)
            && value.is_any()
        {
            self.heap.mk_anonymous_typed_dict(fields)
        } else {
            result
        }
    }

    pub(crate) fn infer_django_annotate_call(
        &self,
        keywords: &[CallKeyword],
        errors: &ErrorCollector,
    ) -> Option<SmallMap<Name, (TextRange, Type)>> {
        // Positional annotations require Django's generated expression aliases.
        let attributes: SmallMap<_, _> = keywords
            .iter()
            .filter_map(|keyword| {
                let arg = keyword.arg?;
                Some((
                    arg.id.clone(),
                    (arg.range, keyword.value.infer(self, errors)),
                ))
            })
            .collect();
        if attributes.is_empty() {
            None
        } else {
            Some(attributes)
        }
    }

    fn insert_django_instance_field(fields: &mut AnonymousTypedDictInner, name: Name, ty: Type) {
        let field = TypedDictField {
            ty,
            required: true,
            read_only_reason: None,
        };
        match fields
            .fields
            .iter_mut()
            .find(|(existing, _)| existing == &name)
        {
            Some((_, existing)) => *existing = field,
            None => fields.fields.push((name, field)),
        }
    }

    fn update_django_queryset_row_fields(
        &self,
        result: Type,
        add_fields: impl FnOnce(&ClassType, &mut AnonymousTypedDictInner, bool) -> bool,
    ) -> Type {
        let (queryset, is_self) = match result {
            Type::ClassType(queryset) => (queryset, false),
            Type::SelfType(queryset) => (queryset, true),
            result => return result,
        };
        let wrap = |queryset| {
            if is_self {
                self.heap.mk_self_type(queryset)
            } else {
                self.heap.mk_class_type(queryset)
            }
        };
        let Some(mut base) = self.django_queryset_base(&queryset) else {
            return wrap(queryset);
        };
        if base.targs().len() != 2 {
            return wrap(queryset);
        }
        let Type::ClassType(row) = &base.targs().as_slice()[1] else {
            return wrap(queryset);
        };
        if !self
            .get_metadata_for_class(row.class_object())
            .is_django_model()
        {
            return wrap(queryset);
        }
        // The added fields live on the row's class type, so they survive every operation that
        // passes the row along as a type, including solving the type variables of generic
        // `QuerySet` methods.
        let mut fields = row.instance_fields().cloned().unwrap_or_default();
        if !add_fields(row, &mut fields, is_self) || is_self {
            return wrap(queryset);
        }
        let row = row.clone().with_instance_fields(fields);
        base.targs_mut().as_mut()[1] = self.heap.mk_class_type(row);
        self.heap.mk_class_type(queryset.with_django_base(base))
    }

    pub(crate) fn apply_django_annotate_call(
        &self,
        result: Type,
        attributes: Option<SmallMap<Name, (TextRange, Type)>>,
        errors: &ErrorCollector,
    ) -> Type {
        let Some(attributes) = attributes else {
            return result;
        };
        self.update_django_queryset_row_fields(result, |row, fields, is_self| {
            let model = row.class_object();
            let mut added = false;
            // Later annotations can reference the fields introduced by earlier keywords.
            // A later `annotate` overrides a field of the same name.
            for (name, (range, expression)) in attributes {
                if self.django_model_has_field(model, &name) {
                    self.error(
                        errors,
                        range,
                        ErrorKind::BadKeywordArgumentDjangoAnnotate,
                        format!(
                            "Annotation `{name}` conflicts with a field on model `{}`",
                            model.name(self),
                        ),
                    );
                    continue;
                }
                if is_self {
                    continue;
                }
                let context = self
                    .heap
                    .mk_class_type(row.clone().with_instance_fields(fields.clone()));
                let ty = self.django_expression_type(&expression, &context);
                Self::insert_django_instance_field(fields, name, ty);
                added = true;
            }
            added
        })
    }

    /// Whether `name` is a declared field, auto-generated `id` primary key, or
    /// `<fk>_id` attribute name on `model`, which Django rejects in `annotate()`.
    fn django_model_has_field(&self, model: &Class, name: &Name) -> bool {
        if *name == ID
            && self
                .get_metadata_for_class(model)
                .django_model_metadata()
                .is_some_and(|meta| meta.custom_primary_key_field.is_none())
        {
            return true;
        }
        if let Some(member) = self.get_non_synthesized_class_member(model, name)
            && self.is_django_field_type(&member.ty())
        {
            return true;
        }
        if let Some(base_name) = name.as_str().strip_suffix("_id")
            && !base_name.is_empty()
            && let Some(member) =
                self.get_non_synthesized_class_member(model, &Name::new(base_name))
            && self.is_django_foreign_key_like_type(&member.ty())
        {
            return true;
        }
        false
    }

    fn is_django_field_type(&self, ty: &Type) -> bool {
        match ty {
            Type::ClassType(cls) => {
                cls.is(KnownClass::DjangoField)
                    || self.inherits_from_django_field(cls.class_object())
            }
            Type::Union(union) => union
                .members
                .iter()
                .all(|member| self.is_django_field_type(member)),
            _ => false,
        }
    }

    /// Preserve `Prefetch` constructor arguments until `prefetch_related` applies them to a query.
    pub(crate) fn apply_django_prefetch_call(
        &self,
        result: Type,
        args: &[CallArg],
        keywords: &[CallKeyword],
    ) -> Type {
        let Type::ClassType(prefetch) = &result else {
            return result;
        };
        let swallower = self.error_swallower();
        let argument = |position, name| self.arg_type(args, keywords, position, name, &swallower);
        let lookup = argument(0, "lookup").unwrap_or_else(|| self.heap.mk_any_implicit());
        let queryset = argument(1, "queryset").unwrap_or_else(|| self.heap.mk_none());
        let to_attr = argument(2, "to_attr").unwrap_or_else(|| self.heap.mk_none());
        self.heap.mk_class_type(
            prefetch
                .clone()
                .with_django_prefetch(lookup, queryset, to_attr),
        )
    }

    /// Add `Prefetch(..., to_attr="...")` attributes to the returned queryset's row type.
    pub(crate) fn apply_django_prefetch_related_call(
        &self,
        result: Type,
        args: &[CallArg],
    ) -> Type {
        let swallower = self.error_swallower();
        let prefetches: Vec<_> = args
            .iter()
            .filter_map(|arg| match arg {
                CallArg::Arg(value) => Some(value.infer(self, &swallower)),
                CallArg::Star(..) => None,
            })
            .collect();
        if prefetches.is_empty() {
            return result;
        }
        self.update_django_queryset_row_fields(result, |row, fields, is_self| {
            if is_self {
                return false;
            }
            let mut changed = false;
            for prefetch in &prefetches {
                if let Some((name, ty)) = self.django_prefetch_field(prefetch, row) {
                    Self::insert_django_instance_field(fields, name, ty);
                    changed = true;
                }
            }
            changed
        })
    }

    /// Resolve a `Prefetch(..., to_attr="...")` argument to the attribute it adds to `row`.
    fn django_prefetch_field(&self, prefetch: &Type, row: &ClassType) -> Option<(Name, Type)> {
        let prefetch = self.solver().force(prefetch.clone(), self);
        let Type::ClassType(cls) = &prefetch else {
            return None;
        };
        let (lookup, queryset, to_attr) = match cls.django_specialization() {
            Some(DjangoSpecialization::Prefetch {
                lookup,
                queryset,
                to_attr,
            }) => (lookup.clone(), queryset.clone(), to_attr.clone()),
            _ => {
                let base = self.django_known_base(cls, KnownClass::DjangoPrefetch)?;
                let [lookup, queryset, to_attr] = base.targs().as_slice() else {
                    return None;
                };
                (lookup.clone(), queryset.clone(), to_attr.clone())
            }
        };
        let to_attr = self.solver().force(to_attr, self);
        let Type::Literal(lit) = &to_attr else {
            return None;
        };
        let Lit::Str(to_attr_name) = &lit.value else {
            return None;
        };
        if !is_python_identifier(to_attr_name) {
            return None;
        }
        let attr_name = Name::new(to_attr_name);

        let lookup = self.solver().force(lookup, self);
        let relation_ty = if let Type::Literal(lit) = &lookup
            && let Lit::Str(path) = &lit.value
        {
            // A lookup containing `__` attaches `to_attr` to an intermediate related object, not
            // to the root queryset's row model.
            if path.contains("__") {
                return None;
            }
            let row_ty = self.heap.mk_class_type(row.clone());
            let lookup_name = Name::new(path);
            self.has_attr(&row_ty, &lookup_name).then(|| {
                self.solver().force(
                    self.attr_infer_for_type(
                        &row_ty,
                        &lookup_name,
                        TextRange::default(),
                        &self.error_swallower(),
                        None,
                    ),
                    self,
                )
            })
        } else {
            None
        };

        let queryset = self.solver().force(queryset, self);
        // Each `QuerySet` member of `queryset` loads its row type, and any other member, such as
        // `None`, loads `model`.
        let prefetched = |model: Option<&Type>| {
            let mut rows = Vec::new();
            self.map_over_union(&queryset, |member| {
                let row_ty = if let Type::ClassType(qs_cls) = member
                    && let Some(base) = self.django_queryset_base(qs_cls)
                    && let [_, qs_row] = base.targs().as_slice()
                {
                    let qs_row = self.solver().force(qs_row.clone(), self);
                    (!qs_row.is_any()).then_some(qs_row)
                } else {
                    None
                };
                if let Some(ty) = row_ty.or_else(|| model.cloned()) {
                    rows.push(ty);
                }
            });
            (!rows.is_empty()).then(|| self.unions(rows))
        };

        // A single-valued relation is a model, or `None` when a row has no related object.
        let single_valued = relation_ty.as_ref().and_then(|attr_ty| {
            let (nones, models): (Vec<_>, Vec<_>) =
                attr_ty.as_unions().iter().partition(|m| m.is_none());
            let all_models = models.iter().all(|m| {
                matches!(
                    m,
                    Type::ClassType(cls)
                        if self.get_metadata_for_class(cls.class_object()).is_django_model()
                )
            });
            (!models.is_empty() && all_models).then(|| {
                (
                    self.unions(models.into_iter().cloned().collect()),
                    !nones.is_empty(),
                )
            })
        });
        let field_ty = if let Some((model, nullable)) = single_valued {
            prefetched(Some(&model)).map(|row| {
                if nullable {
                    self.union(row, self.heap.mk_none())
                } else {
                    row
                }
            })
        } else {
            // A many-valued relation or an unresolved lookup produces a list.
            let model = if let Some(Type::ClassType(attr_cls)) = &relation_ty
                && let Some(manager) =
                    self.django_known_base(attr_cls, KnownClass::DjangoBaseManager)
            {
                manager.targs().as_slice().first().cloned()
            } else {
                None
            };
            prefetched(model.as_ref()).map(|row| self.heap.mk_class_type(self.stdlib.list(row)))
        };
        Some((
            attr_name,
            field_ty.unwrap_or_else(|| self.heap.mk_any_implicit()),
        ))
    }
    /// Preserve constructor arguments whose meaning depends on the receiving query.
    pub(crate) fn apply_django_expression_call(
        &self,
        result: Type,
        rule: ExpressionTypeRule,
        args: &[CallArg],
        keywords: &[CallKeyword],
        errors: &ErrorCollector,
    ) -> Type {
        let Type::ClassType(expression) = &result else {
            return result;
        };
        let sources = if matches!(
            rule,
            ExpressionTypeRule::Reference | ExpressionTypeRule::Value
        ) {
            let name = if rule == ExpressionTypeRule::Reference {
                "name"
            } else {
                "value"
            };
            vec![
                self.arg_type(args, keywords, 0, name, errors)
                    .unwrap_or_else(|| self.heap.mk_any_implicit()),
            ]
        } else if rule == ExpressionTypeRule::When {
            vec![
                self.arg_type(args, keywords, 1, "then", errors)
                    .unwrap_or_else(|| self.heap.mk_none()),
            ]
        } else if args.iter().any(|arg| matches!(arg, CallArg::Star(..))) {
            // A star argument can supply an unknown number of sources.
            vec![self.heap.mk_any_implicit()]
        } else if expression.is(KnownClass::DjangoCast)
            || expression.is(KnownClass::DjangoExpressionWrapper)
        {
            self.arg_type(args, keywords, 0, "expression", errors)
                .into_iter()
                .collect()
        } else {
            args.iter()
                .map(|arg| match arg {
                    CallArg::Arg(value) | CallArg::Star(value, _) => value.infer(self, errors),
                })
                .collect()
        };
        let output_field = if expression.is(KnownClass::DjangoValue)
            || expression.is(KnownClass::DjangoExpressionWrapper)
            || expression.is(KnownClass::DjangoCast)
        {
            self.arg_type(args, keywords, 1, "output_field", errors)
        } else {
            self.keyword_arg_type(keywords, "output_field", errors)
        };
        let output_type = output_field
            .map(|field| self.django_expression_field_type(&field))
            .unwrap_or_else(|| self.heap.mk_none());
        let default = self
            .keyword_arg_type(keywords, "default", errors)
            .unwrap_or_else(|| self.heap.mk_none());
        self.heap
            .mk_class_type(
                expression
                    .clone()
                    .with_django_expression(sources, output_type, default),
            )
    }

    /// Read an expression's output field without requiring a model declaration.
    fn django_expression_field_type(&self, field: &Type) -> Type {
        let field = self.solver().force(field.clone(), self);
        if field.is_none() {
            return self.heap.mk_none();
        }
        let Type::ClassType(field) = &field else {
            return self.heap.mk_any_implicit();
        };
        // Stub releases name and order a subclass's type parameters differently, but every
        // field is `Field[_ST, _GT]` at its root, so the read type is that base's second
        // argument.
        let Some(base) = self.django_known_base(field, KnownClass::DjangoField) else {
            return self.heap.mk_any_implicit();
        };
        if let [_, get_type] = base.targs().as_slice() {
            let get_type = self.solver().force(get_type.clone(), self);
            if !matches!(get_type, Type::Any(AnyStyle::Implicit)) {
                return get_type;
            }
        }
        // django-stubs releases before 6.1.3 give `Field`'s type parameters no defaults and declare
        // the read type here instead. Remove this fallback when pyrefly stops supporting them.
        self.get_class_member(field.class_object(), &DJANGO_PRIVATE_GET_TYPE)
            .map_or_else(|| self.heap.mk_any_implicit(), |member| member.ty())
    }

    /// Resolve supported expressions to database values in the receiving row.
    fn django_expression_type(&self, expression: &Type, row: &Type) -> Type {
        self.distribute_over_union(expression, |expression| {
            let Type::ClassType(cls) = expression else {
                return self.heap.mk_any_implicit();
            };
            let Some((rule, nullability)) = self.django_expression_rule(cls.class_object()) else {
                return self.heap.mk_any_implicit();
            };
            let unknown = [self.heap.mk_any_implicit()];
            let none = self.heap.mk_none();
            let (sources, output_type, default) = match cls.django_specialization() {
                Some(DjangoSpecialization::Expression {
                    sources,
                    output_type,
                    default,
                }) => (sources, output_type, default),
                _ => (unknown.as_slice(), &none, &none),
            };
            if rule == ExpressionTypeRule::Reference {
                return sources.first().map_or_else(
                    || self.heap.mk_any_implicit(),
                    |source| self.django_expression_reference(source, row),
                );
            }
            let mut sources = sources
                .iter()
                .map(|source| {
                    if rule == ExpressionTypeRule::Value {
                        source.clone().promote(self.stdlib)
                    } else {
                        self.django_expression_source_type(source, row, true)
                    }
                })
                .collect::<Vec<_>>();
            let default = self.django_expression_source_type(
                default,
                row,
                rule == ExpressionTypeRule::Case,
            );
            if rule == ExpressionTypeRule::Case {
                sources.push(default.clone());
            }
            let source_type = self.unions(sources.clone());
            let inferred = match rule {
                ExpressionTypeRule::Reference => unreachable!("F references are resolved above"),
                ExpressionTypeRule::Value => match &source_type {
                    Type::None => source_type.clone(),
                    Type::ClassType(value)
                        if matches!(
                            value.known(),
                            Some(
                                KnownClass::Bool
                                    | KnownClass::Bytes
                                    | KnownClass::Float
                                    | KnownClass::Int
                                    | KnownClass::Str
                                    | KnownClass::Decimal
                                    | KnownClass::Datetime
                                    | KnownClass::DatetimeDate
                                    | KnownClass::DatetimeTime
                                    | KnownClass::DatetimeTimedelta
                            )
                        ) => source_type.clone(),
                    _ => self.heap.mk_any_implicit(),
                },
                ExpressionTypeRule::Sources | ExpressionTypeRule::Case | ExpressionTypeRule::When => source_type,
                ExpressionTypeRule::Sum => {
                    // SQL adds boolean values as integers and can produce values greater than one.
                    self.distribute_over_union(&source_type, |ty| {
                        if matches!(ty, Type::ClassType(cls) if cls.is(KnownClass::Bool)) {
                            self.heap.mk_class_type(self.stdlib.int().clone())
                        } else {
                            ty.clone()
                        }
                    })
                }
                ExpressionTypeRule::Numeric => {
                    self.distribute_over_union(&source_type, |ty| {
                        if matches!(ty, Type::ClassType(cls) if cls.is(KnownClass::Int) || cls.is(KnownClass::Bool)) {
                            self.heap.mk_class_type(self.stdlib.float().clone())
                        } else if ty.is_none()
                            || matches!(ty, Type::ClassType(cls) if matches!(
                                cls.known(),
                                Some(KnownClass::Float | KnownClass::Decimal | KnownClass::DatetimeTimedelta)
                            ))
                        {
                            ty.clone()
                        } else {
                            self.heap.mk_any_implicit()
                        }
                    })
                }
                ExpressionTypeRule::OutputField => self.heap.mk_any_implicit(),
            };
            let ty = if !output_type.is_none() {
                output_type.clone()
            } else if matches!(rule, ExpressionTypeRule::Value | ExpressionTypeRule::When) {
                inferred
            } else {
                let field = self.attr_infer_for_type(
                    expression,
                    &Name::new_static("output_field"),
                    TextRange::default(),
                    &self.error_swallower(),
                    None,
                );
                let output = self.django_expression_field_type(&field);
                if output.is_any() { inferred } else { output }
            };
            let nullable = match nullability {
                SqlNullRule::Never => false,
                SqlNullRule::AnySource => sources.iter().any(|ty| self.django_expression_may_be_none(ty)),
                SqlNullRule::AllSources => sources.iter().all(|ty| self.django_expression_may_be_none(ty)),
                SqlNullRule::Default => self.django_expression_may_be_none(&default),
            };
            if nullable {
                self.union(ty, self.heap.mk_none())
            } else {
                self.distribute_over_union(&ty, |ty| {
                    if ty.is_none() {
                        self.heap.mk_never()
                    } else {
                        ty.clone()
                    }
                })
            }
        })
    }

    /// Interpret strings as field paths where Django uses F(). Other defaults remain literal values.
    fn django_expression_source_type(
        &self,
        source: &Type,
        row: &Type,
        strings_are_fields: bool,
    ) -> Type {
        self.distribute_over_union(source, |source| {
            if strings_are_fields
                && let Type::Literal(lit) = source
                && let Lit::Str(path) = &lit.value
            {
                // Count("*") counts rows rather than resolving a model field.
                if path.as_str() == "*" {
                    return self.heap.mk_any_implicit();
                }
                return self.django_expression_reference(source, row);
            }
            if let Type::ClassType(cls) = source
                && self.django_expression_rule(cls.class_object()).is_some()
            {
                self.django_expression_type(source, row)
            } else {
                source.clone().promote(self.stdlib)
            }
        })
    }

    /// Unknown values can be SQL NULL as well as values of an unresolved type.
    fn django_expression_may_be_none(&self, ty: &Type) -> bool {
        let mut nullable = false;
        self.map_over_union(ty, |ty| nullable |= ty.is_none() || ty.is_any());
        nullable
    }

    /// Resolve a literal Django field path, including traversal through related managers.
    fn django_expression_reference(&self, source: &Type, row: &Type) -> Type {
        let Type::Literal(lit) = source else {
            return self.heap.mk_any_implicit();
        };
        let Lit::Str(path) = &lit.value else {
            return self.heap.mk_any_implicit();
        };
        let mut ty = row.clone();
        for part in path.split("__") {
            ty = self.distribute_over_union(&ty, |base| {
                if base.is_none() {
                    return base.clone();
                }
                let related_manager = match base {
                    Type::ClassType(cls) => {
                        self.django_known_base(cls, KnownClass::DjangoBaseManager)
                    }
                    _ => None,
                };
                let base = if let Some(manager) = &related_manager {
                    manager
                        .targs()
                        .as_slice()
                        .first()
                        .cloned()
                        .unwrap_or_else(|| self.heap.mk_any_implicit())
                } else {
                    base.clone()
                };
                let mut name = Name::new(part);
                if let Some(ty) = self.django_annotated_fields(&base).get(&name) {
                    return ty.clone();
                }
                let ty = if let Type::ClassType(model) = &base
                    && let Some(field) = self.get_class_member(model.class_object(), &name)
                    && let Some(query_type) = self.django_field_query_type(&field.ty())
                {
                    query_type
                } else {
                    if !self.has_attr(&base, &name) {
                        // Default reverse query names omit the accessor's `_set` suffix.
                        let reverse = Name::new(format!("{part}_set"));
                        let reverse_type = self.attr_infer_for_type(
                            &base,
                            &reverse,
                            TextRange::default(),
                            &self.error_swallower(),
                            None,
                        );
                        if self.is_django_manager_type(&reverse_type) {
                            name = reverse;
                        } else {
                            return self.heap.mk_any_implicit();
                        }
                    }
                    self.attr_infer_for_type(
                        &base,
                        &name,
                        TextRange::default(),
                        &self.error_swallower(),
                        None,
                    )
                };
                if related_manager.is_some() {
                    // A reverse relation can have no matching rows in a left join.
                    self.union(ty, self.heap.mk_none())
                } else {
                    ty
                }
            });
        }
        self.distribute_over_union(&ty, |ty| {
            if let Type::ClassType(cls) = ty
                && self
                    .get_metadata_for_class(cls.class_object())
                    .is_django_model()
            {
                // A query returns a relation's stored key, rather than a model instance.
                self.get_pk_field_type(cls.class_object())
                    .map(|(ty, _)| ty)
                    .unwrap_or_else(|| self.heap.mk_any_implicit())
            } else if self.is_django_manager_type(ty) {
                self.heap.mk_any_implicit()
            } else {
                ty.clone()
            }
        })
    }

    /// The fields that `annotate` added to a model row, collected across union members.
    pub(crate) fn django_annotated_fields(&self, ty: &Type) -> SmallMap<Name, Type> {
        let mut fields = SmallMap::new();
        for member in ty.clone().into_unions() {
            if let Type::ClassType(cls) = member
                && let Some(annotations) = cls.instance_fields()
            {
                for (name, field) in &annotations.fields {
                    fields.insert(name.clone(), field.ty.clone());
                }
            }
        }
        fields
    }

    fn is_one_to_one_field(&self, field: &Class) -> bool {
        field.is(KnownClass::DjangoOneToOneField)
    }

    /// Fill inferred descriptor arguments while retaining declared arguments.
    fn specialize_django_field_descriptor(
        &self,
        field: &ClassType,
        get_type: Type,
        set_type: Type,
        infer_arguments: bool,
    ) -> ClassType {
        let mut field = field.clone();
        for (param, arg) in field.targs_mut().iter_paired_mut() {
            match param.name().as_str() {
                "_ST" if infer_arguments || matches!(arg, Type::Any(AnyStyle::Implicit)) => {
                    *arg = set_type.clone();
                }
                "_GT" if infer_arguments || matches!(arg, Type::Any(AnyStyle::Implicit)) => {
                    *arg = get_type.clone();
                }
                "_To" | "_Through" if matches!(arg, Type::Any(AnyStyle::Implicit)) => {
                    if let Type::ClassType(manager) = &get_type
                        && let [target, through] = manager.targs().as_slice()
                    {
                        *arg = if param.name().as_str() == "_To" {
                            target.clone()
                        } else {
                            through.clone()
                        };
                    }
                }
                _ => {}
            }
        }
        field
    }

    /// Specialize model fields while retaining their normal descriptor overloads.
    pub(crate) fn get_django_class_field_type(
        &self,
        ty: &Type,
        class: &Class,
        name: &Name,
        definition: &ClassFieldDefinition,
    ) -> Option<Type> {
        let initial_value = match definition {
            ClassFieldDefinition::AssignedInBody { value, .. } => match value.as_ref() {
                ExprOrBinding::Expr(expr) => Some(expr),
                ExprOrBinding::Binding(_) => None,
            },
            _ => None,
        };
        if !self.get_metadata_for_class(class).is_django_model() {
            return self
                .get_django_field_types(ty, class, Some(name), initial_value)
                .map(|(get_type, _)| get_type);
        }
        let has_annotation_type = match definition {
            ClassFieldDefinition::AssignedInBody {
                annotation: Some(annotation),
                ..
            }
            | ClassFieldDefinition::DeclaredByAnnotation { annotation, .. } => {
                self.get_idx(*annotation).annotation.ty.is_some()
            }
            _ => false,
        };
        // Constructor type parameters describe inference holes before arguments such as
        // `db_default` solve them. A specialized constructor has no such parameters.
        let infer_arguments = !has_annotation_type
            && initial_value
                .and_then(|expr| expr.as_call_expr())
                .and_then(|call| {
                    self.unwrap_class_object_silently(
                        &self.expr_infer(&call.func, &self.error_swallower()),
                    )
                })
                .is_some_and(|(parameters, _)| !parameters.is_empty());
        let specialized = self.distribute_over_union(ty, |member| {
            let types = if infer_arguments && let Type::ClassType(field) = member {
                self.get_django_field_types_from_class(
                    field.class_object(),
                    class,
                    Some(name),
                    initial_value,
                )
            } else {
                self.get_django_field_types(member, class, Some(name), initial_value)
            };
            let Some((get_type, set_type)) = types else {
                return member.clone();
            };
            if let Type::ClassType(field) = member
                && self.inherits_from_django_field(field.class_object())
            {
                let Type::ClassType(field) = self.solver().force(member.clone(), self) else {
                    unreachable!("forcing a field instance preserves its class type")
                };
                let is_explicit = |name: &str| {
                    !infer_arguments
                        && field.targs().iter_paired().any(|(param, arg)| {
                            param.name().as_str() == name
                                && !matches!(arg, Type::Any(AnyStyle::Implicit))
                        })
                };
                let (get_type, query_type) = if !is_explicit("_GT")
                    && let Some(wrapper) = self.django_file_field_read_type(field.class_object())
                {
                    (wrapper, Some(get_type))
                } else {
                    (get_type, None)
                };
                let override_type = if is_explicit("_ST") {
                    set_type.clone()
                } else {
                    get_type.clone()
                };
                let field = self.specialize_django_field_descriptor(
                    &field,
                    get_type.clone(),
                    set_type.clone(),
                    infer_arguments,
                );
                self.heap.mk_class_type(field.with_django_field(
                    get_type,
                    set_type,
                    override_type,
                    query_type,
                ))
            } else {
                get_type
            }
        });
        (specialized != *ty).then_some(specialized)
    }

    /// SQL expressions use the stored value, before any file descriptor wraps it.
    fn django_field_query_type(&self, ty: &Type) -> Option<Type> {
        match ty {
            Type::ClassType(cls) => match cls.django_specialization()? {
                DjangoSpecialization::Field { query_type, .. } => Some(query_type.clone()),
                _ => None,
            },
            Type::Union(_) => {
                let mut found = false;
                let result = self.distribute_over_union(ty, |member| {
                    if let Some(query_type) = self.django_field_query_type(member) {
                        found = true;
                        query_type
                    } else {
                        member.clone()
                    }
                });
                found.then_some(result)
            }
            _ => None,
        }
    }

    /// Resolve constructed fields to their instance read and assignment contracts.
    pub(crate) fn django_field_instance_types(&self, ty: &Type) -> Option<(Type, Type)> {
        match ty {
            Type::ClassType(cls) => match cls.django_specialization()? {
                DjangoSpecialization::Field {
                    get_type, set_type, ..
                } => Some((get_type.clone(), set_type.clone())),
                _ => None,
            },
            Type::Union(union) => {
                let (index, (get_type, set_type)) =
                    union
                        .members
                        .iter()
                        .enumerate()
                        .find_map(|(index, member)| {
                            self.django_field_instance_types(member)
                                .map(|types| (index, types))
                        })?;
                let mut get_types = union.members[..index].to_vec();
                let mut set_types = get_types.clone();
                get_types.push(get_type);
                set_types.push(set_type);
                for member in &union.members[index + 1..] {
                    let (get_type, set_type) = self
                        .django_field_instance_types(member)
                        .unwrap_or_else(|| (member.clone(), member.clone()));
                    get_types.push(get_type);
                    set_types.push(set_type);
                }
                // Reading may produce any branch, but a write must satisfy every branch.
                Some((
                    self.unions(get_types),
                    self.intersect_guarantees(&set_types),
                ))
            }
            _ => None,
        }
    }

    /// Django wraps stored file names, including `None`, when a model attribute is read.
    fn django_file_field_read_type(&self, field: &Class) -> Option<Type> {
        let mro = self.get_mro_for_class(field);
        let default = iter::once(field.known())
            .chain(mro.ancestors_no_object().iter().map(ClassType::known))
            .find_map(|known| match known {
                Some(KnownClass::DjangoFileField) => Some("FieldFile"),
                Some(KnownClass::DjangoImageField) => Some("ImageFieldFile"),
                _ => None,
            })?;
        if let Some(member) = self.get_class_member_with_defining_class(field, &DESCRIPTOR_CLASS)
            && !matches!(
                member.defining_class.known(),
                Some(KnownClass::DjangoFileField | KnownClass::DjangoImageField)
            )
        {
            return None;
        }
        if let Some(member) = self.get_class_member(field, &ATTR_CLASS)
            && let Some((_, ty)) = self.unwrap_class_object_silently(&member.ty())
        {
            return Some(ty);
        }
        // Older django-stubs omit the built-in attr_class declarations.
        let wrapper = self.try_get_from_export(
            ModuleName::from_str("django.db.models.fields.files"),
            Name::new_static(default),
        )?;
        self.unwrap_class_object_silently(wrapper).map(|(_, ty)| ty)
    }

    /// Return the read and assignment types of a Django field.
    pub(crate) fn get_django_field_types(
        &self,
        ty: &Type,
        class: &Class,
        field_name: Option<&Name>,
        initial_value_expr: Option<&Expr>,
    ) -> Option<(Type, Type)> {
        match ty {
            Type::ClassType(cls) if cls.is(KnownClass::DjangoGetter) => cls
                .targs()
                .as_slice()
                .first()
                .map(|ty| (ty.clone(), ty.clone())),
            Type::ClassType(cls) => {
                let (mut get_type, mut set_type) = self.get_django_field_types_from_class(
                    cls.class_object(),
                    class,
                    field_name,
                    initial_value_expr,
                )?;
                // Explicit descriptor arguments take precedence over inferred defaults.
                for (param, arg) in cls.targs().iter_paired() {
                    let arg = self.solver().force(arg.clone(), self);
                    if !matches!(arg, Type::Any(AnyStyle::Implicit)) {
                        match param.name().as_str() {
                            "_GT" => get_type = arg,
                            "_ST" => set_type = arg,
                            _ => {}
                        }
                    }
                }
                Some((get_type, set_type))
            }
            Type::ClassDef(cls) => {
                self.get_django_field_types_from_class(cls, class, field_name, initial_value_expr)
            }
            Type::Union(f) => {
                let (first_index, (get_type, set_type)) =
                    f.members.iter().enumerate().find_map(|(index, variant)| {
                        self.get_django_field_types(variant, class, field_name, initial_value_expr)
                            .map(|types| (index, types))
                    })?;
                // Ordinary unions need no collections when none of their members transform.
                let mut get_types = Vec::with_capacity(f.members.len());
                let mut set_types = Vec::with_capacity(f.members.len());
                get_types.extend_from_slice(&f.members[..first_index]);
                set_types.extend_from_slice(&f.members[..first_index]);
                get_types.push(get_type);
                set_types.push(set_type);
                for variant in &f.members[first_index + 1..] {
                    let (get_type, set_type) = self
                        .get_django_field_types(variant, class, field_name, initial_value_expr)
                        .unwrap_or_else(|| (variant.clone(), variant.clone()));
                    get_types.push(get_type);
                    set_types.push(set_type);
                }
                Some((self.unions(get_types), self.unions(set_types)))
            }
            _ => None,
        }
    }

    fn get_django_field_types_from_class(
        &self,
        field: &Class,
        class: &Class,
        field_name: Option<&Name>,
        initial_value_expr: Option<&Expr>,
    ) -> Option<(Type, Type)> {
        if !(self.get_metadata_for_class(class).is_django_model()
            && self.inherits_from_django_field(field))
        {
            return None;
        }

        let base_type = if field_name.is_some()
            && (self.is_foreign_key_like_field(field) || self.is_many_to_many_field(field))
            && let Some(e) = initial_value_expr
            && let Some(call_expr) = e.as_call_expr()
            && let Some(to_expr) = call_expr.arguments.find_argument_value("to", 0)
            && let Some(model_type) = self.resolve_target(to_expr, class)
        {
            if self.is_many_to_many_field(field) {
                return self.get_manager_type(model_type).map(|ty| (ty.clone(), ty));
            }
            Some((model_type.clone(), model_type))
        } else {
            None
        };

        let base_type = base_type.or_else(|| {
            let get_type = self.get_class_member(field, &DJANGO_PRIVATE_GET_TYPE)?.ty();
            let set_type = self
                .get_class_member(field, &DJANGO_PRIVATE_SET_TYPE)
                .map(|field| field.ty())
                .unwrap_or_else(|| get_type.clone());
            Some((get_type, set_type))
        })?;

        let (base_get_type, set_type) = base_type;
        let get_type =
            self.narrow_charfield_choices(field, initial_value_expr, base_get_type.clone());
        let set_type = if get_type != base_get_type {
            // Ordinary writes must preserve the finite read type. Expressions retain their
            // declared assignment type because their database result is not known here.
            if let Some(combinable) =
                self.try_get_from_export(ModuleName::django_models_expressions(), COMBINABLE)
            {
                let combinable = self.class_def_to_instance_type(combinable);
                self.union(get_type.clone(), self.intersects(&[set_type, combinable]))
            } else {
                get_type.clone()
            }
        } else {
            set_type
        };

        if let Some(e) = initial_value_expr
            && let Some(call_expr) = e.as_call_expr()
            && self.is_django_field_nullable(call_expr)
        {
            Some((
                self.union(get_type, self.heap.mk_none()),
                self.union(set_type, self.heap.mk_none()),
            ))
        } else {
            Some((get_type, set_type))
        }
    }

    /// Narrow CharField with inline choices to a Literal type.
    /// Only blank=False is supported for now.
    fn narrow_charfield_choices(
        &self,
        field: &Class,
        initial_value_expr: Option<&Expr>,
        base_type: Type,
    ) -> Type {
        if let Some(e) = initial_value_expr
            && let Some(call_expr) = e.as_call_expr()
            && self.is_char_field(field)
            && !self.is_django_field_blank(call_expr)
            && let Some(literal_type) = self.extract_charfield_choices_literal_type(call_expr)
        {
            literal_type
        } else {
            base_type
        }
    }

    /// Check if a class is or inherits from Django's Field class
    fn inherits_from_django_field(&self, cls: &Class) -> bool {
        cls.is(KnownClass::DjangoField)
            || self
                .get_mro_for_class(cls)
                .ancestors(self.stdlib)
                .any(|ancestor| ancestor.is(KnownClass::DjangoField))
    }

    /// The type of a Django REST framework serializer field that `value` declares, if any.
    pub(crate) fn django_rest_framework_declared_field_type(
        &self,
        serializer: &Class,
        name: &Name,
        value: &Expr,
        errors: &ErrorCollector,
    ) -> Option<Type> {
        if !self
            .get_metadata_for_class(serializer)
            .is_django_rest_framework_serializer()
        {
            return None;
        }
        let Type::ClassType(field) =
            self.attribute_expr_infer(value, None, name, &self.error_swallower())
        else {
            return None;
        };
        iter::once(&field)
            .chain(
                self.get_mro_for_class(field.class_object())
                    .ancestors_no_object(),
            )
            .any(|field| field.class_object().is(KnownClass::RestFrameworkField))
            .then(|| self.attribute_expr_infer(value, None, name, errors))
    }

    /// Bind a constructor or `as_manager()` assignment on a Django model to the model, returning
    /// the manager type and the annotation that the field keeps from `inherited_annotation`.
    pub(crate) fn django_manager_assignment(
        &self,
        model: &Class,
        initial_value_expr: &Expr,
        inherited_annotation: Option<&Annotation>,
        errors: &ErrorCollector,
    ) -> Option<(Type, Option<Annotation>)> {
        // Standard manager interfaces allow model rebinding. Explicit custom interfaces
        // retain their declared type and use ordinary assignment checking.
        if !self.get_metadata_for_class(model).is_django_model()
            || inherited_annotation
                .and_then(|ann| ann.ty.as_ref())
                .is_some_and(
                    |ty| !matches!(ty, Type::ClassType(cls) if is_standard_django_manager(cls)),
                )
        {
            return None;
        }
        let call = initial_value_expr.as_call_expr()?;
        let callee = self.expr_infer(&call.func, &self.error_swallower());
        let constructor = if let Some(DjangoCall::AsManager) = callee
            .toplevel_func_metadata()
            .and_then(|metadata| self.django_function_call(metadata))
        {
            // `QuerySet.as_manager()` constructs `Manager.from_queryset(cls)`.
            let Expr::Attribute(attr) = call.func.as_ref() else {
                return None;
            };
            let receiver = self.expr_infer(&attr.value, &self.error_swallower());
            let (_, Type::ClassType(queryset)) = self.unwrap_class_object_silently(&receiver)?
            else {
                return None;
            };
            let Type::ClassDef(manager) = self.try_get_from_export(
                ModuleName::from_str("django.db.models.manager"),
                Name::new_static("Manager"),
            )?
            else {
                return None;
            };
            self.as_class_type_unchecked(manager)
                .with_django_queryset(queryset)
        } else {
            let (_, Type::ClassType(constructor)) = self.unwrap_class_object_silently(&callee)?
            else {
                return None;
            };
            constructor
        };
        let mut base = iter::once(&constructor)
            .chain(
                self.get_mro_for_class(constructor.class_object())
                    .ancestors(self.stdlib),
            )
            .find(|base| is_standard_django_manager(base))?
            .clone();
        let [original_model] = base.targs().as_slice() else {
            return None;
        };
        // A class that `from_queryset` returns carries its queryset: `Manager` on itself, which
        // is then also `base`, and a strict subclass on its effective base. A class that
        // inherits from one finds it on `base`. The effective base comes first, because the
        // latest `from_queryset` call sets the queryset that all manager methods use at runtime.
        let queryset = [constructor.effective_base(), Some(&base)]
            .into_iter()
            .flatten()
            .find_map(ClassType::django_queryset)
            .cloned();
        // Tentative diagnostics stay local until this path accepts the constructor result.
        let inference_errors = self.error_collector();
        let Type::ClassType(mut manager) = self.expr_infer(initial_value_expr, &inference_errors)
        else {
            return None;
        };
        if manager.class_object() != constructor.class_object() {
            return None;
        }
        errors.extend(inference_errors);
        let model = self.heap.mk_self_type(self.as_class_type_unchecked(model));
        // The model parameter can occur at any position in a custom manager's parameters.
        // Preserve other arguments inferred from the constructor.
        let model_parameter = manager
            .tparams()
            .iter()
            .position(|parameter| matches!(original_model, Type::Quantified(q) if q == parameter));
        if let Some(index) = model_parameter {
            manager.targs_mut().as_mut()[index] = model.clone();
        }
        base.targs_mut().as_mut()[0] = model.clone();
        if let Some(queryset) = &queryset {
            // Only `Manager` carries a queryset, so `base` is `Manager` here.
            base = base.with_django_queryset(
                self.bind_django_queryset_to_model(queryset.clone(), &model)?,
            );
        }
        let manager = if model_parameter.is_some() && queryset.is_none() {
            manager
        } else {
            // Bare and concretely bound subclasses cannot express rebinding in their arguments,
            // and no subclass can express a queryset in them.
            manager.with_django_base(base)
        };
        let mut manager = self.heap.mk_class_type(manager);
        self.expand_mut(&mut manager);
        self.error_any_type(
            AnyTypeSite::UnannotatedAttribute,
            &manager,
            initial_value_expr.range(),
            errors,
        );
        let annotation = inherited_annotation.and_then(|ann| {
            let qualifiers: Vec<_> = ann
                .qualifiers
                .iter()
                .filter(|q| matches!(q, Qualifier::ClassVar | Qualifier::Final))
                .cloned()
                .collect();
            (!qualifiers.is_empty()).then_some(Annotation {
                qualifiers,
                ty: None,
            })
        });
        Some((manager, annotation))
    }

    /// Record the queryset on the manager class that `from_queryset` returns, so that its
    /// instances have the queryset's methods.
    pub(crate) fn apply_django_from_queryset_call(
        &self,
        result: Type,
        args: &[CallArg],
        keywords: &[CallKeyword],
        errors: &ErrorCollector,
    ) -> Type {
        let Some(queryset_class) = self.arg_type(args, keywords, 0, "queryset_class", errors)
        else {
            return result;
        };
        let (Some((_, Type::ClassType(queryset))), Some((_, Type::ClassType(manager)))) = (
            self.unwrap_class_object_silently(&queryset_class),
            self.unwrap_class_object_silently(&result),
        ) else {
            return result;
        };
        // `Manager` carries the queryset itself, and a strict subclass carries it on its
        // effective `Manager` base.
        let Some(base) = self.django_known_base(&manager, KnownClass::DjangoManager) else {
            return result;
        };
        self.heap.mk_type_of(
            self.heap
                .mk_class_type(manager.with_django_base(base.with_django_queryset(queryset))),
        )
    }

    /// Bind a queryset class to the model that receives its manager. Only construction fills
    /// missing model and row arguments. Explicit method returns never pass through this step.
    fn bind_django_queryset_to_model(
        &self,
        queryset: ClassType,
        model: &Type,
    ) -> Option<ClassType> {
        let base = self.django_queryset_base(&queryset)?;
        let [original_model, original_row] = base.targs().as_slice() else {
            return None;
        };
        let original_model = original_model.clone();
        let original_row = original_row.clone();
        let mut queryset_type = self.heap.mk_class_type(queryset);
        queryset_type.subst_mut_fn(&mut |q| {
            if [&original_model, &original_row]
                .iter()
                .any(|arg| matches!(arg, Type::Quantified(arg) if arg == q))
            {
                Some(model.clone())
            } else {
                Some(q.as_gradual_type(self))
            }
        });
        let Type::ClassType(queryset) = queryset_type else {
            unreachable!("substitution preserves the queryset class instance");
        };
        // Derive the base from the substituted arguments, including nested row types.
        let mut base = self
            .django_queryset_base(&queryset)
            .expect("substitution preserves the QuerySet base");
        base.targs_mut().as_mut()[0] = model.clone();
        if original_row == original_model
            || matches!(original_row, Type::Any(_) | Type::Quantified(_))
        {
            base.targs_mut().as_mut()[1] = model.clone();
        }
        Some(queryset.with_django_base(base))
    }

    /// Return the effective QuerySet base, including a construction-time specialization.
    fn django_queryset_base(&self, cls: &ClassType) -> Option<ClassType> {
        if let Some(DjangoSpecialization::EffectiveBase(base)) = cls.django_specialization() {
            Some(base.clone())
        } else {
            self.django_known_base(cls, KnownClass::DjangoQuerySet)
        }
    }

    /// Check manager replacements by nominal type, independently of their attribute names.
    pub(crate) fn is_django_manager_type(&self, ty: &Type) -> bool {
        matches!(ty, Type::ClassType(cls)
            if !matches!(
                cls.django_specialization(),
                Some(DjangoSpecialization::Field { .. } | DjangoSpecialization::Expression { .. })
            ) && self.django_known_base(cls, KnownClass::DjangoBaseManager).is_some())
    }

    /// Whether a Django model's field may replace an inherited manager without the ordinary
    /// override checks.
    pub(crate) fn is_allowed_django_manager_override(
        &self,
        metadata: &ClassMetadata,
        cls_fields: &ClassFields,
        field_name: &Name,
        class_field: &ClassField,
        want_class_field: &ClassField,
    ) -> bool {
        if !(metadata.is_django_model()
            && self.is_django_manager_type(&class_field.ty())
            && self.is_django_manager_type(&want_class_field.ty()))
        {
            return false;
        }
        let parent_is_inferred = want_class_field.has_inferred_attribute_type();
        let parent_is_standard = matches!(want_class_field.ty(), Type::ClassType(cls) if
            is_standard_django_manager(&cls));
        // Inferred interfaces allow replacements; declared standard interfaces only
        // permit implicit rebinding. Other declared interfaces keep ordinary checks.
        parent_is_inferred || (parent_is_standard && !cls_fields.is_field_annotated(field_name))
    }

    /// Return `cls` or its ancestor that is the known Django class, with `cls`'s type arguments
    /// substituted.
    fn django_known_base(&self, cls: &ClassType, known: KnownClass) -> Option<ClassType> {
        iter::once(cls)
            .chain(
                self.get_mro_for_class(cls.class_object())
                    .ancestors(self.stdlib),
            )
            .find(|base| base.is(known))
            .map(|base| base.substitute_with(&cls.substitution(), self))
    }

    /// The queryset whose methods instances of `cls` forward, if any. A model's manager carries it
    /// itself or on its effective base, and other instances find it on their `Manager` base.
    fn django_forwarded_queryset(&self, cls: &ClassType) -> Option<ClassType> {
        match cls.django_specialization() {
            Some(DjangoSpecialization::Queryset(queryset)) => Some(queryset.clone()),
            Some(DjangoSpecialization::EffectiveBase(base)) => base.django_queryset().cloned(),
            Some(
                DjangoSpecialization::DefaultRelatedManager { .. }
                | DjangoSpecialization::Field { .. }
                | DjangoSpecialization::Expression { .. }
                | DjangoSpecialization::Prefetch { .. },
            ) => None,
            None => self
                .django_known_base(cls, KnownClass::DjangoManager)?
                .django_queryset()
                .cloned(),
        }
    }

    /// A model uses its own `Meta`, or the first `Meta` that an abstract ancestor left visible.
    fn django_effective_default_manager_name(&self, model: &Class) -> DjangoDefaultManagerName {
        let local_meta = |class: &Class| {
            self.get_metadata_for_class(class)
                .django_model_metadata()?
                .manager_meta
                .as_ref()
        };
        if let Some(meta) = local_meta(model) {
            return meta.default_manager_name.clone();
        }
        let meta_name = Name::new_static("Meta");
        for ancestor in self.get_mro_for_class(model).ancestors_no_object() {
            let ancestor = ancestor.class_object();
            if let Some(meta) = local_meta(ancestor) {
                match meta.is_abstract {
                    Some(true) => return meta.default_manager_name.clone(),
                    Some(false) => continue,
                    None => return DjangoDefaultManagerName::Unknown,
                }
            } else if !self.get_metadata_for_class(ancestor).is_django_model()
                && !ancestor.is(KnownClass::DjangoModel)
                && self
                    .get_class_fields(ancestor)
                    .is_some_and(|fields| fields.is_field_initialized_on_class(&meta_name))
            {
                // A non-model mixin can shadow an abstract model's `Meta`.
                return DjangoDefaultManagerName::Unknown;
            }
        }
        DjangoDefaultManagerName::Unset
    }

    /// Return the statically known default manager of a model used by a related manager.
    fn django_related_default_manager(&self, cls: &ClassType) -> Option<ClassType> {
        let Type::ClassType(model) = cls.targs().as_slice().first()? else {
            return None;
        };
        if model.is(KnownClass::DjangoModel)
            || !self
                .get_metadata_for_class(model.class_object())
                .is_django_model()
        {
            return None;
        }
        let resolve = |name: &Name| {
            let field = self.get_class_member(model.class_object(), name)?;
            let mut ty = field.ty();
            model
                .targs()
                .substitute_into_member(&mut ty, &self.heap.mk_class_type(model.clone()));
            if self.is_django_manager_type(&ty)
                && let Type::ClassType(manager) = ty
            {
                Some(manager)
            } else {
                None
            }
        };
        match self.django_effective_default_manager_name(model.class_object()) {
            DjangoDefaultManagerName::Literal(name) => return resolve(&name),
            DjangoDefaultManagerName::Unknown => return None,
            DjangoDefaultManagerName::Unset => {}
        }
        let first_manager = |class: &Class| {
            let fields = self.get_class_fields(class)?;
            fields
                .class_body_fields()
                .find(|name| {
                    !fields.is_field_def(name)
                        && name.as_str() != "Meta"
                        && self
                            .get_non_synthesized_field_from_current_class_only(class, name)
                            .is_some_and(|field| self.is_django_manager_type(&field.ty()))
                })
                .cloned()
        };
        if let Some(name) = first_manager(model.class_object()) {
            return resolve(&name);
        }
        let mro = self.get_mro_for_class(model.class_object());
        let mut parents = mro
            .ancestors_no_object()
            .iter()
            .map(ClassType::class_object)
            .take_while(|class| !class.is(KnownClass::DjangoModel))
            .filter(|class| self.get_metadata_for_class(class).is_django_model())
            .peekable();
        // Without a local manager, Django consults the options of the first model parent.
        if let Some(parent) = parents.peek() {
            match self.django_effective_default_manager_name(parent) {
                DjangoDefaultManagerName::Literal(name) => return resolve(&name),
                DjangoDefaultManagerName::Unknown => return None,
                DjangoDefaultManagerName::Unset => {}
            }
        }
        parents.find_map(first_manager).as_ref().and_then(resolve)
    }

    /// Classes beyond `cls`'s own MRO whose methods instances of `cls` forward, for completions.
    pub(crate) fn django_forwarded_classes(&self, cls: &ClassType) -> Vec<Class> {
        let mut classes = Vec::new();
        if matches!(
            cls.django_specialization(),
            Some(DjangoSpecialization::DefaultRelatedManager { .. })
        ) {
            if let Some(default_manager) = self.django_related_default_manager(cls) {
                if !default_manager.is(KnownClass::DjangoManager)
                    && !default_manager.is(KnownClass::DjangoBaseManager)
                {
                    classes.push(*default_manager.class_object());
                }
                if let Some(queryset) = self.django_forwarded_queryset(&default_manager) {
                    classes.push(*queryset.class_object());
                }
            }
        } else if let Some(queryset) = self.django_forwarded_queryset(cls) {
            classes.push(*queryset.class_object());
        }
        classes
    }

    /// Forward members of the target model's default manager and its queryset onto a
    /// `DefaultRelatedManager`-specialized related manager, keeping members defined on the
    /// related manager itself.
    fn get_django_related_manager_attribute(
        &self,
        cls: &ClassType,
        name: &Name,
    ) -> Option<ClassAttribute> {
        if self
            .get_class_member_with_defining_class(cls.class_object(), name)
            .is_some_and(|member| member.defining_class == *cls.class_object())
        {
            return None;
        }
        let default_manager = self.django_related_default_manager(cls)?;
        // At runtime, `RelatedManager` and `ManyRelatedManager` subclass the target model's
        // default manager, so custom methods on the manager itself take precedence over
        // forwarded queryset methods.
        if !default_manager.is(KnownClass::DjangoManager)
            && !default_manager.is(KnownClass::DjangoBaseManager)
            && let Some(member) =
                self.get_class_member_with_defining_class(default_manager.class_object(), name)
            && let Some(manager_base) = self
                .django_known_base(&default_manager, KnownClass::DjangoManager)
                .or_else(|| self.django_known_base(&default_manager, KnownClass::DjangoBaseManager))
            && !self.has_superclass(manager_base.class_object(), &member.defining_class)
        {
            return Some(self.as_instance_attribute(
                name,
                member.value.as_ref(),
                &Instance::of_protocol(&default_manager, self.heap.mk_class_type(cls.clone())),
            ));
        }
        let queryset = self.django_forwarded_queryset(&default_manager)?;
        let base = self
            .django_known_base(cls, KnownClass::DjangoManager)?
            .with_django_queryset(queryset);
        self.get_django_instance_attribute(&base, name)
    }

    /// Find a queryset method on an instance of a class that inherits from a manager class that
    /// `from_queryset` returns. Model assignment records the queryset on the instance itself, but
    /// other instances, such as `self` in the class's methods, find it on their `Manager` base.
    /// `defining_class` defines the class's member named `name`, if any. As on a model's manager,
    /// the queryset supplies only missing members and the `BaseManager` methods that return it.
    pub(crate) fn get_django_inherited_queryset_attribute(
        &self,
        cls: &ClassType,
        name: &Name,
        defining_class: Option<&Class>,
    ) -> Option<ClassAttribute> {
        if cls.has_instance_specialization()
            || defining_class.is_some_and(|cls| !cls.is(KnownClass::DjangoBaseManager))
        {
            return None;
        }
        let base = self.django_known_base(cls, KnownClass::DjangoManager)?;
        self.get_django_instance_attribute(&base, name)
    }

    /// Resolve generated members through the same path as ordinary instance members.
    pub(crate) fn get_django_instance_attribute(
        &self,
        cls: &ClassType,
        name: &Name,
    ) -> Option<ClassAttribute> {
        if name.as_str() == "user"
            && let Some(member) =
                self.get_class_member_with_defining_class(cls.class_object(), name)
            && member.defining_class.is(KnownClass::DjangoHttpRequest)
        {
            let mut attribute =
                self.as_instance_attribute(name, member.value.as_ref(), &Instance::of_class(cls));
            if let ClassAttribute::ReadWrite { read_type, .. } = &mut attribute
                && let Some(user) = self.django_user_model()
                && let Some(Type::ClassDef(anonymous)) = self.try_get_from_export(
                    ModuleName::from_str("django.contrib.auth.models"),
                    Name::new_static("AnonymousUser"),
                )
            {
                *read_type = self.union(self.instantiate(&user), self.instantiate(anonymous));
                return Some(attribute);
            }
        }
        match cls.django_specialization()? {
            DjangoSpecialization::Expression { .. } | DjangoSpecialization::Prefetch { .. } => None,
            DjangoSpecialization::Field {
                get_type,
                set_type,
                override_type,
                ..
            } => {
                if name == &dunder::GET {
                    if let Some(field) = self.get_class_member(cls.class_object(), name) {
                        let mut attr =
                            self.as_instance_attribute(name, &field, &Instance::of_class(cls));
                        if let ClassAttribute::ReadWrite { read_type, .. } = &mut attr {
                            read_type.transform_toplevel_callable_signatures(|signature, _| {
                            if matches!(signature.get_positional_param(1), Some(Type::ClassType(instance))
                                if instance.is(KnownClass::DjangoModel)) {
                                signature.ret = get_type.clone();
                            }
                        });
                        }
                        return Some(attr);
                    }
                    let metadata = FuncMetadata::method(self, cls.class_object(), dunder::GET);
                    let signatures = vec1![
                        (self.heap.mk_none(), self.heap.mk_class_type(cls.clone())),
                        (
                            self.heap.mk_class_type(self.stdlib.object().clone()),
                            get_type.clone(),
                        ),
                    ]
                    .mapped(|(instance_type, ret)| {
                        OverloadType::Function(Function {
                            signature: Callable::list(
                                ParamList::new(vec![
                                    self.class_self_param(cls.class_object(), false),
                                    Param::PosOnly(None, instance_type, Required::Required),
                                    Param::PosOnly(
                                        None,
                                        self.heap.mk_any_explicit(),
                                        Required::Required,
                                    ),
                                ]),
                                ret,
                            ),
                            metadata: metadata.clone(),
                        })
                    });
                    return Some(self.as_instance_attribute(
                        name,
                        &ClassField::new_synthesized(self.heap.mk_overload(Overload {
                            signatures,
                            metadata: Box::new(metadata),
                        })),
                        &Instance::of_class(cls),
                    ));
                }
                if name != &dunder::SET {
                    return None;
                }
                let mut metadata = FuncMetadata::method(self, cls.class_object(), dunder::SET);
                metadata.flags.descriptor_setter = Some(Box::new(DescriptorSetterMetadata {
                    read_type: get_type.clone(),
                    override_type: override_type.clone(),
                }));
                let method = self.heap.mk_function(Function {
                    signature: Callable::list(
                        ParamList::new(vec![
                            self.class_self_param(cls.class_object(), false),
                            Param::PosOnly(None, self.heap.mk_any_explicit(), Required::Required),
                            Param::PosOnly(None, set_type.clone(), Required::Required),
                        ]),
                        self.heap.mk_none(),
                    ),
                    metadata,
                });
                Some(self.as_instance_attribute(
                    name,
                    &ClassField::new_synthesized(method),
                    &Instance::of_class(cls),
                ))
            }
            DjangoSpecialization::Queryset(queryset) => {
                // A manager that no model receives binds its queryset to its own model argument.
                // A model's manager already has a queryset bound to that model.
                let [model] = cls.targs().as_slice() else {
                    return None;
                };
                let queryset = &self.bind_django_queryset_to_model(queryset.clone(), model)?;
                let manager_member =
                    self.get_class_member_with_defining_class(cls.class_object(), name);
                if let Some(member) = &manager_member
                    && member.defining_class.is(KnownClass::DjangoBaseManager)
                {
                    if !matches!(name.as_str(), "all" | "get_queryset") {
                        return None;
                    }
                    let mut attribute =
                        self.as_instance_attribute(name, &member.value, &Instance::of_class(cls));
                    // Bind manager-owned methods before inserting the model's Self type.
                    // Only the return changes; parameters and function metadata remain intact.
                    match &mut attribute {
                        ClassAttribute::ReadWrite { read_type: ty, .. }
                        | ClassAttribute::ReadOnly(ty, _) => {
                            ty.transform_toplevel_callable_signatures(|signature, _| {
                                signature.ret = self.heap.mk_class_type(queryset.clone());
                            });
                        }
                        _ => return None,
                    }
                    return Some(attribute);
                }

                let member =
                    self.get_class_member_with_defining_class(queryset.class_object(), name)?;
                if !member.value.is_ordinary_instance_method() && !member.value.is_staticmethod() {
                    return None;
                }
                if manager_member.is_none() {
                    let policy = self
                        .get_class_fields(&member.defining_class)
                        .and_then(|fields| fields.django_queryset_only(name));
                    let queryset_only = member.defining_class.is(KnownClass::DjangoQuerySet)
                        && matches!(name.as_str(), "delete" | "adelete" | "as_manager");
                    if policy == Some(true)
                        || (policy.is_none() && (name.as_str().starts_with('_') || queryset_only))
                    {
                        return None;
                    }
                }
                self.get_instance_attribute(queryset, name)
                    .map(|found| found.attribute)
            }
            DjangoSpecialization::EffectiveBase(base) => {
                let member = self.get_class_member_with_defining_class(cls.class_object(), name);
                if member.as_ref().is_some_and(|member| {
                    !self.has_superclass(base.class_object(), &member.defining_class)
                }) {
                    return None;
                }
                // The base supplies every member that the subclass does not define itself,
                // including the methods of a queryset that the base carries.
                if let Some(attribute) = self.get_django_instance_attribute(base, name) {
                    return Some(attribute);
                }
                member?;
                let field = self.get_class_member(base.class_object(), name)?;
                Some(self.as_instance_attribute(
                    name,
                    field.as_ref(),
                    &Instance::of_protocol(base, self.heap.mk_class_type(cls.clone())),
                ))
            }
            DjangoSpecialization::DefaultRelatedManager { target_pk_type } => {
                if let Some(attribute) = self.get_django_related_manager_attribute(cls, name) {
                    return Some(attribute);
                }
                let pk_type = target_pk_type?;
                let [target, _] = cls.targs().as_slice() else {
                    return None;
                };
                let member = self.get_class_member(cls.class_object(), name)?;
                let mut attribute =
                    self.as_instance_attribute(name, &member, &Instance::of_class(cls));
                let (ClassAttribute::ReadWrite { read_type: ty, .. }
                | ClassAttribute::ReadOnly(ty, _)) = &mut attribute
                else {
                    return None;
                };
                // The stubs accept a related object by primary key as `_To | int`.
                let int = self.heap.mk_class_type(self.stdlib.int().clone());
                ty.transform_toplevel_callable_signatures(|signature, _| {
                    signature.params.visit_mut(&mut |param_ty| {
                        param_ty.transform_mut(&mut |t| {
                            if let Type::Union(union) = t
                                && union.members.contains(target)
                                && union.members.contains(&int)
                            {
                                let members = union
                                    .members
                                    .iter()
                                    .map(|m| if *m == int { pk_type } else { m }.clone())
                                    .collect();
                                *t = self.unions(members);
                            }
                        })
                    });
                });
                Some(attribute)
            }
        }
    }

    /// Get the ManyRelatedManager class from the django stubs, specialized to the target model.
    /// The manager records that it uses the target model's default manager, and carries the
    /// target's primary key type so that methods accepting related objects by primary key use
    /// that type.
    fn get_manager_type(&self, target_model_type: Type) -> Option<Type> {
        let model_class = self.try_get_from_export(ModuleName::django_models(), MODEL)?;
        let model_instance_type = self.class_def_to_instance_type(model_class);
        let pk_type = match &target_model_type {
            Type::ClassType(target) => self
                .get_pk_field_type(target.class_object())
                .map(|(pk_type, _)| pk_type),
            _ => None,
        };
        let manager = self.specialize_manager_type(
            MANYRELATEDMANAGER,
            vec![target_model_type, model_instance_type],
        )?;
        match manager {
            Type::ClassType(manager) => Some(
                self.heap
                    .mk_class_type(manager.with_django_default_related_manager(pk_type)),
            ),
            manager => Some(manager),
        }
    }

    /// Get the RelatedManager class from the django stubs, specialized to the target model and
    /// marked as using the target model's default manager.
    fn get_related_manager_type(&self, target_model_type: Type) -> Option<Type> {
        match self.specialize_manager_type(RELATED_MANAGER, vec![target_model_type])? {
            Type::ClassType(manager) => Some(
                self.heap
                    .mk_class_type(manager.with_django_default_related_manager(None)),
            ),
            manager => Some(manager),
        }
    }

    fn specialize_manager_type(&self, name: Name, type_args: Vec<Type>) -> Option<Type> {
        let manager_class_type =
            self.try_get_from_export(ModuleName::django_models_fields_related_descriptors(), name)?;
        let Type::ClassDef(manager_class) = manager_class_type else {
            return None;
        };
        Some(self.specialize(
            manager_class,
            type_args,
            TextRange::default(),
            &self.error_swallower(),
        ))
    }

    fn resolve_target(&self, to_expr: &Expr, class: &Class) -> Option<Type> {
        match to_expr {
            // Use expr_infer to resolve the model in the current scope.
            Expr::Name(_) | Expr::Attribute(_) => {
                let model_type = self.expr_infer(to_expr, &self.error_swallower());
                Some(self.class_def_to_instance_type(&model_type))
            }
            Expr::StringLiteral(ExprStringLiteral { value, .. }) => {
                let target = value.to_str();
                if target == "self" {
                    return Some(self.instantiate(class));
                }
                if let Some((app_label, model_name)) = target.rsplit_once('.') {
                    return self
                        .django_model_for_label(app_label, model_name, class.module_name())
                        .map(|model| self.instantiate(&model));
                }
                self.try_get_from_export(class.module_name(), Name::new(target))
                    .map(|model_type| self.class_def_to_instance_type(model_type))
            }
            // we may have to extend this function to handle different kinds of fields in the future
            _ => None,
        }
    }

    fn class_def_to_instance_type(&self, ty: &Type) -> Type {
        if let Type::ClassDef(class) = ty {
            self.instantiate(class)
        } else {
            ty.clone()
        }
    }

    pub(crate) fn is_foreign_key_like_field(&self, field: &Class) -> bool {
        field.is(KnownClass::DjangoForeignKey) || field.is(KnownClass::DjangoOneToOneField)
    }

    pub(crate) fn is_many_to_many_field(&self, field: &Class) -> bool {
        field.is(KnownClass::DjangoManyToManyField)
    }

    pub(crate) fn get_django_enum_synthesized_fields(
        &self,
        cls: &Class,
    ) -> Option<ClassSynthesizedFields> {
        let metadata = self.get_metadata_for_class(cls);
        let enum_metadata = metadata.enum_metadata()?;
        if !enum_metadata.is_django {
            return None;
        }

        let enum_members = self.get_enum_members(cls);

        let mut label_types: Vec<Type> = enum_members
            .iter()
            .filter_map(|lit| {
                if let Lit::Enum(lit_enum) = lit
                    && let Type::Tuple(Tuple::Concrete(elements)) = &lit_enum.ty
                    && elements.len() >= 2
                {
                    Some(elements[elements.len() - 1].clone().promote(self.stdlib))
                } else {
                    None
                }
            })
            .collect();

        if label_types.is_empty() || label_types.len() < enum_members.len() {
            // Members without a custom label type have default label type str.
            label_types.push(self.heap.mk_class_type(self.stdlib.str().clone()));
        }

        // Also include the type of __empty__ field if it exists, since it contributes to label types
        let empty_name = Name::new_static("__empty__");
        let has_empty = if let Some(field) = self.get_class_member(cls, &empty_name) {
            label_types.push(field.ty());
            true
        } else {
            false
        };

        let label_type = self.unions(label_types);

        let base_value_attr = self.get_enum_or_instance_attribute(
            &self.as_class_type_unchecked(cls),
            metadata,
            &VALUE_PROP,
        );
        let base_value_type = base_value_attr
            .and_then(|found| {
                self.resolve_get_class_attr(
                    &VALUE_PROP,
                    found.attribute,
                    TextRange::default(),
                    &self.error_swallower(),
                    None,
                )
                .ok()
            })
            .unwrap_or_else(|| self.heap.mk_any_implicit());

        // if value is optional, make the type optional
        let values_type = if has_empty {
            self.union(base_value_type.clone(), self.heap.mk_none())
        } else {
            base_value_type
        };

        let mut fields = SmallMap::new();

        let field_specs = [
            (
                LABELS,
                self.heap
                    .mk_class_type(self.stdlib.list(label_type.clone())),
            ),
            (LABEL, self.property(cls, LABEL, label_type.clone())),
            (
                VALUES,
                self.heap
                    .mk_class_type(self.stdlib.list(values_type.clone())),
            ),
            (
                CHOICES,
                self.heap.mk_class_type(
                    self.stdlib
                        .list(self.heap.mk_concrete_tuple(vec![values_type, label_type])),
                ),
            ),
        ];

        for (name, ty) in field_specs {
            fields.insert(name, ClassSynthesizedField::new(ty));
        }

        Some(ClassSynthesizedFields::new(fields))
    }

    fn property(&self, cls: &Class, name: Name, ty: Type) -> Type {
        let signature = Callable::list(ParamList::new(vec![self.class_self_param(cls, false)]), ty);
        let mut metadata = FuncMetadata::method(self, cls, name);
        metadata.flags.property_metadata = Some(PropertyMetadata {
            role: PropertyRole::Getter,
            getter: self.heap.mk_any_error(),
            setter: None,
            has_deleter: false,
            descriptor_class: None,
        });
        self.heap.mk_function(Function {
            signature,
            metadata,
        })
    }

    /// Get the primary key field type for a Django model.
    /// Returns a tuple of (pk_type, has_custom_pk) where has_custom_pk indicates
    /// whether the model has a custom primary key field defined.
    fn get_pk_field_type(&self, model: &Class) -> Option<(Type, bool)> {
        let metadata = self.get_metadata_for_class(model);

        if let Some(pk_field_name) = metadata
            .django_model_metadata()
            .and_then(|dm| dm.custom_primary_key_field.as_ref())
        {
            let instance_type = self.heap.mk_class_type(self.as_class_type_unchecked(model));
            let pk_type = self.attr_infer_for_type(
                &instance_type,
                pk_field_name,
                TextRange::default(),
                &self.error_swallower(),
                None,
            );
            // A relational primary key stores the related model's raw key value.
            // Attribute lookup handles cycles between models' primary keys.
            let pk_type = if self
                .get_non_synthesized_class_member(model, pk_field_name)
                .is_some_and(|field| {
                    matches!(field.ty(), Type::ClassType(field)
                        if self.is_foreign_key_like_field(field.class_object()))
                }) {
                self.attr_infer_for_type(
                    &pk_type,
                    &PK,
                    TextRange::default(),
                    &self.error_swallower(),
                    None,
                )
            } else {
                pk_type
            };
            Some((pk_type, true))
        } else {
            // No custom pk, use default AutoField type
            let auto_field_type =
                self.try_get_from_export(ModuleName::django_models_fields(), AUTO_FIELD)?;
            self.get_django_field_types(auto_field_type, model, None, None)
                .map(|(get_type, _)| (get_type, false))
        }
    }

    fn is_django_field_nullable(&self, call_expr: &ExprCall) -> bool {
        has_keyword_true(call_expr, &NULL)
    }

    /// Check if a Django field has `blank=True`.
    fn is_django_field_blank(&self, call_expr: &ExprCall) -> bool {
        has_keyword_true(call_expr, &BLANK)
    }

    /// Check if a Django field is a CharField.
    fn is_char_field(&self, field: &Class) -> bool {
        field.is(KnownClass::DjangoCharField)
    }

    /// Extract a Literal type from CharField choices.
    ///
    /// Only supports inline tuple-of-tuples: choices=(("A", "Label A"), ("B", "Label B"), ...)
    /// Returns None if:
    /// - choices is not found
    /// - format is not the simple inline tuple-of-tuples
    /// - any value is not a string literal
    fn extract_charfield_choices_literal_type(&self, call_expr: &ExprCall) -> Option<Type> {
        let choices_value = find_keyword(call_expr, &CHOICES)?;

        let elements = &choices_value.as_tuple_expr()?.elts;

        let mut choice_literals = Vec::new();
        for element in elements {
            let inner_tuple = element.as_tuple_expr()?;
            let string_lit = inner_tuple.elts.first()?.as_string_literal_expr()?;
            choice_literals.push(Lit::from_string_literal(string_lit)?.to_implicit_type());
        }

        if choice_literals.is_empty() {
            None
        } else {
            Some(self.unions(choice_literals))
        }
    }

    /// Create a get_FOO_display method signature for a field with choices.
    /// The method takes self and returns str.
    fn get_display_method(&self, cls: &Class, method_name: &Name) -> ClassSynthesizedField {
        let params = vec![self.class_self_param(cls, false)];
        let ret = self.heap.mk_class_type(self.stdlib.str().clone());
        ClassSynthesizedField::new(self.synthesized_method(cls, method_name.clone(), params, ret))
    }

    /// Returns the primary key type of the related model.
    fn get_foreign_key_id_type(&self, field_type: &Type) -> Option<Type> {
        let (ty, _) = self.django_field_instance_types(field_type)?;
        let related_cls = ty.as_unions().iter().find_map(|variant| match variant {
            Type::ClassType(cls) => Some(cls.class_object()),
            _ => None,
        })?;
        let (pk_type, _) = self.get_pk_field_type(related_cls)?;
        if ty.as_unions().iter().any(Type::is_none) {
            Some(self.union(pk_type, self.heap.mk_none()))
        } else {
            Some(pk_type)
        }
    }

    pub(crate) fn get_django_model_synthesized_fields(
        &self,
        cls: &Class,
    ) -> Option<ClassSynthesizedFields> {
        let metadata = self.get_metadata_for_class(cls);
        let django_metadata = metadata.django_model_metadata()?;

        let mut fields = SmallMap::new();

        if let Some((pk_type, has_custom_pk)) = self.get_pk_field_type(cls) {
            if !has_custom_pk {
                // No custom pk, so synthesize an id field
                fields.insert(ID, ClassSynthesizedField::new(pk_type.clone()));
            }
            fields.insert(PK, ClassSynthesizedField::new(pk_type));
        }

        // Synthesize `<field_name>_id` fields for ForeignKey and OneToOneField fields.
        // We use field names cached in metadata (detected during binding phase)
        // to avoid triggering type resolution during synthesis, which can cause cycles.
        for field_name in &django_metadata.foreign_key_like_fields {
            let Some(class_field) = self.get_field_from_current_class_only(cls, field_name) else {
                continue;
            };
            let field_type = class_field.ty();
            if let Type::ClassType(field) = &field_type
                && self.is_foreign_key_like_field(field.class_object())
            {
                let fk_id_type = self
                    .get_foreign_key_id_type(&field_type)
                    .unwrap_or_else(|| self.heap.mk_any_implicit());
                let id_field_name = Name::new(format!("{}_id", field_name));
                fields.insert(id_field_name, ClassSynthesizedField::new(fk_id_type));
            }
        }

        // Synthesize `get_<field_name>_display()` methods for fields with choices.
        // Same caching strategy as FK fields above.
        for field_name in &django_metadata.fields_with_choices {
            let method_name = Name::new(format!("get_{}_display", field_name));
            fields.insert(
                method_name.clone(),
                self.get_display_method(cls, &method_name),
            );
        }

        if let Some(reverse_fields) = self.django_reverse_relations(cls) {
            for (name, field) in reverse_fields.fields() {
                fields.insert(name.clone(), field.clone());
            }
        }

        Some(ClassSynthesizedFields::new(fields))
    }

    pub(crate) fn solve_django_reverse_relations(
        &self,
        binding: &BindingDjangoRelations,
        _range: TextRange,
        _errors: &ErrorCollector,
    ) -> DjangoReverseRelationIndex {
        let mut per_class = SmallMap::new();

        for candidate_class in &binding.classes {
            let Some(source_class) = &self.get_idx(candidate_class.class_idx).0 else {
                continue;
            };
            if !self.get_metadata_for_class(source_class).is_django_model() {
                continue;
            }
            let default_related_name = self.django_model_related_name_default(source_class);

            for field_idx in &candidate_class.fields {
                let binding = self.bindings().get(*field_idx);
                let ClassFieldDefinition::AssignedInBody { value, .. } = &binding.definition else {
                    continue;
                };
                let ExprOrBinding::Expr(expr) = value.as_ref() else {
                    continue;
                };
                let Some(call_expr) = expr.as_call_expr() else {
                    continue;
                };

                let Some(relation_kind) = self.django_relation_kind(expr) else {
                    continue;
                };

                let Some(to_expr) = call_expr.arguments.find_argument_value("to", 0) else {
                    continue;
                };
                let Some(target_type) = self.resolve_target(to_expr, source_class) else {
                    continue;
                };
                let target_class = match &target_type {
                    Type::ClassType(cls_type) => cls_type.class_object(),
                    Type::ClassDef(class_def) => class_def,
                    _ => continue,
                };
                if relation_kind == DjangoRelationKind::ManyToMany
                    && self.is_symmetrical_self_m2m(call_expr, source_class, target_class)
                {
                    continue;
                }
                let Some(related_name) = self.django_related_name(
                    call_expr,
                    source_class,
                    relation_kind,
                    &default_related_name,
                ) else {
                    continue;
                };
                let Some(related_type) =
                    self.django_reverse_field_type(relation_kind, source_class)
                else {
                    continue;
                };

                per_class
                    .entry(*target_class)
                    .or_insert_with(SmallMap::new)
                    .insert(related_name, ClassSynthesizedField::new(related_type));
            }
        }

        let mut reverse_relations = SmallMap::new();
        for (class, fields) in per_class.into_iter_hashed() {
            reverse_relations.insert_hashed(class, ClassSynthesizedFields::new(fields));
        }

        DjangoReverseRelationIndex::new(reverse_relations)
    }

    fn django_relation_kind(&self, expr: &Expr) -> Option<DjangoRelationKind> {
        let ty = self.expr_infer(expr, &self.error_swallower());
        let field_class = match &ty {
            Type::ClassType(cls) => cls.class_object(),
            Type::ClassDef(cls) => cls,
            _ => return None,
        };

        if self.is_one_to_one_field(field_class) {
            Some(DjangoRelationKind::OneToOne)
        } else if self.is_many_to_many_field(field_class) {
            Some(DjangoRelationKind::ManyToMany)
        } else if self.is_foreign_key_like_field(field_class) {
            Some(DjangoRelationKind::ForeignKey)
        } else {
            None
        }
    }

    fn django_reverse_field_type(
        &self,
        relation_kind: DjangoRelationKind,
        source_class: &Class,
    ) -> Option<Type> {
        let source_type = self.instantiate(source_class);
        match relation_kind {
            DjangoRelationKind::ForeignKey => self.get_related_manager_type(source_type),
            DjangoRelationKind::OneToOne => Some(source_type),
            DjangoRelationKind::ManyToMany => self.get_manager_type(source_type),
        }
    }

    fn django_model_related_name_default(&self, model: &Class) -> DjangoDefaultRelatedName<'_> {
        let bindings = self.bindings();
        let field_definition = |class, name| {
            let key = KeyClassField(class, Name::new_static(name));
            let idx = bindings.key_to_idx_hashed_opt(Hashed::new(&key))?;
            Some(&bindings.get(idx).definition)
        };
        // Read only the model's own nested Meta and its final class-body bindings.
        // In particular, don't resolve an inherited Meta or solve any field types here.
        let Some(ClassFieldDefinition::NestedClass { definition }) =
            field_definition(model.index(), "Meta")
        else {
            return DjangoDefaultRelatedName::Implicit;
        };
        let Binding::ClassDef(meta_idx, _) = bindings.get(*definition) else {
            return DjangoDefaultRelatedName::Implicit;
        };
        let BindingClass::ClassDef(meta) = bindings.get(*meta_idx) else {
            return DjangoDefaultRelatedName::Implicit;
        };

        let default_name = match field_definition(meta.def_index, "default_related_name") {
            None
            | Some(
                ClassFieldDefinition::DeclaredByAnnotation { .. }
                | ClassFieldDefinition::DefinedInMethod { .. },
            ) => return DjangoDefaultRelatedName::Implicit,
            Some(ClassFieldDefinition::AssignedInBody { value, .. }) => match value.as_ref() {
                ExprOrBinding::Expr(Expr::NoneLiteral(_)) => {
                    return DjangoDefaultRelatedName::Implicit;
                }
                ExprOrBinding::Expr(Expr::StringLiteral(lit)) if lit.value.is_empty() => {
                    return DjangoDefaultRelatedName::Implicit;
                }
                ExprOrBinding::Expr(Expr::StringLiteral(lit)) => lit.value.to_str(),
                _ => return DjangoDefaultRelatedName::Suppressed,
            },
            // A join of differing assignments doesn't retain a definite initializer.
            Some(_) => return DjangoDefaultRelatedName::Suppressed,
        };

        match field_definition(meta.def_index, "abstract") {
            None
            | Some(
                ClassFieldDefinition::DeclaredByAnnotation { .. }
                | ClassFieldDefinition::DefinedInMethod { .. },
            ) => DjangoDefaultRelatedName::Literal(default_name),
            Some(ClassFieldDefinition::AssignedInBody { value, .. }) if matches!(value.as_ref(), ExprOrBinding::Expr(Expr::BooleanLiteral(lit)) if !lit.value) => {
                DjangoDefaultRelatedName::Literal(default_name)
            }
            _ => DjangoDefaultRelatedName::Suppressed,
        }
    }

    fn django_related_name(
        &self,
        call_expr: &ExprCall,
        source_class: &Class,
        relation_kind: DjangoRelationKind,
        default_related_name: &DjangoDefaultRelatedName<'_>,
    ) -> Option<Name> {
        let explicit_keyword = find_keyword(call_expr, &RELATED_NAME);
        match explicit_keyword {
            Some(Expr::StringLiteral(lit)) if !lit.value.is_empty() => {
                return self.format_related_name(lit.value.to_str(), source_class, false);
            }
            None | Some(Expr::NoneLiteral(_) | Expr::StringLiteral(_)) => {}
            _ => return None,
        }
        match default_related_name {
            DjangoDefaultRelatedName::Implicit => {
                Some(self.django_default_related_name(source_class, relation_kind))
            }
            DjangoDefaultRelatedName::Literal(raw) => {
                if explicit_keyword.is_none() {
                    let has_unpacked_kwargs = call_expr
                        .arguments
                        .keywords
                        .iter()
                        .any(|kw| kw.arg.is_none());
                    let has_starred_args = call_expr
                        .arguments
                        .args
                        .iter()
                        .any(|arg| arg.is_starred_expr());
                    let has_positional_related_name = match relation_kind {
                        DjangoRelationKind::ForeignKey => call_expr.arguments.args.len() > 2,
                        DjangoRelationKind::ManyToMany => call_expr.arguments.args.len() > 1,
                        DjangoRelationKind::OneToOne => false,
                    };
                    if has_unpacked_kwargs || has_starred_args || has_positional_related_name {
                        return None;
                    }
                }
                self.format_related_name(raw, source_class, true)
            }
            DjangoDefaultRelatedName::Suppressed => None,
        }
    }

    fn django_default_related_name(
        &self,
        source_class: &Class,
        relation_kind: DjangoRelationKind,
    ) -> Name {
        let mut name = source_class.name(self).as_str().to_lowercase();
        if matches!(
            relation_kind,
            DjangoRelationKind::ForeignKey | DjangoRelationKind::ManyToMany
        ) {
            name.push_str("_set");
        }
        Name::new(name)
    }

    fn format_related_name(
        &self,
        raw: &str,
        source_class: &Class,
        is_default_related_name: bool,
    ) -> Option<Name> {
        if raw.ends_with('+') {
            return None;
        }

        let class_name = source_class.name(self).as_str().to_lowercase();
        let mut substituted = raw.replace("%(class)s", &class_name);
        if is_default_related_name {
            substituted = substituted.replace("%(model_name)s", &class_name);
        } else if substituted.contains("%(app_label)s") {
            let module_name = source_class.module_name();
            let app_label = django_app_label(&module_name)?;
            substituted = substituted.replace("%(app_label)s", &app_label.to_lowercase());
        }

        // Django rejects a related name that is not a valid identifier. This also discards
        // names with unsubstituted placeholders, which are never valid identifiers.
        if !is_python_identifier(&substituted) {
            return None;
        }

        Some(Name::new(substituted))
    }

    fn is_symmetrical_self_m2m(
        &self,
        call_expr: &ExprCall,
        source_class: &Class,
        target_class: &Class,
    ) -> bool {
        if source_class != target_class {
            return false;
        }
        // Suppress the reverse accessor only when symmetry is statically known.
        match find_keyword(call_expr, &SYMMETRICAL) {
            None => true,
            Some(Expr::NoneLiteral(_)) => true,
            Some(Expr::BooleanLiteral(lit)) => lit.value,
            Some(_) => false,
        }
    }
}
