/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use pyrefly_derive::TypeEq;
use ruff_python_ast::Expr;
use ruff_python_ast::Stmt;
use ruff_python_ast::name::Name;
use ruff_text_size::TextRange;
use starlark_map::small_map::SmallMap;

use crate::binding::binding::ClassFieldDefinition;
use crate::binding::binding::ExprOrBinding;
use crate::binding::bindings::BindingsBuilder;
use crate::binding::bindings::InitializedInClass;

const PRIMARY_KEY: Name = Name::new_static("primary_key");
const FOREIGN_KEY: Name = Name::new_static("ForeignKey");
const ONE_TO_ONE_FIELD: Name = Name::new_static("OneToOneField");
const MANY_TO_MANY_FIELD: Name = Name::new_static("ManyToManyField");
const CHOICES: Name = Name::new_static("choices");
const ABSTRACT: Name = Name::new_static("abstract");
const APP_LABEL: Name = Name::new_static("app_label");
const DEFAULT_RELATED_NAME: Name = Name::new_static("default_related_name");

/// Read explicit method-copy flags once, before class statements are consumed.
pub(crate) fn collect_django_queryset_only(body: &[Stmt]) -> SmallMap<Name, bool> {
    let mut flags = SmallMap::new();
    for stmt in body {
        if let Stmt::Assign(assign) = stmt
            && let Expr::BooleanLiteral(value) = assign.value.as_ref()
        {
            for target in &assign.targets {
                if let Expr::Attribute(attr) = target
                    && attr.attr.as_str() == "queryset_only"
                    && let Expr::Name(method) = attr.value.as_ref()
                {
                    flags.insert(method.id.clone(), value.value);
                }
            }
        }
    }
    flags
}

/// Value of a string-typed Django `Meta` option (`default_related_name` or `app_label`)
/// extracted from a class body.
#[derive(Clone, Debug, TypeEq, PartialEq, Eq)]
pub(crate) enum DjangoMetaString {
    /// Explicitly unset (`None`, or `""` when empty string is treated as unset).
    None,
    /// Explicitly set to a string literal.
    Literal(String),
    /// Defined with a non-literal value; resolve from the `Meta` class member type.
    Dynamic,
}

/// Django `Meta` options directly defined on a class.
#[derive(Clone, Debug, TypeEq, PartialEq, Eq)]
pub(crate) struct DjangoMetaOptions {
    /// Whether this class directly defines `abstract = True`.
    pub(crate) is_abstract: bool,
    /// The `default_related_name` option directly defined on this class, if any.
    pub(crate) default_related_name: Option<DjangoMetaString>,
    /// The `app_label` option directly defined on this class, if any.
    pub(crate) app_label: Option<DjangoMetaString>,
}

/// Django-specific field information detected during binding phase.
#[derive(Clone, Debug, Default)]
pub(crate) struct DjangoFieldInfo {
    /// The name of the field that has primary_key=True, if any.
    pub(crate) primary_key_field: Option<Name>,
    /// Names of ForeignKey and OneToOneField fields.
    pub(crate) foreign_key_like_fields: Vec<Name>,
    /// Names of fields that may create reverse relationships.
    pub(crate) relation_fields: Vec<Name>,
    /// Names of fields with choices=...
    pub(crate) fields_with_choices: Vec<Name>,
    /// Django `Meta` options (`abstract`, `default_related_name`, `app_label`) defined directly on this class.
    pub(crate) meta_options: Option<Box<DjangoMetaOptions>>,
}

/// Extract a string-valued Django `Meta` option from a class field definition.
/// Bare annotations (`DeclaredByAnnotation`) make no runtime assignment, so they return `None`
/// and do not shadow inherited `Meta` options.
fn extract_django_meta_string(
    definition: &ClassFieldDefinition,
    treat_empty_as_none: bool,
) -> Option<DjangoMetaString> {
    match definition {
        ClassFieldDefinition::AssignedInBody { value, .. } => Some(match value.as_ref() {
            ExprOrBinding::Expr(Expr::StringLiteral(lit)) => {
                if treat_empty_as_none && lit.value.is_empty() {
                    DjangoMetaString::None
                } else {
                    DjangoMetaString::Literal(lit.value.to_str().to_owned())
                }
            }
            ExprOrBinding::Expr(Expr::NoneLiteral(_)) => DjangoMetaString::None,
            _ => DjangoMetaString::Dynamic,
        }),
        ClassFieldDefinition::DefinedWithoutAssign { .. } => Some(DjangoMetaString::Dynamic),
        _ => None,
    }
}

impl<'a> BindingsBuilder<'a> {
    /// Extract Django field information from class body field definitions.
    /// Scans all fields assigned in the class body for Django-specific patterns
    /// (primary_key, ForeignKey, choices, and `Meta` options).
    pub(crate) fn extract_django_fields_from_class_body(
        &self,
        field_definitions: &SmallMap<Name, (ClassFieldDefinition, TextRange, InitializedInClass)>,
    ) -> DjangoFieldInfo {
        let mut primary_key_field = None;
        let mut foreign_key_like_fields = Vec::new();
        let mut relation_fields = Vec::new();
        let mut fields_with_choices = Vec::new();
        let mut meta_is_abstract = false;
        let mut meta_default_related_name = None;
        let mut meta_app_label = None;
        for (name, (definition, _range, _initialized)) in field_definitions.iter() {
            if *name == ABSTRACT
                && let ClassFieldDefinition::AssignedInBody { value, .. } = definition
                && let ExprOrBinding::Expr(Expr::BooleanLiteral(bl)) = value.as_ref()
            {
                meta_is_abstract = bl.value;
            }
            if *name == DEFAULT_RELATED_NAME {
                meta_default_related_name = extract_django_meta_string(definition, true);
            }
            if *name == APP_LABEL {
                meta_app_label = extract_django_meta_string(definition, false);
            }
            if let ClassFieldDefinition::AssignedInBody { value, .. } = definition
                && let ExprOrBinding::Expr(e) = value.as_ref()
                && let Some(call) = e.as_call_expr()
            {
                if let Some(constructor_name) = match &*call.func {
                    Expr::Name(name) => Some(name.id()),
                    Expr::Attribute(attr) => Some(attr.attr.id()),
                    _ => None,
                } {
                    if *constructor_name == FOREIGN_KEY || *constructor_name == ONE_TO_ONE_FIELD {
                        foreign_key_like_fields.push(name.clone());
                        relation_fields.push(name.clone());
                    } else if *constructor_name == MANY_TO_MANY_FIELD {
                        relation_fields.push(name.clone());
                    }
                }

                for keyword in &call.arguments.keywords {
                    let Some(arg_name) = &keyword.arg else {
                        continue;
                    };
                    let arg_name = arg_name.id();
                    if *arg_name == PRIMARY_KEY {
                        // Detect if a field has `primary_key=True` set.
                        if let Expr::BooleanLiteral(bl) = &keyword.value
                            && bl.value
                        {
                            primary_key_field = Some(name.clone());
                        }
                    } else if *arg_name == CHOICES {
                        fields_with_choices.push(name.clone());
                    }
                }
            }
        }
        let meta_options =
            (meta_is_abstract || meta_default_related_name.is_some() || meta_app_label.is_some())
                .then(|| {
                    Box::new(DjangoMetaOptions {
                        is_abstract: meta_is_abstract,
                        default_related_name: meta_default_related_name,
                        app_label: meta_app_label,
                    })
                });
        DjangoFieldInfo {
            primary_key_field,
            foreign_key_like_fields,
            relation_fields,
            fields_with_choices,
            meta_options,
        }
    }
}
