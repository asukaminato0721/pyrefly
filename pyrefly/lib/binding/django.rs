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

use crate::binding::binding::Binding;
use crate::binding::binding::BindingClass;
use crate::binding::binding::ClassFieldDefinition;
use crate::binding::binding::ExprOrBinding;
use crate::binding::binding::KeyClassField;
use crate::binding::bindings::BindingsBuilder;
use crate::binding::bindings::InitializedInClass;

const PRIMARY_KEY: Name = Name::new_static("primary_key");
const COMPOSITE_PRIMARY_KEY: Name = Name::new_static("CompositePrimaryKey");
const FOREIGN_KEY: Name = Name::new_static("ForeignKey");
const ONE_TO_ONE_FIELD: Name = Name::new_static("OneToOneField");
const MANY_TO_MANY_FIELD: Name = Name::new_static("ManyToManyField");
const TO_FIELD: Name = Name::new_static("to_field");
const CHOICES: Name = Name::new_static("choices");
const META: Name = Name::new_static("Meta");
const DEFAULT_MANAGER_NAME: Name = Name::new_static("default_manager_name");
const PROXY: Name = Name::new_static("proxy");
const ORDER_WITH_RESPECT_TO: Name = Name::new_static("order_with_respect_to");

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

#[derive(Clone, Debug, TypeEq, PartialEq, Eq)]
pub(crate) enum DjangoDefaultManagerName {
    Unset,
    Literal(Name),
    Unknown,
}

#[derive(Clone, Debug, TypeEq, PartialEq, Eq)]
pub(crate) struct DjangoManagerMeta {
    pub(crate) default_manager_name: DjangoDefaultManagerName,
    /// Django leaves `Meta` visible to subclasses only when the declaring model is abstract.
    pub(crate) is_abstract: Option<bool>,
    /// Whether `class Meta` sets `proxy = True`.
    pub(crate) is_proxy: bool,
    /// Whether `class Meta` sets a non-None `order_with_respect_to`.
    pub(crate) has_order_with_respect_to: bool,
}

/// Target field specified via `to_field=...` on a `ForeignKey` or `OneToOneField`.
#[derive(Clone, Debug, TypeEq, PartialEq, Eq)]
pub(crate) enum DjangoForeignKeyTargetField {
    Named(Name),
    Dynamic,
}

/// Django-specific field information detected during binding phase.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct DjangoFieldInfo {
    /// The name of the field that has primary_key=True, if any.
    pub(crate) primary_key_field: Option<Name>,
    /// Names of ForeignKey and OneToOneField fields.
    pub(crate) foreign_key_like_fields: Vec<Name>,
    /// Explicit non-None `to_field=...` targets on ForeignKey / OneToOneField fields.
    pub(crate) foreign_key_to_fields: SmallMap<Name, DjangoForeignKeyTargetField>,
    /// Names of fields that may create reverse relationships.
    pub(crate) relation_fields: Vec<Name>,
    /// Names of fields with choices=...
    pub(crate) fields_with_choices: Vec<Name>,
    /// The model's own `Meta` declaration, before Django applies inheritance.
    pub(crate) manager_meta: Option<DjangoManagerMeta>,
}

impl<'a> BindingsBuilder<'a> {
    fn django_manager_meta(&self, definition: &ClassFieldDefinition) -> Option<DjangoManagerMeta> {
        let opaque = DjangoManagerMeta {
            default_manager_name: DjangoDefaultManagerName::Unknown,
            is_abstract: None,
            is_proxy: false,
            has_order_with_respect_to: false,
        };
        let ClassFieldDefinition::NestedClass { definition } = definition else {
            return match definition {
                ClassFieldDefinition::DeclaredByAnnotation { .. }
                | ClassFieldDefinition::DefinedInMethod { .. } => None,
                ClassFieldDefinition::AssignedInBody { value, .. }
                    if matches!(value.as_ref(), ExprOrBinding::Expr(Expr::NoneLiteral(_))) =>
                {
                    None
                }
                _ => Some(opaque),
            };
        };
        let meta = match self.idx_to_binding(*definition) {
            Some(Binding::ClassDef(meta_idx, decorators)) if decorators.is_empty() => {
                self.idx_to_binding(*meta_idx)
            }
            _ => None,
        };
        let Some(BindingClass::ClassDef(meta)) = meta else {
            return Some(opaque);
        };
        let field = |name| {
            let idx = self.promised_idx(&KeyClassField(meta.def_index, name))?;
            Some(&self.idx_to_binding(idx)?.definition)
        };
        // Only declarations on this `Meta` are read. Arbitrary bases of the nested class
        // are outside the static default-manager selection rule.
        let default_manager_name = match field(DEFAULT_MANAGER_NAME) {
            Some(ClassFieldDefinition::AssignedInBody { value, .. }) => match value.as_ref() {
                ExprOrBinding::Expr(Expr::NoneLiteral(_)) => DjangoDefaultManagerName::Unset,
                ExprOrBinding::Expr(Expr::StringLiteral(lit)) if lit.value.is_empty() => {
                    DjangoDefaultManagerName::Unset
                }
                ExprOrBinding::Expr(Expr::StringLiteral(lit)) => {
                    DjangoDefaultManagerName::Literal(Name::new(lit.value.to_str()))
                }
                _ => DjangoDefaultManagerName::Unknown,
            },
            None | Some(ClassFieldDefinition::DeclaredByAnnotation { .. }) => {
                DjangoDefaultManagerName::Unset
            }
            _ => DjangoDefaultManagerName::Unknown,
        };
        let is_abstract = match field(Name::new_static("abstract")) {
            Some(ClassFieldDefinition::AssignedInBody { value, .. }) => match value.as_ref() {
                ExprOrBinding::Expr(Expr::BooleanLiteral(lit)) => Some(lit.value),
                _ => None,
            },
            None | Some(ClassFieldDefinition::DeclaredByAnnotation { .. }) => Some(false),
            _ => None,
        };
        let is_proxy = matches!(
            field(PROXY),
            Some(ClassFieldDefinition::AssignedInBody { value, .. })
                if matches!(value.as_ref(), ExprOrBinding::Expr(Expr::BooleanLiteral(lit)) if lit.value)
        );
        let has_order_with_respect_to = matches!(
            field(ORDER_WITH_RESPECT_TO),
            Some(ClassFieldDefinition::AssignedInBody { value, .. })
                if !matches!(value.as_ref(), ExprOrBinding::Expr(Expr::NoneLiteral(_)))
        );
        Some(DjangoManagerMeta {
            default_manager_name,
            is_abstract,
            is_proxy,
            has_order_with_respect_to,
        })
    }

    /// Extract Django field information from class body field definitions.
    /// Scans all fields assigned in the class body for Django-specific patterns
    /// (primary_key, ForeignKey, choices).
    pub(crate) fn extract_django_fields_from_class_body(
        &self,
        field_definitions: &SmallMap<Name, (ClassFieldDefinition, TextRange, InitializedInClass)>,
    ) -> DjangoFieldInfo {
        let mut primary_key_field = None;
        let mut foreign_key_like_fields = Vec::new();
        let mut foreign_key_to_fields = SmallMap::new();
        let mut relation_fields = Vec::new();
        let mut fields_with_choices = Vec::new();
        for (name, (definition, _range, _initialized)) in field_definitions.iter() {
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
                    } else if *constructor_name == COMPOSITE_PRIMARY_KEY {
                        primary_key_field = Some(name.clone());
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
                    } else if *arg_name == TO_FIELD {
                        match &keyword.value {
                            Expr::NoneLiteral(_) => {}
                            Expr::StringLiteral(lit) => {
                                foreign_key_to_fields.insert(
                                    name.clone(),
                                    DjangoForeignKeyTargetField::Named(Name::new(
                                        lit.value.to_str(),
                                    )),
                                );
                            }
                            _ => {
                                foreign_key_to_fields
                                    .insert(name.clone(), DjangoForeignKeyTargetField::Dynamic);
                            }
                        }
                    }
                }
            }
        }
        DjangoFieldInfo {
            primary_key_field,
            foreign_key_like_fields,
            foreign_key_to_fields,
            relation_fields,
            fields_with_choices,
            manager_meta: field_definitions
                .get(&META)
                .and_then(|(definition, _, _)| self.django_manager_meta(definition)),
        }
    }
}
