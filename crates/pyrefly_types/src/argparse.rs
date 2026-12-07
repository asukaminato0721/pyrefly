/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! Argument schemas attached to `argparse.ArgumentParser` and `argparse.Namespace` instances.

use pyrefly_derive::TypeEq;
use pyrefly_derive::TypeOrd;
use pyrefly_derive::Visit;
use pyrefly_derive::VisitMut;
use ruff_python_ast::name::Name;

use crate::class::ClassType;
use crate::data_frame::SchemaCompleteness;
use crate::types::Type;

/// Parser-level `argument_default` value configured on an `ArgumentParser`.
#[derive(
    Debug, PartialOrd, Ord, Clone, Eq, PartialEq, Hash, Visit, VisitMut, TypeEq, TypeOrd
)]
pub enum ArgparseDefault {
    None,
    Suppress,
    Type(Type),
}

/// Distinguishes a tracked `ArgumentParser` from the `Namespace` it produces.
#[derive(
    Debug, PartialOrd, Ord, Clone, Eq, PartialEq, Hash, Visit, VisitMut, TypeEq, TypeOrd
)]
pub enum ArgparseKind {
    Parser {
        /// Prefix characters for optional flags (default `"-"`). `None` when dynamic.
        prefix_chars: Option<String>,
        /// Parser-level `argument_default` (default `ArgparseDefault::None`).
        argument_default: ArgparseDefault,
    },
    Namespace,
}

/// A single tracked CLI argument field.
#[derive(
    Debug, PartialOrd, Ord, Clone, Eq, PartialEq, Hash, Visit, VisitMut, TypeEq, TypeOrd
)]
pub struct ArgparseField {
    pub ty: Type,
    /// True when `None` in `ty` came solely from an implicit `default=None`
    /// and can be cleared by a subsequent `set_defaults(field=non_none)`.
    pub has_implicit_none: bool,
}

impl ArgparseField {
    pub fn new(ty: Type, has_implicit_none: bool) -> Self {
        Self {
            ty,
            has_implicit_none,
        }
    }
}

/// An `argparse.ArgumentParser` or `argparse.Namespace` carrying tracked argument fields.
#[derive(
    Debug, PartialOrd, Ord, Clone, Eq, PartialEq, Hash, Visit, VisitMut, TypeEq, TypeOrd
)]
pub struct ArgparseSchema {
    pub underlying: ClassType,
    pub kind: ArgparseKind,
    pub fields: Vec<(Name, ArgparseField)>,
    pub completeness: SchemaCompleteness,
}

impl ArgparseSchema {
    pub fn new_parser(
        underlying: ClassType,
        prefix_chars: Option<String>,
        argument_default: ArgparseDefault,
        fields: Vec<(Name, ArgparseField)>,
        completeness: SchemaCompleteness,
    ) -> Self {
        Self {
            underlying,
            kind: ArgparseKind::Parser {
                prefix_chars,
                argument_default,
            },
            fields,
            completeness,
        }
    }

    pub fn to_type(self) -> Type {
        Type::Argparse(Box::new(self))
    }

    pub fn underlying_type(&self) -> Type {
        Type::ClassType(self.underlying.clone())
    }

    pub fn is_parser(&self) -> bool {
        matches!(self.kind, ArgparseKind::Parser { .. })
    }

    pub fn is_namespace(&self) -> bool {
        matches!(self.kind, ArgparseKind::Namespace)
    }

    pub fn is_complete(&self) -> bool {
        self.completeness == SchemaCompleteness::Complete
    }

    pub fn field(&self, name: &Name) -> Option<&ArgparseField> {
        self.fields
            .iter()
            .find_map(|(n, field)| if n == name { Some(field) } else { None })
    }

    pub fn set_field(&mut self, name: Name, field: ArgparseField) {
        if let Some((_, existing)) = self.fields.iter_mut().find(|(n, _)| *n == name) {
            *existing = field;
        } else {
            self.fields.push((name, field));
        }
    }

    pub fn to_namespace(&self, namespace_cls: ClassType) -> Self {
        Self {
            underlying: namespace_cls,
            kind: ArgparseKind::Namespace,
            fields: self.fields.clone(),
            completeness: self.completeness,
        }
    }

    pub fn as_partial(&self) -> Self {
        Self {
            completeness: SchemaCompleteness::Partial,
            ..self.clone()
        }
    }
}
