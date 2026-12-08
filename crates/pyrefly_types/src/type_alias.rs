/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use std::cmp::Ordering;
use std::fmt;

use dupe::Dupe;
use parse_display::Display;
use pyrefly_derive::TypeEq;
use pyrefly_derive::TypeOrd;
use pyrefly_derive::Visit;
use pyrefly_derive::VisitMut;
use pyrefly_python::module::Module;
use pyrefly_python::module_key::ModuleKey;
use pyrefly_python::module_name::ModuleName;
use pyrefly_python::module_path::ModulePath;
use pyrefly_python::nesting_context::NestingContext;
use pyrefly_python::qname::QName;
use pyrefly_util::display::DisplayWith;
use pyrefly_util::display::commas_iter;
use ruff_python_ast::Identifier;
use ruff_python_ast::name::Name;
use ruff_text_size::TextRange;

use crate::def_path::DefId;
use crate::def_path::DefPath;
use crate::def_path::cmp_defs;
use crate::display::TypeDisplayContext;
use crate::env::TypeEnv;
use crate::identity::IdentityIgnored;
use crate::stdlib::Stdlib;
use crate::type_ord::TypeOrd;
use crate::type_ord::TypeOrdCtx;
use crate::type_output::DisplayOutput;
use crate::type_output::TypeOutput;
use crate::types::TArgs;
use crate::types::TParams;
use crate::types::Type;

/// The style of a type alias declaration.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[derive(Visit, VisitMut, TypeEq, TypeOrd)]
pub enum TypeAliasStyle {
    /// A type alias declared with the `type` keyword
    Scoped,
    /// A type alias declared with a `: TypeAlias` annotation
    LegacyExplicit,
    /// An unannotated assignment that may be either an implicit type alias or an untyped value
    LegacyImplicit,
}

/// A type alias, which may be scoped (PEP 695) or legacy.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[derive(Visit, VisitMut, TypeEq, TypeOrd)]
pub struct TypeAlias {
    pub name: Box<Name>,
    /// The expression type retains runtime alias information for value access.
    ty: Box<Type>,
    pub style: TypeAliasStyle,
    /// The specialized arguments affect display but do not affect the alias's identity.
    pub args: IdentityIgnored<TArgs>,
}

impl TypeAlias {
    pub fn new(name: Name, ty: Type, style: TypeAliasStyle) -> Self {
        Self {
            name: Box::new(name),
            ty: Box::new(ty),
            style,
            args: IdentityIgnored(TArgs::default()),
        }
    }

    /// Gets the type contained within the type alias for use in a value
    /// position - for example, for a function call or attribute access.
    pub fn as_value(&self, stdlib: &Stdlib) -> Type {
        if self.style == TypeAliasStyle::Scoped {
            stdlib.type_alias_type().clone().to_type()
        } else {
            *self.ty.clone()
        }
    }

    /// Gets the type contained within the type alias for use in a type
    /// position - for example, in a variable type annotation. Note that
    /// the caller is still responsible for untyping the type. That is,
    /// `type X = int` is represented as `TypeAlias(X, type[int])`, and
    /// `as_type` returns `type[int]`; the caller must turn it into `int`.
    pub fn as_type(&self) -> Type {
        match self.ty.as_ref() {
            Type::SpecializedClassDef(cls) => Type::type_of(Type::ClassType(cls.clone())),
            Type::LiteralAlias(inner) => Type::type_of((**inner).clone()),
            ty => ty.clone(),
        }
    }

    /// Returns the stored expression type without normalization for annotations.
    pub fn as_type_ref(&self) -> &Type {
        &self.ty
    }

    pub fn as_type_mut(&mut self) -> &mut Type {
        &mut self.ty
    }

    pub(crate) fn fmt_with_type<O: TypeOutput>(
        &self,
        output: &mut O,
        write_type: &impl Fn(&Type, &mut O) -> fmt::Result,
        tparams: Option<&TParams>,
    ) -> fmt::Result {
        match (&self.style, tparams) {
            (TypeAliasStyle::LegacyImplicit, _) => write_type(&self.ty, output),
            (_, None) => {
                output.write_str("TypeAlias[")?;
                output.write_str(self.name.as_str())?;
                output.write_str(", ")?;
                write_type(&self.ty, output)?;
                output.write_str("]")
            }
            (_, Some(tparams)) => {
                output.write_str("TypeAlias[")?;
                output.write_str(self.name.as_str())?;
                output.write_str("[")?;
                output.write_str(&format!(
                    "{}",
                    commas_iter(|| tparams.iter().map(|q| q.name()))
                ))?;
                output.write_str("], ")?;
                write_type(&self.ty, output)?;
                output.write_str("]")
            }
        }
    }

    pub fn error(name: Name, style: TypeAliasStyle) -> Self {
        Self::new(name, Type::any_error(), style)
    }

    pub fn unknown(name: Name) -> Self {
        Self::new(name, Type::any_implicit(), TypeAliasStyle::LegacyImplicit)
    }
}

impl<'e> DisplayWith<dyn TypeEnv + 'e> for TypeAlias {
    fn fmt(&self, f: &mut fmt::Formatter, env: &(dyn TypeEnv + 'e)) -> fmt::Result {
        let ctx = TypeDisplayContext::new(env, &[&self.ty]);
        let mut output = DisplayOutput::new(&ctx, f);
        self.fmt_with_type(&mut output, &|ty, output| output.write_type(ty), None)
    }
}

/// The id of a type alias within its module (see `DefPath`), used to resolve references to
/// recursive type aliases.
#[derive(Debug, Clone, Dupe, Copy, Eq, PartialEq, Hash, PartialOrd, Ord)]
#[derive(Display, Visit, VisitMut, TypeEq, TypeOrd)]
pub struct TypeAliasIndex(DefId);

impl TypeAliasIndex {
    /// The id of the type alias of `path`, if no earlier type alias of its module has the same
    /// hash (see `disambiguate`).
    pub fn new(path: DefPath) -> Self {
        Self(DefId::new(path))
    }

    /// The id of this type alias given which ids the earlier type aliases of its module have taken
    /// (see `DefId::disambiguate`).
    pub fn disambiguate(self, taken: impl Fn(Self) -> bool) -> Self {
        Self(self.0.disambiguate(|id| taken(Self(id))))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[derive(Visit, VisitMut, TypeEq, TypeOrd)]
pub enum TypeAliasData {
    /// A reference to the raw alias body, identified by its module and index.
    /// References survive expansion when recursive (e.g. `X` in `type X = int | list[X]`)
    /// or when retaining a compact boundary in a validated fixed-tuple graph.
    Ref(TypeAliasRef),
    /// The value of a type alias - e.g., for `type X = int | list[X]`, this stores
    /// `type[int | list[X]]`.
    Value(TypeAlias),
}

impl TypeAliasData {
    pub fn name(&self) -> &Name {
        match self {
            Self::Ref(r) => &r.name,
            Self::Value(ta) => &ta.name,
        }
    }
}

/// Binding-time data of a type alias, kept in a row of its module's metadata.
#[derive(Debug, Clone)]
pub struct TypeAliasDef {
    /// The type alias's name, the scopes that enclose it, and its module.
    pub qname: QName,
    /// Which of the definitions with the alias's name in its scope the alias is, in source order,
    /// whatever their kinds. It is part of the alias's path (see `DefPath`).
    pub path_index: u32,
}

impl TypeAliasDef {
    /// The row that a `TypeEnv` returns for a type alias that its module does not have, because
    /// the module was rebuilt without it.
    pub fn placeholder(module: &Module) -> Self {
        Self {
            qname: QName::new(
                Identifier::new(Name::new_static("<placeholder>"), TextRange::default()),
                NestingContext::toplevel(),
                module.dupe(),
            ),
            path_index: 0,
        }
    }
}

/// Type aliases order as classes and functions do: by name, then by module, then by path in the
/// module (see `cmp_defs`). Neither positions nor hashes are compared.
pub(crate) fn cmp_type_aliases(
    env: &dyn TypeEnv,
    x: (ModuleKey, TypeAliasIndex),
    y: (ModuleKey, TypeAliasIndex),
) -> Ordering {
    if x == y {
        return Ordering::Equal;
    }
    let (x_def, y_def) = (env.type_alias_def(x.0, x.1), env.type_alias_def(y.0, y.1));
    cmp_defs(
        (x.0, &x_def.qname, x_def.path_index),
        (y.0, &y_def.qname, y_def.path_index),
    )
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[derive(Visit, VisitMut, TypeEq)]
pub struct TypeAliasRef {
    pub name: Name,
    /// Type arguments that this alias has been specialized with.
    /// For `TypeAliasValue`, we immediately substitute the arguments into the value, but for a
    /// `TypeAliasRef`, we don't have access to the value, so we store the targs in order to do the
    /// substitution when the value is later looked up.
    ///
    /// As an example, suppose we have `type X[K, V] = K | list[X[str, V]]`. When we resolve the
    /// `X` reference on the rhs, we represent it as
    /// `Type::Forall(tparams=[K, V], body=TypeAliasData::Ref(name=X, args=None))`. Then, after we
    /// specialize this `Forall` with `[str, V]`, we end up with
    /// `Type::TypeAlias(TypeAliasData::Ref(name=X, args=[str, V]))`.
    pub args: Option<TArgs>,
    /// A reference retained from a validated acyclic fixed-tuple graph.
    pub compact_tuple: bool,
    pub module_name: ModuleName,
    pub module_path: ModulePath,
    pub index: TypeAliasIndex,
}

/// References to different type aliases order as `cmp_type_aliases` orders the aliases, and
/// references to one alias by their type arguments.
impl TypeOrd for TypeAliasRef {
    fn type_cmp(&self, other: &Self, ctx: &TypeOrdCtx) -> Ordering {
        cmp_type_aliases(
            ctx.env(),
            (self.module_key(), self.index),
            (other.module_key(), other.index),
        )
        .then_with(|| self.args.type_cmp(&other.args, ctx))
        .then_with(|| self.compact_tuple.cmp(&other.compact_tuple))
    }
}

impl TypeAliasRef {
    /// The key of the module that defines the alias.
    pub fn module_key(&self) -> ModuleKey {
        ModuleKey::new(self.module_name, &self.module_path)
    }
}
