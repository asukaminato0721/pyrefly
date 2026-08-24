/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use std::borrow::Cow;
use std::cmp::Ordering;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;

use dupe::Dupe;
use parse_display::Display;
use pyrefly_derive::TypeEq;
use pyrefly_derive::TypeOrd;
use pyrefly_derive::Visit;
use pyrefly_derive::VisitMut;
use pyrefly_python::dunder;
use pyrefly_python::module::Module;
use pyrefly_python::module_key::ModuleKey;
use pyrefly_python::module_name::ModuleName;
use pyrefly_python::module_path::ModulePath;
use pyrefly_python::module_path::ModuleStyle;
use pyrefly_python::nesting_context::NestingContext;
use pyrefly_python::qname::QName;
use pyrefly_util::visit::Visit;
use pyrefly_util::visit::VisitMut;
use ruff_python_ast::Identifier;
use ruff_python_ast::name::Name;
use ruff_text_size::TextRange;

use crate::callable::Callable;
use crate::class::Class;
use crate::class::ClassType;
use crate::def_path::DefId;
use crate::def_path::DefPath;
use crate::def_path::cmp_defs;
use crate::env::TypeEnv;
use crate::equality::TypeEq;
use crate::keywords::DataclassTransformMetadata;
use crate::type_level_dsl::ResolvedTypeShapeDslFunction;
use crate::type_ord::TypeOrd;
use crate::type_ord::TypeOrdCtx;
use crate::types::TParams;
use crate::types::Type;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[derive(Visit, VisitMut, TypeEq, TypeOrd)]
pub struct Function {
    pub signature: Callable,
    pub metadata: FuncMetadata,
}

impl Function {
    /// Preserve a declared classification when rebuilding a substituted function.
    pub(crate) fn initialize_unresolved_imports(&mut self, tparams: Option<&TParams>) {
        if self.metadata.flags.unresolved_imports.is_none() {
            self.metadata.flags.unresolved_imports =
                Some(self.signature.classify_unresolved_imports(tparams));
        }
    }
}

/// Return-only import recovery does not weaken a signature's input contract.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Visit, VisitMut, TypeEq, TypeOrd
)]
pub enum UnresolvedImports {
    Resolved,
    ReturnOnly,
    Inputs,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[derive(Visit, VisitMut, TypeEq, TypeOrd)]
pub struct FuncMetadata {
    pub kind: FunctionKind,
    pub flags: FuncFlags,
}

impl FuncMetadata {
    pub fn synthesized(module: &Module, cls: Option<&Class>, name: Name) -> Self {
        Self {
            kind: FunctionKind::Synthesized(Arc::new(FuncSymbol {
                module: module.dupe(),
                cls: cls.map(Dupe::dupe),
                name,
            })),
            flags: FuncFlags::default(),
        }
    }

    pub fn method(env: &dyn TypeEnv, cls: &Class, name: Name) -> Self {
        Self::synthesized(cls.module(env), Some(cls), name)
    }
}

/// Metadata extracted from a `@deprecated` decorator.
#[derive(
    Clone, Debug, Visit, VisitMut, TypeEq, TypeOrd, PartialEq, Eq, PartialOrd, Ord, Hash
)]
pub struct Deprecation {
    pub(crate) message: Option<String>,
}

impl Deprecation {
    pub fn new(message: Option<String>) -> Self {
        Self { message }
    }

    /// Format deprecation metadata for error reporting.
    pub fn as_error_detail(&self) -> Option<String> {
        match self.message.as_ref().map(|s| s.trim()) {
            Some(msg) if !msg.is_empty() => Some(msg.to_owned()),
            _ => None,
        }
    }
}

#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Visit, VisitMut, TypeEq, TypeOrd
)]
pub enum PropertyRole {
    Getter,
    Setter,
    SetterDecorator,
    DeleterDecorator,
}

/// Shape of a function body.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Visit, VisitMut, TypeEq,
    TypeOrd
)]
pub enum BodyKind {
    /// Body is exactly `raise NotImplementedError(...)`. This is the canonical
    /// "abstract-ish" placeholder; concrete subclasses override it.
    RaiseNotImplementedError,
    /// Body is exactly `return NotImplemented`. This is the dunder-protocol
    /// signal to defer to the other operand and is not an override placeholder.
    ReturnNotImplemented,
    /// Body is exactly `...`. This is the canonical placeholder for an elided
    /// function body in a stub-like context.
    Ellipsis,
    /// Body is `pass` or a docstring.
    Trivial,
    #[default]
    Other,
}

impl BodyKind {
    pub fn is_placeholder_or_trivial(&self) -> bool {
        matches!(
            self,
            Self::RaiseNotImplementedError
                | Self::ReturnNotImplemented
                | Self::Ellipsis
                | Self::Trivial
        )
    }
}

/// Ephemeral struct for computing facts about a function definition.
#[derive(Debug)]
pub struct FuncFacts {
    pub body_kind: BodyKind,
    pub is_in_protocol_class: bool,
    pub is_in_type_checking_block: bool,
    pub is_abstract_method: bool,
    pub is_overload: bool,
}

impl FuncFacts {
    pub fn allows_missing_implementation(&self) -> bool {
        self.is_in_protocol_class || self.is_in_type_checking_block || self.is_abstract_method
    }

    /// Is this function defined in an interface (i.e., .pyi) -like context?
    pub fn is_in_interface_like_context(&self) -> bool {
        self.allows_missing_implementation() || self.is_overload
    }

    pub fn is_stub(&self) -> bool {
        // A `...` body is always interpreted as a stub function.
        // Functions with other trivial bodies are interpreted as stubs in some contexts.
        self.body_kind == BodyKind::Ellipsis
            || (self.is_in_interface_like_context() && self.body_kind == BodyKind::Trivial)
    }
}

#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Visit, VisitMut, TypeEq, TypeOrd
)]
pub struct PropertyMetadata {
    pub role: PropertyRole,
    pub getter: Type,
    pub setter: Option<Type>,
    pub has_deleter: bool,
    /// Retains subclass members without replacing the accessor signatures.
    pub descriptor_class: Option<Box<ClassType>>,
}

impl PropertyMetadata {
    /// Build a PropertyMetadata that stores sanitized (metadata-free) copies of getter/setter.
    pub fn from_components(
        role: PropertyRole,
        getter: &Type,
        setter: Option<&Type>,
        has_deleter: bool,
    ) -> Self {
        Self {
            role,
            getter: getter.without_property_metadata(),
            setter: setter.map(|s| s.without_property_metadata()),
            has_deleter,
            descriptor_class: None,
        }
    }
}

/// A generated descriptor setter that stores values compatible with its read type.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Visit, VisitMut, TypeEq, TypeOrd
)]
pub struct DescriptorSetterMetadata {
    pub read_type: Type,
    /// The assignment contract required of replacements, excluding inferred coercions.
    pub override_type: Type,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[derive(Visit, VisitMut, TypeEq, TypeOrd)]
pub struct FuncFlags {
    /// The storage contract of a generated `__set__` method.
    pub descriptor_setter: Option<Box<DescriptorSetterMetadata>>,
    pub is_overload: bool,
    pub is_staticmethod: bool,
    pub is_classmethod: bool,
    /// Parameter indices whose annotations directly name a type parameter of the defining class.
    /// This is used when a subclass binds that parameter to a shape `Flag`.
    pub shape_flag_constructor_sources: Option<Box<Vec<usize>>>,
    /// A function decorated with `@deprecated`. Boxing keeps callable types small.
    pub deprecation: Option<Box<Deprecation>>,
    /// Metadata for `@property`, `@foo.setter`, and `@foo.deleter`.
    pub property_metadata: Option<PropertyMetadata>,
    /// The object referenced by `__wrapped__`, without changing the wrapper's signature.
    pub wrapped: Option<Box<Type>>,
    /// A function decorated with `functools.cached_property` or equivalent.
    pub is_cached_property: bool,
    pub has_enum_member_decoration: bool,
    pub is_override: bool,
    pub has_final_decoration: bool,
    /// A function decorated with `@abc.abstractmethod`
    pub is_abstract_method: bool,
    /// A function decorated with `@typing.no_type_check` or `@typing_extensions.no_type_check`
    pub has_no_type_check: bool,
    /// Style of the module the function is defined in
    pub module_style: ModuleStyle,
    /// Set when the function was declared with `async def` (NOT when a regular
    /// `def` happens to return a `Coroutine[...]`-typed value). Used to
    /// distinguish async-def placeholders from sync functions explicitly
    /// annotated to return a coroutine, which look identical at the type level
    /// once the async-wrapping into `Coroutine[Any, Any, T]` has happened.
    pub is_async: bool,
    /// Tracks special function body shapes such as placeholder statements
    /// and trivial bodies (see `BodyKind`).
    pub body_kind: BodyKind,
    /// Set when the function's return type has no user-supplied annotation and
    /// was inferred from the body (corresponds to
    /// `ReturnTypeKind::ShouldInferType`). Used to distinguish a return type
    /// the user wrote (e.g. an explicit `-> Never`) from one Pyrefly inferred,
    /// which lets override-consistency logic relax inferred placeholder returns
    /// without overriding what the user explicitly declared.
    pub is_return_inferred: bool,
    /// Whether the function body directly calls `super(...).<this function>(...)`.
    pub calls_super_method: bool,
    /// A function decorated with `typing.dataclass_transform(...)`, turning it into a
    /// `dataclasses.dataclass`-like decorator. Stores the keyword values passed to the
    /// `dataclass_transform` call. See
    /// https://typing.python.org/en/latest/spec/dataclasses.html#specification.
    pub dataclass_transform_metadata: Option<DataclassTransformMetadata>,
    /// A function decorated with `@defines_assert_shape`.
    pub is_assert_shape: bool,
    /// A method directly inside a `Protocol` class.
    pub is_in_protocol_class: bool,
    pub is_in_type_checking_block: bool,
    /// Set when the definition has both `*args` and `**kwargs` and both are typed
    /// `Any` — explicitly, or implicitly because they are unannotated. Per the
    /// typing spec such a signature is equivalent to `...`. Captured at definition
    /// time so that an `Any` introduced later by type-parameter substitution (e.g.
    /// `Proto[Any]` where the params are `*args: T, **kwargs: T`) is not mistaken
    /// for a gradual signature.
    pub has_gradual_variadic_params: bool,
    /// Preserve the defined contract across receiver and argument substitution.
    /// Unclassified signatures use a structural fallback at their construction or call boundary.
    pub unresolved_imports: Option<UnresolvedImports>,
}

impl FuncFlags {
    pub fn facts(&self) -> FuncFacts {
        FuncFacts {
            body_kind: self.body_kind,
            is_in_protocol_class: self.is_in_protocol_class,
            is_in_type_checking_block: self.is_in_type_checking_block,
            is_abstract_method: self.is_abstract_method,
            is_overload: self.is_overload,
        }
    }
}

/// The id of a function definition (`def ..():` statement) within its module (see `DefPath`), used
/// as a reference to data associated with the function.
#[derive(Debug, Clone, Dupe, Copy, Eq, PartialEq, Hash, PartialOrd, Ord)]
#[derive(Display, Visit, VisitMut, TypeEq, TypeOrd)]
pub struct FuncDefIndex(DefId);

impl FuncDefIndex {
    /// The id of the function of `path`, if no earlier function of its module has the same hash
    /// (see `disambiguate`).
    pub fn new(path: DefPath) -> Self {
        Self(DefId::new(path))
    }

    /// The id of this function given which ids the earlier functions of its module have taken (see
    /// `DefId::disambiguate`).
    pub fn disambiguate(self, taken: impl Fn(Self) -> bool) -> Self {
        Self(self.0.disambiguate(|id| taken(Self(id))))
    }
}

/// The identity of a source-backed function definition: the module that defines it and the id of
/// its definition there (see `FuncDefIndex`). The definition data lives in a row of the module's
/// metadata, which a `TypeEnv` reads (`FuncDefId::def`). Equality, hashing and `Ord` go by
/// identity: the module, then the id.
#[derive(Debug, Clone, Copy, Dupe, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FuncDefId {
    module: ModuleKey,
    def_index: FuncDefIndex,
}

/// A function's definition data is not part of its identity: its kind, name and enclosing scopes
/// are part of its id, and nothing in a type depends on its position.
impl TypeEq for FuncDefId {}

/// Functions are ordered as classes are, by what identifies them: their name, then their module,
/// then their path in the module (see `cmp_defs`), so a recheck orders a union as a fresh check
/// does. Neither positions nor hashes are compared.
impl TypeOrd for FuncDefId {
    fn type_cmp(&self, other: &Self, ctx: &TypeOrdCtx) -> Ordering {
        if self == other {
            return Ordering::Equal;
        }
        let (x, y) = (self.def(ctx.env()), other.def(ctx.env()));
        cmp_defs(
            (self.module, &x.qname, x.path_index),
            (other.module, &y.qname, y.path_index),
        )
    }
}

impl VisitMut<Type> for FuncDefId {
    fn recurse_mut(&mut self, _: &mut dyn FnMut(&mut Type)) {}
}
impl Visit<Type> for FuncDefId {
    fn recurse<'a>(&'a self, _: &mut dyn FnMut(&'a Type)) {}
}

/// FuncDefId contains no Type fields, so visiting through Arc is a no-op.
impl VisitMut<Type> for Arc<FuncDefId> {
    fn recurse_mut(&mut self, _: &mut dyn FnMut(&mut Type)) {}
}
impl Visit<Type> for Arc<FuncDefId> {
    fn recurse<'a>(&'a self, _: &mut dyn FnMut(&'a Type)) {}
}

impl FuncDefId {
    /// The function with id `def_index` in the module `module`.
    pub fn new(module: ModuleKey, def_index: FuncDefIndex) -> Self {
        Self { module, def_index }
    }

    pub fn module_key(&self) -> ModuleKey {
        self.module
    }

    pub fn module_name(&self) -> ModuleName {
        self.module.name()
    }

    pub fn def_index(&self) -> FuncDefIndex {
        self.def_index
    }

    pub fn def<'a, E: TypeEnv + ?Sized>(&'a self, env: &'a E) -> &'a FuncDef {
        env.func_def(self)
    }

    pub fn name<'a, E: TypeEnv + ?Sized>(&'a self, env: &'a E) -> &'a Name {
        self.def(env).qname.id()
    }

    /// Whether this is the function `name` defined at the top level of the module `module`. The
    /// module is on the id, and the rest is in the function's row, so only a function of `module`
    /// reads its row.
    pub fn has_toplevel_qname<E: TypeEnv + ?Sized>(
        &self,
        env: &E,
        module: &str,
        name: &str,
    ) -> bool {
        if self.module_name().as_str() != module {
            return false;
        }
        let qname = &self.def(env).qname;
        qname.parent().is_toplevel() && qname.id().as_str() == name
    }
}

/// Binding-time data of a function definition, kept in a row of its module's metadata.
#[derive(Debug, Clone)]
pub struct FuncDef {
    /// The function's name, the scopes that enclose it, and its module.
    pub qname: QName,
    /// The class whose body defines the function, if any.
    pub cls: Option<Class>,
    /// Which of the definitions with the function's name in its scope the function is, in source
    /// order, whatever their kinds. It is part of the function's path (see `DefPath`).
    pub path_index: u32,
}

impl FuncDef {
    /// The row that a `TypeEnv` returns for a function that its module does not have, because the
    /// module was rebuilt without it.
    pub fn placeholder(module: &Module) -> Self {
        Self {
            qname: QName::new(
                Identifier::new(Name::new_static("<placeholder>"), TextRange::default()),
                NestingContext::toplevel(),
                module.dupe(),
            ),
            cls: None,
            path_index: 0,
        }
    }
}

/// A function identified nominally by its module, class, and name.
#[derive(Debug, Clone)]
pub struct FuncSymbol {
    pub module: Module,
    pub cls: Option<Class>,
    pub name: Name,
}

impl PartialEq for FuncSymbol {
    fn eq(&self, other: &Self) -> bool {
        self.key().eq(&other.key())
    }
}

impl Eq for FuncSymbol {}
impl TypeEq for FuncSymbol {}

/// Like `Ord`, but compares the class with `TypeOrd`.
impl TypeOrd for FuncSymbol {
    fn type_cmp(&self, other: &Self, ctx: &TypeOrdCtx) -> Ordering {
        self.module
            .name()
            .cmp(&other.module.name())
            .then_with(|| {
                self.module
                    .path()
                    .to_key_eq()
                    .cmp(&other.module.path().to_key_eq())
            })
            .then_with(|| self.cls.type_cmp(&other.cls, ctx))
            .then_with(|| self.name.cmp(&other.name))
    }
}

impl Ord for FuncSymbol {
    fn cmp(&self, other: &Self) -> Ordering {
        self.key().cmp(&other.key())
    }
}

impl PartialOrd for FuncSymbol {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Hash for FuncSymbol {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key().hash(state)
    }
}

impl VisitMut<Type> for FuncSymbol {
    fn recurse_mut(&mut self, _: &mut dyn FnMut(&mut Type)) {}
}

impl Visit<Type> for FuncSymbol {
    fn recurse<'a>(&'a self, _: &mut dyn FnMut(&'a Type)) {}
}

/// FuncSymbol contains no Type fields, so visiting through Arc is a no-op.
impl VisitMut<Type> for Arc<FuncSymbol> {
    fn recurse_mut(&mut self, _: &mut dyn FnMut(&mut Type)) {}
}

impl Visit<Type> for Arc<FuncSymbol> {
    fn recurse<'a>(&'a self, _: &mut dyn FnMut(&'a Type)) {}
}

impl FuncSymbol {
    fn key(&self) -> (ModuleName, ModulePath, Option<Class>, &Name) {
        (
            self.module.name(),
            self.module.path().to_key_eq(),
            self.cls,
            &self.name,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[derive(Visit, VisitMut, TypeEq, TypeOrd)]
pub enum FunctionKind {
    IsInstance,
    IsSubclass,
    Callable,
    /// The builtin `len`. Special-cased so that when the argument's `__len__`
    /// returns a subtype of `int` (e.g. a shaped array's `Int[N]`), `len(x)`
    /// yields that type instead of typeshed's plain `int`.
    Len,
    Dataclass,
    DataclassField,
    DataclassReplace,
    CopyReplace,
    DataclassAsdict,
    /// `attr.fields(C)` / `attrs.fields(C)`.
    AttrsFields,
    /// `attr.fields_dict(C)` / `attrs.fields_dict(C)`.
    AttrsFieldsDict,
    /// `attr.evolve` / `attrs.evolve`: validated like `dataclasses.replace`.
    AttrsEvolve,
    /// `attr.assoc` / `attrs.assoc`: validated against attribute names, including `init=False`.
    AttrsAssoc,
    /// `typing.dataclass_transform`. Note that this is `dataclass_transform` itself, *not* the
    /// decorator created by a `dataclass_transform(...)` call. See
    /// https://typing.python.org/en/latest/spec/dataclasses.html#specification.
    DataclassTransform,
    ClassMethod,
    Overload,
    Override,
    Cast,
    AssertType,
    AssertShape,
    RevealType,
    InspectUnwrap,
    FunctoolsWraps,
    FunctoolsUpdateWrapper,
    StructPack,
    StructPackInto,
    StructUnpack,
    StructUnpackFrom,
    StructIterUnpack,
    Final,
    RuntimeCheckable,
    Synthesized(Arc<FuncSymbol>),
    Def(Arc<FuncDefId>),
    /// An anonymous Python function. Like a `def`, it is a descriptor.
    Lambda(ModuleName),
    AbstractMethod,
    /// A function decorated with `typing.no_type_check` or `typing_extensions.no_type_check`.
    NoTypeCheck,
    /// Instance of a protocol with a `__call__` method. The function has the `__call__` signature.
    CallbackProtocol(Box<ClassType>),
    /// The `register` method of a `functools.singledispatch` dispatcher, tagged with the fallback's
    /// first-parameter type so the registered dispatch type can be validated against it.
    SingleDispatchRegister(Box<Type>),
    TotalOrdering,
    DisjointBase,
    /// `numba.jit()`
    NumbaJit,
    /// `numba.njit()`
    NumbaNjit,
    /// A user-defined type-level shape DSL function.
    ///
    /// The first field preserves ordinary function identity for generic type-system machinery.
    /// The resolved program repeats that root identity and owns every resolved function definition
    /// used during evaluation, so changes anywhere in the shape-specific program affect
    /// incremental equality.
    TypeShapeDsl(Arc<FuncDefId>, Arc<ResolvedTypeShapeDslFunction>),
    /// The `shape_extensions.defines_assert_shape` decorator function itself.
    DefinesAssertShape,
    /// `sqlalchemy.orm.mapped_column()`.
    SqlAlchemyMappedColumn(Arc<FuncDefId>),
}

impl FunctionKind {
    /// Return the nominal symbol carried by this function kind, if any.
    pub fn to_func_symbol<E: TypeEnv + ?Sized>(&self, env: &E) -> Option<FuncSymbol> {
        match self {
            Self::Def(func_id)
            | Self::SqlAlchemyMappedColumn(func_id)
            | Self::TypeShapeDsl(func_id, ..) => {
                let def = func_id.def(env);
                Some(FuncSymbol {
                    module: def.qname.module().dupe(),
                    cls: def.cls,
                    name: def.qname.id().clone(),
                })
            }
            Self::Synthesized(symbol) => Some((**symbol).clone()),
            _ => None,
        }
    }

    /// Return the source definition carried by this function kind, if any.
    pub fn as_func_def_id(&self) -> Option<&FuncDefId> {
        match self {
            Self::Def(id) | Self::SqlAlchemyMappedColumn(id) | Self::TypeShapeDsl(id, ..) => {
                Some(id)
            }
            _ => None,
        }
    }

    /// Return the source definition Arc carried by this function kind, if any.
    pub fn func_def_id_arc(&self) -> Option<Arc<FuncDefId>> {
        match self {
            Self::Def(id) | Self::SqlAlchemyMappedColumn(id) | Self::TypeShapeDsl(id, ..) => {
                Some(id.clone())
            }
            _ => None,
        }
    }

    /// The kind of the function `id`, whose definition data is `def`.
    pub fn from_definition(id: Arc<FuncDefId>, def: &FuncDef) -> Self {
        let qname = &def.qname;
        if !qname.parent().is_toplevel() {
            return Self::Def(id);
        }
        match (qname.module_name().as_str(), qname.id().as_str()) {
            ("builtins", "isinstance") => Self::IsInstance,
            ("builtins", "issubclass") => Self::IsSubclass,
            ("builtins", "callable") => Self::Callable,
            ("builtins", "len") => Self::Len,
            ("builtins", "classmethod") => Self::ClassMethod,
            ("dataclasses", "dataclass") => Self::Dataclass,
            ("dataclasses", "field") => Self::DataclassField,
            ("dataclasses", "replace") => Self::DataclassReplace,
            ("copy", "replace") => Self::CopyReplace,
            ("dataclasses", "asdict") => Self::DataclassAsdict,
            ("attr" | "attrs", "fields") => Self::AttrsFields,
            ("attr" | "attrs", "fields_dict") => Self::AttrsFieldsDict,
            ("attr" | "attrs", "evolve") => Self::AttrsEvolve,
            ("attr" | "attrs", "assoc") => Self::AttrsAssoc,
            ("typing" | "typing_extensions", "overload") => Self::Overload,
            ("typing" | "typing_extensions", "override") => Self::Override,
            ("typing" | "typing_extensions", "cast") => Self::Cast,
            ("typing" | "typing_extensions", "assert_type") => Self::AssertType,
            ("shape_extensions", "assert_shape") => Self::AssertShape,
            ("typing" | "typing_extensions", "reveal_type") => Self::RevealType,
            ("inspect", "unwrap") => Self::InspectUnwrap,
            ("functools", "wraps") => Self::FunctoolsWraps,
            ("functools", "update_wrapper") => Self::FunctoolsUpdateWrapper,
            ("_struct", "pack") => Self::StructPack,
            ("_struct", "pack_into") => Self::StructPackInto,
            ("_struct", "unpack") => Self::StructUnpack,
            ("_struct", "unpack_from") => Self::StructUnpackFrom,
            ("_struct", "iter_unpack") => Self::StructIterUnpack,
            ("typing" | "typing_extensions", "final") => Self::Final,
            ("typing" | "typing_extensions", "runtime_checkable") => Self::RuntimeCheckable,
            ("typing" | "typing_extensions", "dataclass_transform") => Self::DataclassTransform,
            ("abc", "abstractmethod") => Self::AbstractMethod,
            ("typing" | "typing_extensions", "no_type_check") => Self::NoTypeCheck,
            ("functools", "total_ordering") => Self::TotalOrdering,
            ("typing" | "typing_extensions", "disjoint_base") => Self::DisjointBase,
            ("numba.core.decorators", "jit") => Self::NumbaJit,
            ("numba.core.decorators", "njit") => Self::NumbaNjit,
            ("shape_extensions", "defines_assert_shape") => Self::DefinesAssertShape,
            ("sqlalchemy.orm" | "sqlalchemy.orm._orm_constructors", "mapped_column") => {
                Self::SqlAlchemyMappedColumn(id)
            }
            _ => Self::Def(id),
        }
    }

    pub fn module_name(&self) -> ModuleName {
        match self {
            Self::IsInstance => ModuleName::builtins(),
            Self::IsSubclass => ModuleName::builtins(),
            Self::Callable => ModuleName::builtins(),
            Self::Len => ModuleName::builtins(),
            Self::ClassMethod => ModuleName::builtins(),
            Self::Dataclass => ModuleName::dataclasses(),
            Self::DataclassField => ModuleName::dataclasses(),
            Self::DataclassReplace => ModuleName::dataclasses(),
            Self::CopyReplace => ModuleName::from_str("copy"),
            Self::DataclassAsdict => ModuleName::dataclasses(),
            Self::AttrsFields => ModuleName::attr(),
            Self::AttrsFieldsDict => ModuleName::attr(),
            Self::AttrsEvolve => ModuleName::attr(),
            Self::AttrsAssoc => ModuleName::attr(),
            Self::DataclassTransform => ModuleName::typing(),
            Self::Final => ModuleName::typing(),
            Self::Overload => ModuleName::typing(),
            Self::Override => ModuleName::typing(),
            Self::Cast => ModuleName::typing(),
            Self::AssertType => ModuleName::typing(),
            Self::AssertShape => ModuleName::from_str("shape_extensions"),
            Self::RevealType => ModuleName::typing(),
            Self::InspectUnwrap => ModuleName::from_str("inspect"),
            Self::FunctoolsWraps => ModuleName::functools(),
            Self::FunctoolsUpdateWrapper => ModuleName::functools(),
            Self::StructPack
            | Self::StructPackInto
            | Self::StructUnpack
            | Self::StructUnpackFrom
            | Self::StructIterUnpack => ModuleName::from_str("_struct"),
            Self::RuntimeCheckable => ModuleName::typing(),
            Self::CallbackProtocol(cls) => cls.class_object().module_name(),
            Self::SingleDispatchRegister(_) => ModuleName::functools(),
            Self::AbstractMethod => ModuleName::abc(),
            Self::NoTypeCheck => ModuleName::typing(),
            Self::TotalOrdering => ModuleName::functools(),
            Self::DisjointBase => ModuleName::typing(),
            Self::NumbaJit => ModuleName::from_str("numba"),
            Self::NumbaNjit => ModuleName::from_str("numba"),
            Self::Synthesized(id) => id.module.name(),
            Self::Def(func_id) => func_id.module_name(),
            Self::Lambda(module) => *module,
            Self::TypeShapeDsl(id, _) => id.module_name(),
            Self::DefinesAssertShape => ModuleName::from_str("shape_extensions"),
            Self::SqlAlchemyMappedColumn(id) => id.module_name(),
        }
    }

    pub fn function_name<'a, E: TypeEnv + ?Sized>(&'a self, env: &'a E) -> Cow<'a, Name> {
        match self {
            Self::IsInstance => Cow::Owned(Name::new_static("isinstance")),
            Self::IsSubclass => Cow::Owned(Name::new_static("issubclass")),
            Self::Callable => Cow::Owned(Name::new_static("callable")),
            Self::Len => Cow::Owned(Name::new_static("len")),
            Self::ClassMethod => Cow::Owned(Name::new_static("classmethod")),
            Self::Dataclass => Cow::Owned(Name::new_static("dataclass")),
            Self::DataclassField => Cow::Owned(Name::new_static("field")),
            Self::DataclassReplace => Cow::Owned(Name::new_static("replace")),
            Self::CopyReplace => Cow::Owned(Name::new_static("replace")),
            Self::DataclassAsdict => Cow::Owned(Name::new_static("asdict")),
            Self::AttrsFields => Cow::Owned(Name::new_static("fields")),
            Self::AttrsFieldsDict => Cow::Owned(Name::new_static("fields_dict")),
            Self::AttrsEvolve => Cow::Owned(Name::new_static("evolve")),
            Self::AttrsAssoc => Cow::Owned(Name::new_static("assoc")),
            Self::DataclassTransform => Cow::Owned(Name::new_static("dataclass_transform")),
            Self::Final => Cow::Owned(Name::new_static("final")),
            Self::Overload => Cow::Owned(Name::new_static("overload")),
            Self::Override => Cow::Owned(Name::new_static("override")),
            Self::Cast => Cow::Owned(Name::new_static("cast")),
            Self::AssertType => Cow::Owned(Name::new_static("assert_type")),
            Self::AssertShape => Cow::Owned(Name::new_static("assert_shape")),
            Self::RevealType => Cow::Owned(Name::new_static("reveal_type")),
            Self::InspectUnwrap => Cow::Owned(Name::new_static("unwrap")),
            Self::FunctoolsWraps => Cow::Owned(Name::new_static("wraps")),
            Self::FunctoolsUpdateWrapper => Cow::Owned(Name::new_static("update_wrapper")),
            Self::StructPack => Cow::Owned(Name::new_static("pack")),
            Self::StructPackInto => Cow::Owned(Name::new_static("pack_into")),
            Self::StructUnpack => Cow::Owned(Name::new_static("unpack")),
            Self::StructUnpackFrom => Cow::Owned(Name::new_static("unpack_from")),
            Self::StructIterUnpack => Cow::Owned(Name::new_static("iter_unpack")),
            Self::RuntimeCheckable => Cow::Owned(Name::new_static("runtime_checkable")),
            Self::CallbackProtocol(_) => Cow::Owned(dunder::CALL),
            Self::SingleDispatchRegister(_) => Cow::Owned(Name::new_static("register")),
            Self::AbstractMethod => Cow::Owned(Name::new_static("abstractmethod")),
            Self::NoTypeCheck => Cow::Owned(Name::new_static("no_type_check")),
            Self::TotalOrdering => Cow::Owned(Name::new_static("total_ordering")),
            Self::DisjointBase => Cow::Owned(Name::new_static("disjoint_base")),
            Self::NumbaJit => Cow::Owned(Name::new_static("jit")),
            Self::NumbaNjit => Cow::Owned(Name::new_static("njit")),
            Self::Synthesized(id) => Cow::Borrowed(&id.name),
            Self::Def(func_id) => Cow::Borrowed(func_id.name(env)),
            Self::Lambda(_) => Cow::Owned(Name::new_static("<lambda>")),
            Self::TypeShapeDsl(id, _) => Cow::Borrowed(id.name(env)),
            Self::DefinesAssertShape => Cow::Owned(Name::new_static("defines_assert_shape")),
            Self::SqlAlchemyMappedColumn(id) => Cow::Borrowed(id.name(env)),
        }
    }

    pub fn class<E: TypeEnv + ?Sized>(&self, env: &E) -> Option<Class> {
        match self {
            Self::IsInstance => None,
            Self::IsSubclass => None,
            Self::Callable => None,
            Self::Len => None,
            Self::ClassMethod => None,
            Self::Dataclass => None,
            Self::DataclassField => None,
            Self::DataclassReplace => None,
            Self::CopyReplace => None,
            Self::DataclassAsdict => None,
            Self::AttrsFields => None,
            Self::AttrsFieldsDict => None,
            Self::AttrsEvolve => None,
            Self::AttrsAssoc => None,
            Self::DataclassTransform => None,
            Self::Final => None,
            Self::Overload => None,
            Self::Override => None,
            Self::Cast => None,
            Self::AssertType => None,
            Self::AssertShape => None,
            Self::RevealType => None,
            Self::InspectUnwrap => None,
            Self::FunctoolsWraps => None,
            Self::FunctoolsUpdateWrapper => None,
            Self::StructPack
            | Self::StructPackInto
            | Self::StructUnpack
            | Self::StructUnpackFrom
            | Self::StructIterUnpack => None,
            Self::RuntimeCheckable => None,
            Self::NumbaJit => None,
            Self::NumbaNjit => None,
            Self::Synthesized(id) => id.cls,
            Self::CallbackProtocol(cls) => Some(cls.class_object().dupe()),
            Self::SingleDispatchRegister(_) => None,
            Self::AbstractMethod => None,
            Self::NoTypeCheck => None,
            Self::TotalOrdering => None,
            Self::DisjointBase => None,
            Self::Def(func_id) => func_id.def(env).cls,
            Self::Lambda(_) => None,
            Self::TypeShapeDsl(id, _) => id.def(env).cls,
            Self::DefinesAssertShape => None,
            Self::SqlAlchemyMappedColumn(id) => id.def(env).cls,
        }
    }

    pub(crate) fn outer_funcs<E: TypeEnv + ?Sized>(&self, env: &E) -> Option<Name> {
        let qname = &self.as_func_def_id()?.def(env).qname;
        qname.parent().ancestor_function_path(qname.module())
    }

    pub fn format(&self, env: &dyn TypeEnv, current_module: ModuleName) -> String {
        let func_module = self.module_name();
        let module_prefix = if func_module.as_str().is_empty()
            || func_module == current_module
            || func_module == ModuleName::builtins()
        {
            "".to_owned()
        } else {
            format!("{}.", func_module)
        };
        let class_prefix = match &self.class(env) {
            Some(cls) => {
                format!("{}.", cls.name(env))
            }
            None => "".to_owned(),
        };
        format!(
            "{module_prefix}{class_prefix}{}",
            self.function_name(env).as_ref()
        )
    }

    /// Does this decorator require special-casing to be signature-preserving?
    pub fn is_signature_preserving_decorator(&self) -> bool {
        match self {
            Self::NumbaJit | Self::NumbaNjit | Self::SingleDispatchRegister(_) => true,
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;
    use std::path::PathBuf;
    use std::sync::Arc;

    use dupe::Dupe;
    use pyrefly_python::module::Module;
    use pyrefly_python::module_name::ModuleName;
    use pyrefly_python::module_path::ModulePath;
    use pyrefly_python::nesting_context::NestingContext;
    use pyrefly_python::qname::QName;
    use pyrefly_python::short_identifier::ShortIdentifier;
    use ruff_python_ast::Identifier;
    use ruff_text_size::TextRange;
    use ruff_text_size::TextSize;

    use crate::function::FunctionKind;
    use crate::test_type_env::TestTypeEnv;
    use crate::type_ord::TypeOrd;
    use crate::type_ord::TypeOrdCtx;

    fn identifier(source: &str, name: &str) -> Identifier {
        let start = source
            .find(name)
            .unwrap_or_else(|| panic!("`{name}` should occur in test source"));
        Identifier::new(
            name,
            TextRange::at(
                TextSize::new(start as u32),
                TextSize::new(name.len() as u32),
            ),
        )
    }

    #[test]
    fn func_def_id_preserves_complete_nesting_without_changing_format() {
        let env = TestTypeEnv::new();
        let source = "Outer factory Inner target";
        let module = Module::new(
            ModuleName::from_str("test_module"),
            ModulePath::memory(PathBuf::from("test_module.py")),
            Arc::new(source.to_owned()),
        );
        let parent = NestingContext::class(
            ShortIdentifier::new(&identifier(source, "Inner")),
            0,
            NestingContext::function(
                ShortIdentifier::new(&identifier(source, "factory")),
                0,
                NestingContext::class(
                    ShortIdentifier::new(&identifier(source, "Outer")),
                    0,
                    NestingContext::toplevel(),
                ),
            ),
        );
        let id = env.define_function(
            QName::new(identifier(source, "target"), parent, module.dupe()),
            None,
        );

        assert_eq!(
            id.def(&env).qname.name_relative_to_module(),
            "Outer.factory.Inner.target"
        );
        assert_eq!(
            FunctionKind::Def(Arc::new(id)).format(&env, module.name()),
            "target"
        );
    }

    #[test]
    fn mapped_column_definition_identity() {
        let env = TestTypeEnv::new();
        for name in ["sqlalchemy.orm", "sqlalchemy.orm._orm_constructors"] {
            let source = "mapped_column";
            let module = Module::new(
                ModuleName::from_str(name),
                ModulePath::memory(PathBuf::from(format!("{name}.py"))),
                Arc::new(source.to_owned()),
            );
            let id = env.define_function(
                QName::new(
                    identifier(source, "mapped_column"),
                    NestingContext::toplevel(),
                    module.dupe(),
                ),
                None,
            );
            let kind = FunctionKind::from_definition(Arc::new(id), id.def(&env));
            assert_eq!(kind.as_func_def_id(), Some(&id));
            let symbol = kind
                .to_func_symbol(&env)
                .expect("mapped_column is a function");
            assert_eq!(symbol.module.name(), module.name());
            assert_eq!(symbol.name.as_str(), "mapped_column");
            assert!(symbol.cls.is_none());
            assert_eq!(kind.module_name(), module.name());
        }
    }

    /// Functions with the same name order by module, then by their path in the module, whatever
    /// their positions, and a function is `Equal` to itself.
    #[test]
    fn func_def_ids_order_by_name_then_module_then_path() {
        let module = |name: &str| {
            Module::new(
                ModuleName::from_str(name),
                ModulePath::memory(PathBuf::from(format!("{name}.py"))),
                Arc::new("C f g f".to_owned()),
            )
        };
        let (foo, bar) = (module("foo"), module("bar"));
        let env = TestTypeEnv::new();
        let define = |module: &Module, start: u32, name: &str, parent: NestingContext| {
            env.define_function(
                QName::new(
                    Identifier::new(name, TextRange::at(TextSize::new(start), TextSize::new(1))),
                    parent,
                    module.dupe(),
                ),
                None,
            )
        };
        let top = NestingContext::toplevel;
        let in_c = || {
            NestingContext::class(
                ShortIdentifier::from_text_range(TextRange::at(TextSize::new(0), TextSize::new(1))),
                0,
                top(),
            )
        };
        let f = define(&foo, 2, "f", top());
        let f_again = define(&foo, 6, "f", top());
        let c_f = define(&foo, 8, "f", in_c());
        let g = define(&foo, 4, "g", top());
        let bar_f = define(&bar, 2, "f", top());
        let ctx = TypeOrdCtx::new(&env);
        // The name comes first.
        assert_eq!(f.type_cmp(&g, &ctx), Ordering::Less);
        // Then the module.
        assert_eq!(bar_f.type_cmp(&f, &ctx), Ordering::Less);
        assert_eq!(bar_f.type_cmp(&c_f, &ctx), Ordering::Less);
        // Then the path in the module, whatever the positions.
        assert_eq!(c_f.type_cmp(&f, &ctx), Ordering::Less);
        // A redefinition comes after the definition it replaces.
        assert_eq!(f.type_cmp(&f_again, &ctx), Ordering::Less);
        assert_eq!(f_again.type_cmp(&f, &ctx), Ordering::Greater);
        assert_eq!(f.type_cmp(&f, &ctx), Ordering::Equal);
    }
}
