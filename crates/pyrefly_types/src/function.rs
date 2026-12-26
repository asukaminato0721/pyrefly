/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt;
use std::fmt::Debug;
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
use crate::def_path::TaggedDefId;
use crate::def_path::cmp_defs;
use crate::env::TypeEnv;
use crate::equality::TypeEq;
use crate::keywords::DataclassTransformMetadata;
use crate::known_function::KnownFunction;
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
    /// A method decorated with `functools.singledispatchmethod`.
    pub is_singledispatchmethod: bool,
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
    /// the user wrote (e.g. an explicit `-> Never`) from one Pyrefly inferred.
    pub is_return_inferred: bool,
    /// Whether the function body directly calls `super(...).<this function>(...)`.
    pub calls_super_method: bool,
    /// The function has no annotations and `check-unannotated-defs` is off, so its body
    /// isn't checked. Override checks skip it too.
    pub is_unchecked_unannotated: bool,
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
/// its definition there (see `FuncDefIndex`), plus its known function, which the identity fixes.
/// The definition data lives in a row of the module's metadata, which a `TypeEnv` reads
/// (`FuncDefId::def`). Equality, hashing and `Ord` go by identity: the module, then the id tagged
/// with the known function, which the id fixes.
#[derive(Clone, Copy, Dupe, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FuncDefId {
    module: ModuleKey,
    /// The id of the function's definition, tagged with its known function: 0 if it is not a
    /// known function, which only top-level functions can be, and one more than the known
    /// function's tag if it is.
    id_and_known: TaggedDefId,
}

impl Debug for FuncDefId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.known() {
            Some(known) => write!(f, "{}.{known:?}", self.module_name()),
            None => write!(f, "{}#{}", self.module_name(), self.def_index()),
        }
    }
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
    /// The function with id `def_index` in the module `module`. `known` is the known function of
    /// its definition (`FuncDef::known`).
    pub fn new(module: ModuleKey, def_index: FuncDefIndex, known: Option<KnownFunction>) -> Self {
        let known = known.map_or(0, |known| known as u8 + 1);
        Self {
            module,
            id_and_known: TaggedDefId::new(def_index.0, known),
        }
    }

    pub fn module_key(&self) -> ModuleKey {
        self.module
    }

    pub fn module_name(&self) -> ModuleName {
        self.module.name()
    }

    pub fn def_index(&self) -> FuncDefIndex {
        FuncDefIndex(self.id_and_known.id())
    }

    /// The known function this is, if it is one. Only top-level functions can be known functions.
    pub fn known(&self) -> Option<KnownFunction> {
        KnownFunction::from_tag(self.id_and_known.tag().checked_sub(1)?)
    }

    pub fn is(&self, known: KnownFunction) -> bool {
        self.id_and_known.tag() == known as u8 + 1
    }

    pub fn def<'a, E: TypeEnv + ?Sized>(&'a self, env: &'a E) -> &'a FuncDef {
        env.func_def(self)
    }

    pub fn name<'a, E: TypeEnv + ?Sized>(&'a self, env: &'a E) -> &'a Name {
        self.def(env).qname.id()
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
    /// The known function this definition is, if any.
    pub fn known(&self) -> Option<KnownFunction> {
        if !self.qname.parent().is_toplevel() {
            return None;
        }
        KnownFunction::lookup(self.qname.module_name(), self.qname.id().as_str())
    }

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
    Synthesized(Arc<FuncSymbol>),
    Def(Arc<FuncDefId>),
    /// An anonymous Python function. Like a `def`, it is a descriptor.
    Lambda(ModuleName),
    /// Instance of a protocol with a `__call__` method. The function has the `__call__` signature.
    CallbackProtocol(Box<ClassType>),
    /// The `register` method of a `functools.singledispatch` dispatcher, tagged with the fallback's
    /// first-parameter type so the registered dispatch type can be validated against it.
    SingleDispatchRegister(Box<Type>),
    /// A method dispatcher's registration decorator, carrying the dispatcher's definition identity
    /// and any explicit dispatch type passed to `.register(cls)`.
    SingleDispatchMethodRegister {
        dispatcher: Arc<FuncDefId>,
        dispatch_type: Option<Box<Type>>,
    },
    /// A user-defined type-level shape DSL function.
    ///
    /// The first field preserves ordinary function identity for generic type-system machinery.
    /// The resolved program repeats that root identity and owns every resolved function definition
    /// used during evaluation, so changes anywhere in the shape-specific program affect
    /// incremental equality.
    TypeShapeDsl(Arc<FuncDefId>, Arc<ResolvedTypeShapeDslFunction>),
}

impl FunctionKind {
    /// Return the nominal symbol carried by this function kind, if any.
    pub fn to_func_symbol<E: TypeEnv + ?Sized>(&self, env: &E) -> Option<FuncSymbol> {
        match self {
            Self::Def(func_id) | Self::TypeShapeDsl(func_id, ..) => {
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
            Self::Def(id) | Self::TypeShapeDsl(id, ..) => Some(id),
            _ => None,
        }
    }

    /// Return the source definition Arc carried by this function kind, if any.
    pub fn func_def_id_arc(&self) -> Option<Arc<FuncDefId>> {
        match self {
            Self::Def(id) | Self::TypeShapeDsl(id, ..) => Some(id.clone()),
            _ => None,
        }
    }

    /// The known function this is, if it is one.
    pub fn known(&self) -> Option<KnownFunction> {
        self.as_func_def_id()?.known()
    }

    /// Whether this is the known function `known`.
    pub fn is(&self, known: KnownFunction) -> bool {
        self.as_func_def_id().is_some_and(|id| id.is(known))
    }

    pub fn module_name(&self) -> ModuleName {
        match self {
            Self::CallbackProtocol(cls) => cls.class_object().module_name(),
            Self::SingleDispatchRegister(_) | Self::SingleDispatchMethodRegister { .. } => {
                ModuleName::functools()
            }
            Self::Synthesized(id) => id.module.name(),
            Self::Def(func_id) => func_id.module_name(),
            Self::Lambda(module) => *module,
            Self::TypeShapeDsl(id, _) => id.module_name(),
        }
    }

    pub fn function_name<'a, E: TypeEnv + ?Sized>(&'a self, env: &'a E) -> Cow<'a, Name> {
        match self {
            Self::CallbackProtocol(_) => Cow::Owned(dunder::CALL),
            Self::SingleDispatchRegister(_) | Self::SingleDispatchMethodRegister { .. } => {
                Cow::Owned(Name::new_static("register"))
            }
            Self::Synthesized(id) => Cow::Borrowed(&id.name),
            Self::Def(func_id) => Cow::Borrowed(func_id.name(env)),
            Self::Lambda(_) => Cow::Owned(Name::new_static("<lambda>")),
            Self::TypeShapeDsl(id, _) => Cow::Borrowed(id.name(env)),
        }
    }

    pub fn class<E: TypeEnv + ?Sized>(&self, env: &E) -> Option<Class> {
        match self {
            Self::Synthesized(id) => id.cls,
            Self::CallbackProtocol(cls) => Some(cls.class_object().dupe()),
            Self::SingleDispatchRegister(_) | Self::SingleDispatchMethodRegister { .. } => None,
            Self::Def(func_id) => func_id.def(env).cls,
            Self::Lambda(_) => None,
            Self::TypeShapeDsl(id, _) => id.def(env).cls,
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
        matches!(self, Self::SingleDispatchRegister(_))
            || matches!(
                self.known(),
                Some(KnownFunction::NumbaJit | KnownFunction::NumbaNjit)
            )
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
    use crate::known_function::KnownFunction;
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

    /// A known function keeps its definition, and reports the module that defines it.
    #[test]
    fn known_function_definition_identity() {
        let env = TestTypeEnv::new();
        for (name, function, known) in [
            ("typing", "cast", KnownFunction::TypingCast),
            ("typing_extensions", "cast", KnownFunction::TypingCast),
            (
                "sqlalchemy.orm._orm_constructors",
                "mapped_column",
                KnownFunction::SqlAlchemyMappedColumn,
            ),
        ] {
            let module = Module::new(
                ModuleName::from_str(name),
                ModulePath::memory(PathBuf::from(format!("{name}.py"))),
                Arc::new(function.to_owned()),
            );
            let id = env.define_function(
                QName::new(
                    identifier(function, function),
                    NestingContext::toplevel(),
                    module.dupe(),
                ),
                None,
            );
            let kind = FunctionKind::Def(Arc::new(id));
            assert!(kind.is(known));
            assert_eq!(kind.as_func_def_id(), Some(&id));
            let symbol = kind
                .to_func_symbol(&env)
                .expect("a known function has a definition");
            assert_eq!(symbol.module.name(), module.name());
            assert_eq!(symbol.name.as_str(), function);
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
