/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use dupe::Dupe;
use pyrefly_python::module_name::ModuleName;
use ruff_python_ast::Expr;
use ruff_python_ast::ExprAttribute;
use ruff_python_ast::name::Name;

macro_rules! special_exports {
    ($($(#[$attr:meta])* $variant:ident => ($($module:literal)|+, $($name:literal)|+),)*) => {
        /// These are names that are exported from the stdlib, but which take on
        /// a more keyword-like quality. E.g. `x: TypeAlias = ...` meaningfully
        /// changes the sense of the binding.
        ///
        /// Each entry lists the modules that export the name, and the names it is exported as.
        #[derive(Debug, Clone, Dupe, Copy, PartialEq, Eq)]
        pub(crate) enum SpecialExport {
            $($(#[$attr])* $variant,)*
        }

        impl SpecialExport {
            pub(crate) fn new(name: &Name) -> Option<Self> {
                match name.as_str() {
                    $($($name)|+ => Some(Self::$variant),)*
                    _ => None,
                }
            }

            pub(crate) fn defined_in(self, m: ModuleName) -> bool {
                match self {
                    $(Self::$variant => matches!(m.as_str(), $($module)|+),)*
                }
            }
        }
    };
}

special_exports! {
    ClassMethod => ("builtins", "classmethod"),
    StaticMethod => ("builtins", "staticmethod"),
    AbstractClassMethod => ("abc", "abstractclassmethod"),
    TypeAlias => ("typing" | "typing_extensions", "TypeAlias"),
    TypeAliasType => ("typing" | "typing_extensions", "TypeAliasType"),
    TypeVar => ("typing" | "typing_extensions" | "shape_extensions", "TypeVar"),
    IntVar => ("shape_extensions", "IntVar"),
    Flag => ("shape_extensions", "Flag"),
    Index => ("shape_extensions", "Index"),
    ParamSpec => ("typing" | "typing_extensions", "ParamSpec"),
    TypeVarTuple => ("typing" | "typing_extensions", "TypeVarTuple"),
    Annotated => ("typing" | "typing_extensions", "Annotated"),
    /// `Doc` from annotated-doc, formerly PEP 727.
    Doc => ("typing_extensions" | "annotated_doc", "Doc"),
    Literal => ("typing" | "typing_extensions", "Literal"),
    Enum => ("enum", "Enum"),
    StrEnum => ("enum", "StrEnum"),
    IntEnum => ("enum", "IntEnum"),
    TypedDict => ("typing" | "typing_extensions", "TypedDict"),
    CollectionsNamedTuple => ("collections", "namedtuple"),
    TypingNamedTuple => ("typing" | "typing_extensions", "NamedTuple"),
    AssertType => ("typing" | "typing_extensions", "assert_type"),
    RevealType => ("typing" | "typing_extensions", "reveal_type"),
    NewType => ("typing" | "typing_extensions", "NewType"),
    Union => ("typing" | "typing_extensions", "Union"),
    Optional => ("typing" | "typing_extensions", "Optional"),
    Cast => ("typing" | "typing_extensions", "cast"),
    Super => ("builtins", "super"),
    Exit => ("sys" | "builtins", "exit"),
    Quit => ("builtins", "quit"),
    OsExit => ("os", "_exit"),
    Len => ("builtins", "len"),
    Any => ("builtins", "any"),
    All => ("builtins", "all"),
    Range => ("builtins", "range"),
    Bool => ("builtins", "bool"),
    OperatorTruth => ("operator" | "_operator", "truth"),
    BuiltinsType => ("builtins", "type"),
    BuiltinsObject => ("builtins", "object"),
    TypingType => ("typing" | "typing_extensions", "Type"),
    NoTypeCheck => ("typing" | "typing_extensions", "no_type_check"),
    NotImplemented => ("builtins", "NotImplemented"),
    NotImplementedError => ("builtins", "NotImplementedError"),
    Overload => ("typing" | "typing_extensions", "overload"),
    Override => ("typing" | "typing_extensions", "override"),
    AbstractMethod => ("abc", "abstractmethod"),
    Generic => ("typing" | "typing_extensions", "Generic"),
    Protocol => ("typing" | "typing_extensions", "Protocol"),
    PydanticConfigDict => ("pydantic" | "pydantic.config", "ConfigDict"),
    PydanticFieldValidator => ("pydantic" | "pydantic.functional_validators", "field_validator"),
    PydanticModelValidator => ("pydantic" | "pydantic.functional_validators", "model_validator"),
    PydanticToCamel => ("pydantic.alias_generators", "to_camel"),
    PydanticToPascal => ("pydantic.alias_generators", "to_pascal"),
    PydanticToSnake => ("pydantic.alias_generators", "to_snake"),
    HasAttr => ("builtins", "hasattr"),
    GetAttr => ("builtins", "getattr"),
    SetAttr => ("builtins", "setattr"),
    Callable => ("typing" | "typing_extensions" | "collections.abc", "Callable"),
    BuiltinsDict => ("builtins", "dict"),
    TypingDict => ("typing" | "typing_extensions", "Dict"),
    BuiltinsList => ("builtins", "list"),
    TypingList => ("typing" | "typing_extensions", "List"),
    BuiltinsTuple => ("builtins", "tuple"),
    TypingTuple => ("typing" | "typing_extensions", "Tuple"),
    BuiltinsInt => ("builtins", "int"),
    BuiltinsStr => ("builtins", "str"),
    BuiltinsBytes => ("builtins", "bytes"),
    BuiltinsBytearray => ("builtins", "bytearray"),
    BuiltinsSet => ("builtins", "set"),
    BuiltinsFrozenset => ("builtins", "frozenset"),
    BuiltinsFloat => ("builtins", "float"),
    Deprecated => ("warnings" | "typing_extensions", "deprecated"),
    Final => ("typing" | "typing_extensions", "Final"),
    ClassVar => ("typing" | "typing_extensions", "ClassVar"),
    TypingMapping => ("typing" | "typing_extensions", "Mapping"),
    TypeForm => ("typing" | "typing_extensions", "TypeForm"),
    TypeShapeDslFunction => ("shape_extensions", "shape_transform" | "type_shape_dsl_function"),
    MapIntTuples => ("shape_extensions", "MapIntTuples"),
    NamedInts => ("shape_extensions", "NamedInts"),
    StaticJaxtyping => ("shape_extensions", "static_jaxtyping"),
    Shaped => ("shape_extensions", "Shaped"),
    ShapeVars => ("shape_extensions", "shape_vars"),
    ProxyMethod => ("shape_extensions", "ProxyMethod"),
    Sentinel => ("typing_extensions", "Sentinel"),
    // `builtins.sentinel` (3.15+) and its `typing_extensions.sentinel`
    // backport are the same lowercase PEP 661 constructor.
    BuiltinsSentinel => ("builtins" | "typing_extensions", "sentinel"),
    AttrsLegacyAttrib => ("attr" | "attrs", "attr" | "attrib" | "ib"),
    AttrsNextGenField => ("attr" | "attrs", "field"),
    AttrsNothing => ("attr" | "attrs", "NOTHING"),
    FunctoolsWraps => ("functools", "wraps"),
    FunctoolsUpdateWrapper => ("functools", "update_wrapper"),
    TritonJit => ("triton" | "triton.runtime" | "triton.runtime.jit", "jit"),
    TritonConstexpr => ("triton.language" | "triton.language.core", "constexpr"),
}

impl SpecialExport {
    /// The special export that `e` names without resolving imports: a bare name such as `Final`,
    /// or an attribute of a module that defines it, such as `typing.Final`. For code that runs
    /// before bindings exist, such as computing exports.
    pub(crate) fn from_syntax(e: &Expr) -> Option<Self> {
        match e {
            Expr::Name(x) => Self::new(&x.id),
            Expr::Attribute(ExprAttribute { value, attr, .. })
                if let Expr::Name(base) = &**value =>
            {
                Self::new(&attr.id)
                    .filter(|special| special.defined_in(ModuleName::from_name(&base.id)))
            }
            _ => None,
        }
    }

    /// Returns true if subscripting this export produces a type expression,
    /// even in a value context (e.g. `list["A | B"]`).
    pub(crate) fn is_static_type_subscript(self) -> bool {
        matches!(
            self,
            Self::Union
                | Self::Optional
                | Self::Annotated
                | Self::Shaped
                | Self::Callable
                | Self::BuiltinsDict
                | Self::TypingDict
                | Self::BuiltinsList
                | Self::TypingList
                | Self::BuiltinsTuple
                | Self::TypingTuple
                | Self::BuiltinsType
                | Self::TypingType
                | Self::BuiltinsSet
                | Self::BuiltinsFrozenset
                | Self::TypingMapping
                | Self::TypeForm
        )
    }

    /// Returns true if this is a builtin type that has a single positional
    /// slot in pattern matching that binds the entire narrowed value.
    /// These types are: bool, bytearray, bytes, dict, float, frozenset, int, list, set, str, and tuple
    pub(crate) fn is_single_positional_slot_builtin(self) -> bool {
        matches!(
            self,
            Self::Bool
                | Self::BuiltinsBytearray
                | Self::BuiltinsBytes
                | Self::BuiltinsDict
                | Self::BuiltinsFloat
                | Self::BuiltinsFrozenset
                | Self::BuiltinsInt
                | Self::BuiltinsList
                | Self::BuiltinsSet
                | Self::BuiltinsStr
                | Self::BuiltinsTuple
        )
    }
}
