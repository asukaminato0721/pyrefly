/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use pyrefly_types::callable::Callable;
use pyrefly_types::callable::Param;
use pyrefly_types::callable::Required;
use pyrefly_types::class::Class;
use pyrefly_types::class::ClassDefId;
use pyrefly_types::class::ClassType;
use pyrefly_types::function::Deprecation;
use pyrefly_types::known_class::KnownClass;
use pyrefly_types::special_form::SpecialForm;
use pyrefly_types::types::TParams;
use pyrefly_types::types::Type;
use ruff_python_ast::name::Name;
use ruff_text_size::Ranged;
use ruff_text_size::TextRange;
use starlark_map::small_map::SmallMap;

use crate::alt::answers::LookupAnswer;
use crate::alt::answers_solver::AnswersSolver;
use crate::alt::class::class_field::ClassField;
use crate::alt::types::abstract_class::AbstractClassMembers;
use crate::alt::types::class_bases::ClassBases;
use crate::alt::types::class_metadata::ClassDisjointBase;
use crate::alt::types::class_metadata::ClassMetadata;
use crate::alt::types::class_metadata::ClassMro;
use crate::alt::types::class_metadata::EnumMetadata;
use crate::binding::binding::KeyAbstractClassCheck;
use crate::binding::binding::KeyClassBaseType;
use crate::binding::binding::KeyClassDeprecation;
use crate::binding::binding::KeyClassDisjointBase;
use crate::binding::binding::KeyClassField;
use crate::binding::binding::KeyClassMetadata;
use crate::binding::binding::KeyClassMro;

impl<'ctx, 'answer, Ans: LookupAnswer> AnswersSolver<'ctx, 'answer, Ans> {
    // Given a constructor (__new__ or metaclass __call__) that returns `ty`, return true if the type is:
    // - an instance of some subclass of `class`, or a type variable, such as `Self`, bounded by one
    // - union only containing the aforementioned types
    // Docs:
    // https://typing.python.org/en/latest/spec/constructors.html#new-method
    // https://typing.python.org/en/latest/spec/constructors.html#converting-a-constructor-to-callable
    pub(crate) fn is_compatible_constructor_return(&self, ty: &Type, class: &Class) -> bool {
        match ty {
            Type::Union(f) => f
                .members
                .iter()
                .all(|x| self.is_compatible_constructor_return(x, class)),
            _ => ty
                .general_class_type(self)
                .is_some_and(|ty_cls| self.has_superclass(ty_cls.class_object(), class)),
        }
    }

    /// The class defined at `def_index` in this module.
    pub(crate) fn class_definition(&self, def_index: ClassDefId) -> Class {
        Class::new(
            self.module().key(),
            def_index,
            self.bindings().metadata().get_class(def_index).def.known(),
        )
    }

    /// Read decorator deprecation without resolving unrelated bases or fields.
    pub(crate) fn get_deprecation_for_class(&self, cls: &Class) -> Option<&Deprecation> {
        if !cls.has_decorators(self) {
            return None;
        }
        self.get_from_class(cls, &KeyClassDeprecation(cls.index()))
            .and_then(|deprecation| deprecation.0.as_ref())
    }

    pub(crate) fn get_metadata_for_class(&self, cls: &Class) -> &ClassMetadata {
        self.get_from_class(cls, &KeyClassMetadata(cls.index()))
            .unwrap_or(ClassMetadata::recursive())
    }

    pub(crate) fn get_abstract_members_for_class(&self, cls: &Class) -> &AbstractClassMembers {
        self.get_from_class(cls, &KeyAbstractClassCheck(cls.index()))
            .unwrap_or(AbstractClassMembers::recursive())
    }

    pub(crate) fn get_base_types_for_class(&self, cls: &Class) -> &ClassBases {
        self.get_from_class(cls, &KeyClassBaseType(cls.index()))
            .unwrap_or(ClassBases::recursive())
    }

    /// The source range of the decorator at `position` in the decorator list of `cls`, which must
    /// be defined in this module. Answers store the position rather than the range, so that an
    /// edit that only moves the class leaves them unchanged.
    pub(crate) fn class_decorator_range(&self, cls: &Class, position: usize) -> TextRange {
        assert_eq!(
            cls.module_path(),
            self.module().path(),
            "a class's decorator and base ranges are looked up in the module that defines it",
        );
        let bindings = self.bindings();
        let metadata = bindings.get(bindings.key_to_idx(&KeyClassMetadata(cls.index())));
        bindings.idx_to_key(metadata.decorators[position]).range()
    }

    /// The source range of the base at `position` in the base class list of `cls`, which must be
    /// defined in this module. See `class_decorator_range`.
    pub(crate) fn class_base_range(&self, cls: &Class, position: usize) -> TextRange {
        assert_eq!(
            cls.module_path(),
            self.module().path(),
            "a class's decorator and base ranges are looked up in the module that defines it",
        );
        let bindings = self.bindings();
        bindings
            .get(bindings.key_to_idx(&KeyClassBaseType(cls.index())))
            .bases[position]
            .range()
    }

    pub(crate) fn get_mro_for_class(&self, cls: &Class) -> &ClassMro {
        self.get_from_class(cls, &KeyClassMro(cls.index()))
            .unwrap_or(ClassMro::recursive())
    }

    pub(crate) fn get_disjoint_base_for_class(&self, cls: &Class) -> &ClassDisjointBase {
        self.get_from_class(cls, &KeyClassDisjointBase(cls.index()))
            .unwrap_or(ClassDisjointBase::recursive())
    }

    pub(crate) fn get_class_field_map(&self, cls: &Class) -> SmallMap<Name, &ClassField> {
        let Some(class_fields) = self.get_class_fields(cls) else {
            return SmallMap::new();
        };
        let mut map = SmallMap::with_capacity(class_fields.len());

        for name in class_fields.names() {
            let key = KeyClassField(cls.index(), name.clone());
            if let Some(field) = self.get_from_class(cls, &key) {
                map.insert(name.clone(), field);
            }
        }
        map
    }

    pub(crate) fn get_enum_from_class(&self, cls: &Class) -> Option<EnumMetadata> {
        self.get_metadata_for_class(cls).enum_metadata().cloned()
    }

    pub(crate) fn unwrap_class_object_silently(&self, ty: &Type) -> Option<(TParams, Type)> {
        match ty {
            Type::ClassDef(c) if c.is(KnownClass::Tuple) => {
                Some(self.instantiate_unbounded_tuple())
            }
            Type::ClassDef(c) => Some((
                self.get_class_tparams(c)
                    .map_or_else(TParams::default, |tparams| (**tparams).clone()),
                self.instantiate(c),
            )),
            Type::SpecializedClassDef(c) => Some((TParams::empty(), Type::ClassType(c.clone()))),
            Type::TypeAlias(ta) => {
                self.unwrap_class_object_silently(&self.get_type_alias(ta).as_value(self.stdlib))
            }
            Type::Intersect(intersection) => {
                // A class-object member proves that the intersection is a class object.
                intersection
                    .0
                    .iter()
                    .find_map(|member| self.unwrap_class_object_silently(member))
            }
            // Note that for the purposes of type narrowing, we always unwrap Type::Type(Type::ClassType),
            // but it's not always a valid argument to isinstance/issubclass. expr_infer separately checks
            // whether the argument is valid.
            Type::Type(f)
                if matches!(
                    &**f,
                    Type::ClassType(_) | Type::Quantified(_) | Type::SelfType(_)
                ) =>
            {
                Some((TParams::empty(), (**f).clone()))
            }
            Type::Type(f) if matches!(&**f, Type::Tuple(_)) => {
                Some(self.instantiate_unbounded_tuple())
            }
            Type::Type(f) if let Type::Any(a) = &**f => Some((TParams::empty(), a.propagate())),
            // type[type[Any]] is what we get when `type` appears in an annotation position.
            // We treat it as type[Any].
            Type::Type(f) if matches!(&**f, Type::Type(inner) if inner.is_any()) => {
                Some((TParams::empty(), (**f).clone()))
            }
            Type::Type(f) if matches!(&**f, Type::SpecialForm(SpecialForm::Callable)) => Some((
                TParams::empty(),
                self.heap
                    .mk_callable_from(Callable::ellipsis(self.heap.mk_any_implicit())),
            )),
            Type::None => Some((TParams::empty(), self.heap.mk_none())),
            Type::Type(f) if matches!(&**f, Type::None) => {
                Some((TParams::empty(), self.heap.mk_none()))
            }
            // Instances of `type` subclasses are class objects too, so metaclass-narrowed
            // values remain valid inputs to isinstance()/issubclass().
            Type::ClassType(cls)
                if self.has_superclass(
                    cls.class_object(),
                    self.stdlib.builtins_type().class_object(),
                ) =>
            {
                Some((TParams::empty(), self.heap.mk_any_implicit()))
            }
            Type::Any(_) => Some((TParams::empty(), ty.clone())),
            _ => None,
        }
    }

    /// Get an ancestor `ClassType`, in terms of the type parameters of `class`.
    fn get_ancestor(&self, class: &Class, want: &Class) -> Option<ClassType> {
        self.get_mro_for_class(class)
            .ancestors(self.stdlib)
            .find(|ancestor| ancestor.class_object() == want)
            .cloned()
    }

    /// Is `want` a superclass of `class` in the class hierarchy? Will return `false` if
    /// `want` is a protocol, unless it is explicitly marked as a base class in the MRO.
    pub(crate) fn has_superclass(&self, class: &Class, want: &Class) -> bool {
        class == want || self.get_ancestor(class, want).is_some()
    }

    /// Return the type representing `class` upcast to `want`, if `want` is a
    /// supertype of `class` in the class hierarchy. Will return `None` if
    /// `want` is not a superclass, including if `want` is a protocol (unless it
    /// explicitly appears in the MRO).
    pub(crate) fn as_superclass(&self, class: &ClassType, want: &Class) -> Option<ClassType> {
        if class.class_object() == want {
            Some(class.clone())
        } else if let Some(base) = class.effective_base()
            && self.has_superclass(base.class_object(), want)
        {
            self.as_superclass(base, want)
        } else if !class.class_object().is(KnownClass::Tuple)
            && let Some(tuple) = self.as_tuple(class)
            && self.has_superclass(self.stdlib.tuple_object(), want)
        {
            // NamedTuple subclasses support precise tuple operations via `as_tuple`, but their
            // nominal base-class hierarchy still flows through `NamedTupleFallback`, whose tuple
            // ancestor is `tuple[Any, ...]`. Route tuple-related superclass lookups through an
            // erased tuple class so assignability to Sequence/Iterable/etc. uses the actual
            // element types instead of `Any`.
            let tuple_class = self.erase_tuple_type(tuple);
            self.as_superclass(&tuple_class, want)
        } else {
            self.get_ancestor(class.class_object(), want)
                .map(|ancestor| {
                    if self.has_projected_targs(class.targs()) {
                        self.substitute_class_type_with_targs(&ancestor, class.targs())
                    } else {
                        ancestor.substitute_with(&class.substitution(), self)
                    }
                })
        }
    }

    pub(crate) fn extends_any(&self, cls: &Class) -> bool {
        self.get_metadata_for_class(cls).has_base_any()
    }

    pub(crate) fn class_self_param(&self, cls: &Class, posonly: bool) -> Param {
        let ty = self.instantiate(cls);
        let req = Required::Required;
        let name = Name::new_static("self");
        if posonly {
            Param::PosOnly(Some(name), ty, req)
        } else {
            Param::Pos(name, ty, req)
        }
    }
}
