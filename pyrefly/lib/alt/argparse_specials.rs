/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! Type inference for `argparse.ArgumentParser` and the `argparse.Namespace` it produces.

use pyrefly_types::argparse::ArgparseDefault;
use pyrefly_types::argparse::ArgparseField;
use pyrefly_types::argparse::ArgparseKind;
use pyrefly_types::argparse::ArgparseSchema;
use pyrefly_types::class::ClassType;
use pyrefly_types::data_frame::SchemaCompleteness;
use pyrefly_types::known_class::KnownClass;
use pyrefly_types::literal::Lit;
use pyrefly_types::tuple::Tuple;
use pyrefly_types::types::Type;
use ruff_python_ast::Arguments;
use ruff_python_ast::Expr;
use ruff_python_ast::name::Name;
use ruff_text_size::Ranged;

use crate::alt::answers::LookupAnswer;
use crate::alt::answers_solver::AnswersSolver;
use crate::alt::callable::CallArg;
use crate::alt::unwrap::HintRef;
use crate::binding::argparse::ArgparseMutationKind;
use crate::error::collector::ErrorCollector;

const SUPPRESS_SENTINEL: &str = "==SUPPRESS==";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActionKind {
    Store,
    StoreConst,
    StoreTrue,
    StoreFalse,
    Append,
    AppendConst,
    Extend,
    Count,
    BooleanOptional,
    NoField,
    Custom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NargsKind {
    Single,
    Optional,
    ZeroOrMore,
    OneOrMore,
    Remainder,
    Parser,
    Count(usize),
    Dynamic,
}

enum ResolvedDefault<'a> {
    Explicit(&'a Expr),
    Suppress,
    ParserDefault,
}

fn find_keyword<'a>(args: &'a Arguments, name: &str) -> Option<&'a Expr> {
    args.keywords
        .iter()
        .find(|kw| kw.arg.as_ref().is_some_and(|a| a.id.as_str() == name))
        .map(|kw| &kw.value)
}

fn find_positional_or_keyword<'a>(
    args: &'a Arguments,
    index: usize,
    name: &str,
) -> Option<&'a Expr> {
    args.args
        .get(index)
        .filter(|e| !matches!(e, Expr::Starred(_)))
        .or_else(|| find_keyword(args, name))
}

fn has_starred_or_double_starred(args: &Arguments) -> bool {
    args.args.iter().any(|a| matches!(a, Expr::Starred(_)))
        || args.keywords.iter().any(|kw| kw.arg.is_none())
}

fn literal_str(ty: &Type) -> Option<&str> {
    match ty {
        Type::Literal(lit) => match &lit.value {
            Lit::Str(s) => Some(s.as_str()),
            _ => None,
        },
        _ => None,
    }
}

fn literal_bool(ty: &Type) -> Option<bool> {
    match ty {
        Type::Literal(lit) => match &lit.value {
            Lit::Bool(b) => Some(*b),
            _ => None,
        },
        _ => None,
    }
}

fn is_str_type(ty: &Type) -> bool {
    match ty {
        Type::Literal(lit) => matches!(lit.value, Lit::Str(_)),
        Type::LiteralString(_) => true,
        Type::ClassType(ct) => ct.is(KnownClass::Str),
        _ => false,
    }
}

fn derive_dest_from_flags(flags: &[String], prefix_chars: &str) -> Option<(Name, bool)> {
    let first = flags.first()?;
    let is_positional = flags.len() == 1
        && first
            .chars()
            .next()
            .is_none_or(|c| !prefix_chars.contains(c));
    if is_positional {
        return Some((Name::new(first.as_str()), true));
    }
    let long_opt = flags.iter().find(|f| {
        let mut chars = f.chars();
        matches!(
            (chars.next(), chars.next()),
            (Some(c1), Some(c2)) if prefix_chars.contains(c1) && prefix_chars.contains(c2)
        )
    });
    let chosen = long_opt.unwrap_or(first);
    let stripped = chosen.trim_start_matches(|c| prefix_chars.contains(c));
    let dest = stripped.replace('-', "_");
    if dest.is_empty() {
        return None;
    }
    Some((Name::new(dest), false))
}

impl<'ctx, 'answer, Ans: LookupAnswer> AnswersSolver<'ctx, 'answer, Ans> {
    /// Returns true when `callee_ty` is the exact `argparse.ArgumentParser` class.
    pub(crate) fn is_argparse_parser_constructor(&self, callee_ty: &Type) -> bool {
        matches!(
            callee_ty,
            Type::ClassDef(cls) if cls.known() == Some(KnownClass::ArgparseArgumentParser)
        )
    }

    /// Returns true when `base` contains a tracked `argparse.ArgumentParser` and `method`
    /// is one of the argument-parsing methods.
    pub(crate) fn is_argparse_parse_method(base: &Type, method: &str) -> bool {
        matches!(
            method,
            "parse_args"
                | "parse_known_args"
                | "parse_intermixed_args"
                | "parse_known_intermixed_args"
        ) && Self::contains_tracked_parser(base)
    }

    fn contains_tracked_parser(ty: &Type) -> bool {
        match ty {
            Type::Argparse(schema) => schema.is_parser(),
            Type::Union(union) => union.members.iter().any(Self::contains_tracked_parser),
            _ => false,
        }
    }

    /// Synthesize a tracked `ArgparseSchema` when constructing `argparse.ArgumentParser(...)`.
    pub(crate) fn argparse_constructor_return(&self, args: &Arguments, ret: Type) -> Type {
        let Type::ClassType(underlying) = &ret else {
            return ret;
        };
        if !underlying.is(KnownClass::ArgparseArgumentParser) {
            return ret;
        }
        let swallower = self.error_swallower();
        let mut completeness = if has_starred_or_double_starred(args) {
            SchemaCompleteness::Partial
        } else {
            SchemaCompleteness::Complete
        };
        let mut fields: Vec<(Name, ArgparseField)> = Vec::new();

        // `parents` is parameter index 4 in `ArgumentParser.__init__`.
        if let Some(parents_expr) = find_positional_or_keyword(args, 4, "parents") {
            let elements = match parents_expr {
                Expr::List(list) => Some(list.elts.as_slice()),
                Expr::Tuple(tuple) => Some(tuple.elts.as_slice()),
                _ => None,
            };
            if let Some(elts) = elements {
                for elt in elts {
                    if matches!(elt, Expr::Starred(_)) {
                        completeness = SchemaCompleteness::Partial;
                        continue;
                    }
                    let parent_ty = self.expr_infer(elt, &swallower);
                    if let Type::Argparse(parent_schema) = parent_ty
                        && parent_schema.is_parser()
                    {
                        completeness = completeness.combine(parent_schema.completeness);
                        for (name, field) in parent_schema.fields {
                            if let Some((_, existing)) = fields.iter_mut().find(|(n, _)| *n == name)
                            {
                                *existing = field;
                            } else {
                                fields.push((name, field));
                            }
                        }
                    } else {
                        completeness = SchemaCompleteness::Partial;
                    }
                }
            } else {
                completeness = SchemaCompleteness::Partial;
            }
        }

        // `prefix_chars` is parameter index 6 in `ArgumentParser.__init__`.
        let prefix_chars = match find_positional_or_keyword(args, 6, "prefix_chars") {
            None => Some("-".to_owned()),
            Some(expr) => {
                let ty = self.expr_infer(expr, &swallower);
                literal_str(&ty).map(str::to_owned)
            }
        };

        // `argument_default` is parameter index 8 in `ArgumentParser.__init__`.
        let argument_default = match find_positional_or_keyword(args, 8, "argument_default") {
            None => ArgparseDefault::None,
            Some(expr) => {
                let ty = self.expr_infer(expr, &swallower);
                if matches!(ty, Type::None) {
                    ArgparseDefault::None
                } else if literal_str(&ty) == Some(SUPPRESS_SENTINEL) {
                    ArgparseDefault::Suppress
                } else {
                    ArgparseDefault::Type(ty.promote(self.stdlib))
                }
            }
        };

        ArgparseSchema::new_parser(
            underlying.clone(),
            prefix_chars,
            argument_default,
            fields,
            completeness,
        )
        .to_type()
    }

    /// Refine the return type of `parse_args`, `parse_known_args`, `parse_intermixed_args`,
    /// or `parse_known_intermixed_args` when called on a tracked `ArgumentParser` without a
    /// custom `namespace` argument.
    pub(crate) fn argparse_parse_args_return(
        &self,
        base: &Type,
        method: &str,
        args: &Arguments,
        ret: Type,
    ) -> Type {
        if self.has_non_none_namespace_arg(args) {
            return ret;
        }
        let is_known = matches!(method, "parse_known_args" | "parse_known_intermixed_args");
        if is_known {
            let Type::Tuple(Tuple::Concrete(mut elts)) = ret else {
                return ret;
            };
            if elts.len() != 2 {
                return Type::Tuple(Tuple::Concrete(elts));
            }
            let Some(namespace_cls) = Self::extract_namespace_class(&elts[0]) else {
                return Type::Tuple(Tuple::Concrete(elts));
            };
            elts[0] = self.parser_to_namespace_type(base, &namespace_cls);
            Type::Tuple(Tuple::Concrete(elts))
        } else {
            let Some(namespace_cls) = Self::extract_namespace_class(&ret) else {
                return ret;
            };
            self.parser_to_namespace_type(base, &namespace_cls)
        }
    }

    fn extract_namespace_class(ty: &Type) -> Option<ClassType> {
        match ty {
            Type::ClassType(ct) if ct.is(KnownClass::ArgparseNamespace) => Some(ct.clone()),
            _ => None,
        }
    }

    fn has_non_none_namespace_arg(&self, args: &Arguments) -> bool {
        if has_starred_or_double_starred(args) {
            return true;
        }
        let Some(ns_expr) = find_positional_or_keyword(args, 1, "namespace") else {
            return false;
        };
        let swallower = self.error_swallower();
        let ty = self.expr_infer(ns_expr, &swallower);
        !matches!(ty, Type::None)
    }

    fn parser_to_namespace_type(&self, base: &Type, namespace_cls: &ClassType) -> Type {
        self.distribute_over_union(base, |member| match member {
            Type::Argparse(schema) if schema.is_parser() => {
                schema.to_namespace(namespace_cls.clone()).to_type()
            }
            _ => Type::ClassType(namespace_cls.clone()),
        })
    }

    /// Apply a binding-time `ArgumentParser` mutation or escape to a variable's type.
    pub(crate) fn argparse_apply_mutation(&self, ty: &Type, kind: &ArgparseMutationKind) -> Type {
        self.distribute_over_union(ty, |member| self.argparse_apply_mutation_one(member, kind))
    }

    fn argparse_apply_mutation_one(&self, ty: &Type, kind: &ArgparseMutationKind) -> Type {
        let schema = match ty {
            Type::Argparse(schema) if schema.is_parser() => (**schema).clone(),
            Type::ClassType(ct) if ct.is(KnownClass::ArgparseArgumentParser) => {
                if matches!(kind, ArgparseMutationKind::MakePartial) {
                    return ty.clone();
                }
                ArgparseSchema::new_parser(
                    ct.clone(),
                    Some("-".to_owned()),
                    ArgparseDefault::None,
                    Vec::new(),
                    SchemaCompleteness::Partial,
                )
            }
            _ => return ty.clone(),
        };
        match kind {
            ArgparseMutationKind::MakePartial => schema.as_partial().to_type(),
            ArgparseMutationKind::AddArgument(args) => self.apply_add_argument(schema, args),
            ArgparseMutationKind::SetDefaults(args) => self.apply_set_defaults(schema, args),
            ArgparseMutationKind::AddSubparsers(args) => self.apply_add_subparsers(schema, args),
        }
    }

    fn apply_add_argument(&self, mut schema: ArgparseSchema, args: &Arguments) -> Type {
        if has_starred_or_double_starred(args) {
            return schema.as_partial().to_type();
        }
        if args.args.is_empty() {
            return schema.to_type();
        }
        let swallower = self.error_swallower();

        let action = self.resolve_action(find_keyword(args, "action"), &swallower);
        if action == ActionKind::NoField {
            return schema.to_type();
        }

        let mut flags = Vec::with_capacity(args.args.len());
        for arg in &args.args {
            let ty = self.expr_infer(arg, &swallower);
            let Some(s) = literal_str(&ty) else {
                return schema.as_partial().to_type();
            };
            flags.push(s.to_owned());
        }

        let (prefix_chars, parser_default) = match &schema.kind {
            ArgparseKind::Parser {
                prefix_chars,
                argument_default,
            } => (prefix_chars.clone(), argument_default.clone()),
            ArgparseKind::Namespace => return schema.to_type(),
        };
        let Some(prefix_chars) = prefix_chars else {
            return schema.as_partial().to_type();
        };

        let Some((inferred_dest, is_positional)) = derive_dest_from_flags(&flags, &prefix_chars)
        else {
            return schema.as_partial().to_type();
        };

        let dest = match find_keyword(args, "dest") {
            None => inferred_dest,
            Some(dest_expr) => {
                let ty = self.expr_infer(dest_expr, &swallower);
                if matches!(ty, Type::None) {
                    inferred_dest
                } else if let Some(s) = literal_str(&ty) {
                    if s == SUPPRESS_SENTINEL {
                        return schema.to_type();
                    }
                    Name::new(s)
                } else {
                    return schema.as_partial().to_type();
                }
            }
        };

        let (elem_ty, has_explicit_type) =
            self.resolve_argument_type(find_keyword(args, "type"), &swallower);
        let nargs = self.resolve_nargs(find_keyword(args, "nargs"), &swallower);
        let is_required = find_keyword(args, "required")
            .is_some_and(|e| literal_bool(&self.expr_infer(e, &swallower)) == Some(true));
        let const_ty = find_keyword(args, "const")
            .map(|e| self.expr_infer(e, &swallower).promote(self.stdlib))
            .unwrap_or(Type::None);
        let resolved_default = match find_keyword(args, "default") {
            None => ResolvedDefault::ParserDefault,
            Some(default_expr) => {
                let probe = self.expr_infer(default_expr, &swallower);
                if literal_str(&probe) == Some(SUPPRESS_SENTINEL) {
                    ResolvedDefault::Suppress
                } else {
                    ResolvedDefault::Explicit(default_expr)
                }
            }
        };

        let (val_ty, explicit_default_ty, field_ty, has_implicit_none) = self.compute_field_type(
            action,
            &elem_ty,
            has_explicit_type,
            nargs,
            &const_ty,
            resolved_default,
            &parser_default,
            is_positional,
            is_required,
            &swallower,
        );

        if let Some((_, existing)) = schema.fields.iter_mut().find(|(n, _)| *n == dest) {
            let mut parts = vec![existing.ty.clone(), val_ty];
            if let Some(def_ty) = explicit_default_ty {
                parts.push(def_ty);
                existing.has_implicit_none = false;
            }
            existing.ty = self.unions(parts);
        } else {
            schema
                .fields
                .push((dest, ArgparseField::new(field_ty, has_implicit_none)));
        }
        schema.to_type()
    }

    fn resolve_action(&self, action_expr: Option<&Expr>, swallower: &ErrorCollector) -> ActionKind {
        let Some(expr) = action_expr else {
            return ActionKind::Store;
        };
        let ty = self.expr_infer(expr, swallower);
        if matches!(ty, Type::None) {
            return ActionKind::Store;
        }
        if let Some(s) = literal_str(&ty) {
            return match s {
                "store" => ActionKind::Store,
                "store_const" => ActionKind::StoreConst,
                "store_true" => ActionKind::StoreTrue,
                "store_false" => ActionKind::StoreFalse,
                "append" => ActionKind::Append,
                "append_const" => ActionKind::AppendConst,
                "extend" => ActionKind::Extend,
                "count" => ActionKind::Count,
                "help" | "version" => ActionKind::NoField,
                _ => ActionKind::Custom,
            };
        }
        let is_bool_optional = match &ty {
            Type::ClassDef(cls) => cls.known() == Some(KnownClass::ArgparseBooleanOptionalAction),
            Type::Type(inner) => matches!(
                &**inner,
                Type::ClassType(ct) if ct.is(KnownClass::ArgparseBooleanOptionalAction)
            ),
            _ => false,
        };
        if is_bool_optional {
            ActionKind::BooleanOptional
        } else {
            ActionKind::Custom
        }
    }

    fn resolve_argument_type(
        &self,
        type_expr: Option<&Expr>,
        swallower: &ErrorCollector,
    ) -> (Type, bool) {
        let str_ty = self.stdlib.str().clone().to_type();
        let Some(expr) = type_expr else {
            return (str_ty, false);
        };
        let ty = self.expr_infer(expr, swallower);
        if matches!(ty, Type::None) {
            return (str_ty, false);
        }
        if is_str_type(&ty) {
            return (self.heap.mk_any_implicit(), true);
        }
        let call_swallower = self.error_swallower();
        let ret = self
            .freeform_call_infer(
                ty,
                &[CallArg::ty(&str_ty, expr.range())],
                &[],
                expr.range(),
                expr.range(),
                None,
                &call_swallower,
            )
            .ty;
        let ret = if ret.is_error() {
            self.heap.mk_any_implicit()
        } else {
            ret.promote(self.stdlib)
        };
        (ret, true)
    }

    fn resolve_nargs(&self, nargs_expr: Option<&Expr>, swallower: &ErrorCollector) -> NargsKind {
        let Some(expr) = nargs_expr else {
            return NargsKind::Single;
        };
        let ty = self.expr_infer(expr, swallower);
        match &ty {
            Type::None => NargsKind::Single,
            Type::Literal(lit) => match &lit.value {
                Lit::Str(s) => match s.as_str() {
                    "?" => NargsKind::Optional,
                    "*" => NargsKind::ZeroOrMore,
                    "+" => NargsKind::OneOrMore,
                    "..." => NargsKind::Remainder,
                    "A..." => NargsKind::Parser,
                    _ => NargsKind::Dynamic,
                },
                Lit::Int(i) => match i.as_i64() {
                    Some(n) if n >= 0 => NargsKind::Count(n as usize),
                    _ => NargsKind::Dynamic,
                },
                _ => NargsKind::Dynamic,
            },
            _ => NargsKind::Dynamic,
        }
    }

    fn infer_default_with_hint(
        &self,
        default_expr: &Expr,
        hint_ty: &Type,
        swallower: &ErrorCollector,
    ) -> Type {
        let hint = HintRef::new(hint_ty, None);
        self.expr_infer_with_hint(default_expr, Some(hint), swallower)
            .promote(self.stdlib)
    }

    /// Returns `(val_ty, explicit_default_ty, combined_field_ty, has_implicit_none)`.
    #[allow(clippy::too_many_arguments)]
    fn compute_field_type(
        &self,
        action: ActionKind,
        elem_ty: &Type,
        has_explicit_type: bool,
        nargs: NargsKind,
        const_ty: &Type,
        resolved_default: ResolvedDefault<'_>,
        parser_default: &ArgparseDefault,
        is_positional: bool,
        is_required: bool,
        swallower: &ErrorCollector,
    ) -> (Type, Option<Type>, Type, bool) {
        let bool_ty = self.stdlib.bool().clone().to_type();
        let int_ty = self.stdlib.int().clone().to_type();
        let list_of = |item: Type| self.stdlib.list(item).to_type();

        let combine_with_default = |val_ty: Type,
                                    resolved_default: ResolvedDefault<'_>,
                                    is_required: bool,
                                    always_default_val: bool,
                                    convert_str_default: bool| {
            if always_default_val {
                return match resolved_default {
                    ResolvedDefault::Explicit(expr) => {
                        let def_ty = self.infer_default_with_hint(expr, &val_ty, swallower);
                        let combined = self.unions(vec![val_ty.clone(), def_ty.clone()]);
                        (val_ty, Some(def_ty), combined, false)
                    }
                    ResolvedDefault::Suppress | ResolvedDefault::ParserDefault => {
                        (val_ty.clone(), None, val_ty, false)
                    }
                };
            }
            if is_required {
                return (val_ty.clone(), None, val_ty, false);
            }
            match resolved_default {
                ResolvedDefault::Suppress => (val_ty.clone(), None, val_ty, false),
                ResolvedDefault::Explicit(expr) => {
                    let def_ty = self.infer_default_with_hint(expr, &val_ty, swallower);
                    let def_ty = if convert_str_default && is_str_type(&def_ty) {
                        elem_ty.clone()
                    } else {
                        def_ty
                    };
                    let combined = self.unions(vec![val_ty.clone(), def_ty.clone()]);
                    (val_ty, Some(def_ty), combined, false)
                }
                ResolvedDefault::ParserDefault => match parser_default {
                    ArgparseDefault::Suppress => (val_ty.clone(), None, val_ty, false),
                    ArgparseDefault::None => {
                        let has_none = !self.may_be_none(&val_ty);
                        let combined = self.unions(vec![val_ty.clone(), Type::None]);
                        (val_ty, None, combined, has_none)
                    }
                    ArgparseDefault::Type(def_ty) => {
                        let combined = self.unions(vec![val_ty.clone(), def_ty.clone()]);
                        (val_ty, None, combined, false)
                    }
                },
            }
        };

        match action {
            ActionKind::NoField => unreachable!("handled before compute_field_type"),
            ActionKind::StoreTrue | ActionKind::StoreFalse => {
                combine_with_default(bool_ty, resolved_default, is_required, true, false)
            }
            ActionKind::BooleanOptional => {
                combine_with_default(bool_ty, resolved_default, is_required, false, false)
            }
            ActionKind::Count => {
                combine_with_default(int_ty, resolved_default, is_required, false, false)
            }
            ActionKind::StoreConst => combine_with_default(
                const_ty.clone(),
                resolved_default,
                is_required,
                false,
                false,
            ),
            ActionKind::Append => {
                let item_ty = match nargs {
                    NargsKind::Single => elem_ty.clone(),
                    NargsKind::Optional => self.unions(vec![elem_ty.clone(), const_ty.clone()]),
                    NargsKind::ZeroOrMore
                    | NargsKind::OneOrMore
                    | NargsKind::Remainder
                    | NargsKind::Parser
                    | NargsKind::Count(_) => list_of(elem_ty.clone()),
                    NargsKind::Dynamic => self.heap.mk_any_implicit(),
                };
                combine_with_default(
                    list_of(item_ty),
                    resolved_default,
                    is_required,
                    false,
                    false,
                )
            }
            ActionKind::Extend => {
                let item_ty = match nargs {
                    NargsKind::Dynamic => self.heap.mk_any_implicit(),
                    _ => elem_ty.clone(),
                };
                combine_with_default(
                    list_of(item_ty),
                    resolved_default,
                    is_required,
                    false,
                    false,
                )
            }
            ActionKind::AppendConst => combine_with_default(
                list_of(const_ty.clone()),
                resolved_default,
                is_required,
                false,
                false,
            ),
            ActionKind::Store => {
                let val_ty = match nargs {
                    NargsKind::Single => elem_ty.clone(),
                    NargsKind::Optional if is_positional => elem_ty.clone(),
                    NargsKind::Optional => self.unions(vec![elem_ty.clone(), const_ty.clone()]),
                    NargsKind::ZeroOrMore
                    | NargsKind::OneOrMore
                    | NargsKind::Remainder
                    | NargsKind::Parser
                    | NargsKind::Count(_) => list_of(elem_ty.clone()),
                    NargsKind::Dynamic => self.heap.mk_any_implicit(),
                };
                let convert_str_default =
                    has_explicit_type && matches!(nargs, NargsKind::Single | NargsKind::Optional);
                if is_positional {
                    match nargs {
                        NargsKind::Single
                        | NargsKind::OneOrMore
                        | NargsKind::Parser
                        | NargsKind::Count(1..) => (val_ty.clone(), None, val_ty, false),
                        NargsKind::ZeroOrMore | NargsKind::Remainder | NargsKind::Count(0) => {
                            combine_with_default(val_ty, resolved_default, false, true, false)
                        }
                        NargsKind::Optional | NargsKind::Dynamic => combine_with_default(
                            val_ty,
                            resolved_default,
                            false,
                            false,
                            convert_str_default,
                        ),
                    }
                } else {
                    combine_with_default(
                        val_ty,
                        resolved_default,
                        is_required,
                        false,
                        convert_str_default,
                    )
                }
            }
            ActionKind::Custom => {
                let any = self.heap.mk_any_implicit();
                (any.clone(), None, any, false)
            }
        }
    }

    fn apply_set_defaults(&self, mut schema: ArgparseSchema, args: &Arguments) -> Type {
        let swallower = self.error_swallower();
        if args.keywords.iter().any(|kw| kw.arg.is_none()) {
            schema.completeness = SchemaCompleteness::Partial;
        }
        for kw in &args.keywords {
            let Some(arg) = &kw.arg else {
                continue;
            };
            let v_ty = self.expr_infer(&kw.value, &swallower).promote(self.stdlib);
            if let Some((_, existing)) = schema.fields.iter_mut().find(|(n, _)| *n == arg.id) {
                if existing.has_implicit_none && !self.may_be_none(&v_ty) {
                    let without_none = self.narrow_is_not(&existing.ty, &Type::None);
                    existing.ty = self.unions(vec![without_none, v_ty]);
                    existing.has_implicit_none = false;
                } else {
                    existing.ty = self.unions(vec![existing.ty.clone(), v_ty.clone()]);
                    existing.has_implicit_none = existing.has_implicit_none && v_ty.is_none();
                }
            } else {
                let is_none = v_ty.is_none();
                schema
                    .fields
                    .push((arg.id.clone(), ArgparseField::new(v_ty, is_none)));
            }
        }
        schema.to_type()
    }

    fn apply_add_subparsers(&self, schema: ArgparseSchema, args: &Arguments) -> Type {
        let mut updated = schema.as_partial();
        let swallower = self.error_swallower();
        if let Some(dest_expr) = find_keyword(args, "dest") {
            let ty = self.expr_infer(dest_expr, &swallower);
            if let Some(s) = literal_str(&ty)
                && s != SUPPRESS_SENTINEL
            {
                let is_required = find_keyword(args, "required")
                    .is_some_and(|e| literal_bool(&self.expr_infer(e, &swallower)) == Some(true));
                let str_ty = self.stdlib.str().clone().to_type();
                let field_ty = if is_required {
                    str_ty
                } else {
                    self.unions(vec![str_ty, Type::None])
                };
                updated.set_field(Name::new(s), ArgparseField::new(field_ty, !is_required));
            }
        }
        updated.to_type()
    }
}
