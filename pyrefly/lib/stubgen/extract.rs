/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! Extracts stub declarations from a type-checked module.
//!
//! Walks the module's AST in source order and uses solved answers to resolve
//! types for each declaration.

use std::collections::BTreeSet;
use std::collections::HashMap;
use std::collections::HashSet;

use pyrefly_build::handle::Handle;
use pyrefly_graph::index::Idx;
use pyrefly_python::ast::Ast;
use pyrefly_python::module::Module;
use pyrefly_python::short_identifier::ShortIdentifier;
use pyrefly_python::sys_info::SysInfo;
use pyrefly_types::callable::Param;
use pyrefly_types::callable::Params;
use pyrefly_types::callable::Required;
use pyrefly_types::env::TypeEnv;
use pyrefly_types::types::Type;
use ruff_python_ast::BoolOp;
use ruff_python_ast::CmpOp;
use ruff_python_ast::Expr;
use ruff_python_ast::ExprBooleanLiteral;
use ruff_python_ast::ExprList;
use ruff_python_ast::ExprName;
use ruff_python_ast::ExprSet;
use ruff_python_ast::ExprTuple;
use ruff_python_ast::Operator;
use ruff_python_ast::Stmt;
use ruff_python_ast::StmtClassDef;
use ruff_python_ast::StmtFunctionDef;
use ruff_python_ast::StmtIf;
use ruff_python_ast::UnaryOp;
use ruff_python_ast::name::Name;
use ruff_text_size::Ranged;
use ruff_text_size::TextRange;
use starlark_map::Hashed;

use crate::alt::answers::Answers;
use crate::annotation::format_annotation;
use crate::binding::binding::Binding;
use crate::binding::binding::Key;
use crate::binding::binding::KeyClassField;
use crate::binding::binding::KeyClassMetadata;
use crate::binding::binding::KeyClassSynthesizedFields;
use crate::binding::binding::KeyDecoratedFunction;
use crate::binding::bindings::Bindings;
use crate::export::definitions::Definitions;
use crate::export::definitions::DunderAllEntry;
use crate::export::definitions::DunderAllKind;
use crate::state::state::Transaction;

/// A single module's stub content, in source order.
pub(crate) struct ModuleStub {
    pub(crate) items: Vec<StubItem>,
    /// Whether any item uses `Incomplete` (so we know whether to
    /// emit `from _typeshed import Incomplete`).
    pub(crate) uses_incomplete: bool,
    /// Names used by generated annotations that must be imported from `typing`.
    pub(crate) typing_imports: BTreeSet<&'static str>,
}

pub(crate) enum StubItem {
    Import(StubImport),
    Function(StubFunction),
    Class(StubClass),
    Variable(StubVariable),
    TypeAlias(StubTypeAlias),
    If(StubIf),
}

pub struct StubIf {
    pub test: String,
    pub body: Vec<StubItem>,
    pub elifs: Vec<(String, Vec<StubItem>)>,
    pub else_body: Option<Vec<StubItem>>,
}

pub(crate) struct StubImport {
    pub(crate) text: String,
    pub(crate) is_future: bool,
}

pub(crate) struct StubFunction {
    pub(crate) name: String,
    pub(crate) is_async: bool,
    pub(crate) type_params: Option<String>,
    pub(crate) decorators: Vec<String>,
    pub(crate) params: Vec<StubParam>,
    pub(crate) return_type: Option<String>,
    pub(crate) docstring: Option<String>,
}

pub(crate) struct StubParam {
    pub(crate) prefix: &'static str,
    pub(crate) name: String,
    pub(crate) annotation: Option<String>,
    pub(crate) default: Option<String>,
}

pub(crate) struct StubClass {
    pub(crate) name: String,
    pub(crate) type_params: Option<String>,
    pub(crate) bases: String,
    pub(crate) decorators: Vec<String>,
    pub(crate) body: Vec<StubItem>,
    pub(crate) docstring: Option<String>,
}

pub(crate) struct StubVariable {
    pub(crate) name: String,
    pub(crate) annotation: Option<String>,
    pub(crate) value: Option<String>,
}

pub(crate) struct StubTypeAlias {
    /// e.g. `type Vector = list[float]`.
    pub(crate) text: String,
}

/// Configuration for stub extraction.
pub(crate) struct ExtractConfig {
    pub(crate) include_private: bool,
    pub(crate) include_docstrings: bool,
}

/// Extract a `ModuleStub` from a type-checked module.
pub(crate) fn extract_module_stub(
    transaction: &Transaction,
    handle: &Handle,
    config: &ExtractConfig,
) -> Option<ModuleStub> {
    let answers = transaction.get_answers(handle)?;
    let bindings = answers.bindings();
    let ast = transaction.get_ast(handle)?;
    let module_info = transaction.get_module_info(handle)?;

    let function_map: HashMap<TextRange, Idx<KeyDecoratedFunction>> = bindings
        .keys::<KeyDecoratedFunction>()
        .map(|idx| (bindings.idx_to_key(idx).range(), idx))
        .collect();

    let dunder_all = resolve_dunder_all(&ast.body, &module_info);
    let type_env = transaction.type_env(handle);

    let mut ctx = ExtractionContext {
        answers: &answers,
        type_env: &type_env,
        module_info: &module_info,
        config,
        uses_incomplete: false,
        typing_imports: BTreeSet::new(),
        function_map: &function_map,
        dunder_all: &dunder_all,
    };

    let items = extract_stmts(&ast.body, &mut ctx, false, false);

    Some(ModuleStub {
        items,
        uses_incomplete: ctx.uses_incomplete,
        typing_imports: ctx.typing_imports,
    })
}

struct ExtractionContext<'a> {
    answers: &'a Answers,
    type_env: &'a dyn TypeEnv,
    module_info: &'a Module,
    config: &'a ExtractConfig,
    uses_incomplete: bool,
    typing_imports: BTreeSet<&'static str>,
    function_map: &'a HashMap<TextRange, Idx<KeyDecoratedFunction>>,
    /// When `__all__` is explicitly defined, only these names are exported
    /// at module level. `None` means no explicit `__all__` — use convention.
    dunder_all: &'a Option<HashSet<Name>>,
}

impl ExtractionContext<'_> {
    fn bindings(&self) -> &Bindings {
        self.answers.bindings()
    }
}

fn extract_stmts(
    stmts: &[Stmt],
    ctx: &mut ExtractionContext,
    in_class: bool,
    in_enum: bool,
) -> Vec<StubItem> {
    let mut items = Vec::new();
    let overloaded = collect_overloaded_names(stmts);

    for stmt in stmts {
        if is_overload_impl(stmt, &overloaded) {
            continue;
        }

        match stmt {
            Stmt::FunctionDef(func_def) => {
                if let Some(item) = extract_function(func_def, ctx, in_class) {
                    items.push(StubItem::Function(item));
                }
            }
            Stmt::ClassDef(class_def) => {
                if let Some(item) = extract_class(class_def, ctx) {
                    items.push(StubItem::Class(item));
                }
            }
            Stmt::Import(import) => {
                let text = source_text(ctx.module_info, import.range()).to_owned();
                items.push(StubItem::Import(StubImport {
                    text,
                    is_future: false,
                }));
            }
            Stmt::ImportFrom(import) => {
                let text = source_text(ctx.module_info, import.range()).to_owned();
                let is_future = import.level == 0
                    && import
                        .module
                        .as_ref()
                        .is_some_and(|module| module.id == "__future__");
                items.push(StubItem::Import(StubImport { text, is_future }));
            }
            Stmt::AnnAssign(ann_assign) => {
                if let Some(item) = extract_ann_assign(ann_assign, ctx, in_class) {
                    items.push(StubItem::Variable(item));
                }
            }
            Stmt::Assign(assign) => {
                // TypeVar/NamedTuple/TypedDict calls and old-style type aliases
                // (e.g. `X = List[int]`, `X = int | str`) are preserved verbatim.
                if is_type_constructor_or_alias(assign) {
                    if let [Expr::Name(n)] = assign.targets.as_slice()
                        && !should_include_name(n.id.as_str(), ctx.config, in_class, ctx.dunder_all)
                    {
                        continue;
                    }
                    let text = source_text(ctx.module_info, assign.range()).to_owned();
                    items.push(StubItem::TypeAlias(StubTypeAlias { text }));
                } else {
                    for item in extract_assign(assign, ctx, in_class, in_enum) {
                        items.push(StubItem::Variable(item));
                    }
                }
            }
            Stmt::TypeAlias(type_alias) => {
                if let Expr::Name(n) = type_alias.name.as_ref()
                    && !should_include_name(n.id.as_str(), ctx.config, in_class, ctx.dunder_all)
                {
                    continue;
                }
                let text = source_text(ctx.module_info, type_alias.range()).to_owned();
                items.push(StubItem::TypeAlias(StubTypeAlias { text }));
            }
            Stmt::If(if_stmt) => {
                items.extend(extract_if(if_stmt, ctx, in_class, in_enum));
            }
            Stmt::Try(try_stmt) => {
                items.extend(extract_stmts(&try_stmt.body, ctx, in_class, in_enum));
            }
            _ => {}
        }
    }

    items
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CondPrec {
    Atom,
    And,
    Or,
}

struct SysInfoCond {
    text: String,
    prec: CondPrec,
    simplified: bool,
}

enum ConditionKind {
    AlwaysTrue,
    AlwaysFalse,
    SysInfo(SysInfoCond),
    Unknown,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PureSysInfo {
    Static,
    DependsOnSysInfo,
    NotPure,
}

impl PureSysInfo {
    fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::NotPure, _) | (_, Self::NotPure) => Self::NotPure,
            (Self::DependsOnSysInfo, _) | (_, Self::DependsOnSysInfo) => Self::DependsOnSysInfo,
            (Self::Static, Self::Static) => Self::Static,
        }
    }
}

fn is_type_checking_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Name(name) => SysInfo::is_type_checking_constant_name(name.id()),
        Expr::Attribute(attr) => {
            attr.value.is_name_expr() && SysInfo::is_type_checking_constant_name(attr.attr.as_str())
        }
        _ => false,
    }
}

fn check_pure_sys_info(expr: &Expr) -> PureSysInfo {
    match expr {
        Expr::Attribute(attr) => {
            if let Expr::Name(name) = attr.value.as_ref()
                && ((name.id == "sys" && matches!(attr.attr.as_str(), "version_info" | "platform"))
                    || (name.id == "os" && attr.attr.as_str() == "name"))
            {
                return PureSysInfo::DependsOnSysInfo;
            }
            match check_pure_sys_info(&attr.value) {
                PureSysInfo::DependsOnSysInfo => PureSysInfo::DependsOnSysInfo,
                _ => PureSysInfo::NotPure,
            }
        }
        Expr::Subscript(sub) => {
            check_pure_sys_info(&sub.value).combine(check_pure_sys_info(&sub.slice))
        }
        Expr::Slice(slice) => [
            slice.lower.as_deref(),
            slice.upper.as_deref(),
            slice.step.as_deref(),
        ]
        .into_iter()
        .flatten()
        .fold(PureSysInfo::Static, |acc, part| {
            acc.combine(check_pure_sys_info(part))
        }),
        Expr::Call(call) => {
            if let Expr::Attribute(attr) = call.func.as_ref()
                && attr.attr.as_str() == "startswith"
                && call.arguments.keywords.is_empty()
                && !call.arguments.args.is_empty()
                && check_pure_sys_info(&attr.value) == PureSysInfo::DependsOnSysInfo
            {
                call.arguments
                    .args
                    .iter()
                    .fold(PureSysInfo::DependsOnSysInfo, |acc, arg| {
                        acc.combine(check_pure_sys_info(arg))
                    })
            } else {
                PureSysInfo::NotPure
            }
        }
        Expr::Compare(cmp) => cmp.operands.iter().fold(PureSysInfo::Static, |acc, e| {
            acc.combine(check_pure_sys_info(e))
        }),
        Expr::Tuple(ExprTuple { elts, .. })
        | Expr::List(ExprList { elts, .. })
        | Expr::Set(ExprSet { elts, .. }) => elts.iter().fold(PureSysInfo::Static, |acc, e| {
            acc.combine(check_pure_sys_info(e))
        }),
        Expr::NumberLiteral(_)
        | Expr::StringLiteral(_)
        | Expr::BooleanLiteral(_)
        | Expr::NoneLiteral(_) => PureSysInfo::Static,
        Expr::UnaryOp(u)
            if matches!(u.op, UnaryOp::USub | UnaryOp::UAdd)
                && matches!(u.operand.as_ref(), Expr::NumberLiteral(_)) =>
        {
            PureSysInfo::Static
        }
        _ => PureSysInfo::NotPure,
    }
}

/// Classify a conditional test for stub emission, treating `TYPE_CHECKING` as
/// `True` and preserving pure `sys.version_info` / `sys.platform` / `os.name`
/// checks.
fn classify_condition(expr: &Expr, module_info: &Module) -> ConditionKind {
    if is_type_checking_expr(expr) {
        return ConditionKind::AlwaysTrue;
    }
    if let Expr::Compare(cmp) = expr
        && cmp.ops.len() == 1
        && cmp.operands.len() == 2
    {
        let bool_val = match (cmp.first_operand(), cmp.second_operand()) {
            (a, Expr::BooleanLiteral(ExprBooleanLiteral { value, .. }))
                if is_type_checking_expr(a) =>
            {
                Some(*value)
            }
            (Expr::BooleanLiteral(ExprBooleanLiteral { value, .. }), b)
                if is_type_checking_expr(b) =>
            {
                Some(*value)
            }
            _ => None,
        };
        if let Some(val) = bool_val {
            match cmp.ops[0] {
                CmpOp::Eq | CmpOp::Is => {
                    return if val {
                        ConditionKind::AlwaysTrue
                    } else {
                        ConditionKind::AlwaysFalse
                    };
                }
                CmpOp::NotEq | CmpOp::IsNot => {
                    return if val {
                        ConditionKind::AlwaysFalse
                    } else {
                        ConditionKind::AlwaysTrue
                    };
                }
                _ => {}
            }
        }
    }
    match expr {
        Expr::UnaryOp(u) if u.op == UnaryOp::Not => {
            match classify_condition(&u.operand, module_info) {
                ConditionKind::AlwaysTrue => ConditionKind::AlwaysFalse,
                ConditionKind::AlwaysFalse => ConditionKind::AlwaysTrue,
                ConditionKind::SysInfo(inner) => {
                    let text = if !inner.simplified {
                        expr_source_text(module_info, expr.range())
                    } else if inner.prec != CondPrec::Atom {
                        format!("not ({})", inner.text)
                    } else {
                        format!("not {}", inner.text)
                    };
                    ConditionKind::SysInfo(SysInfoCond {
                        text,
                        prec: CondPrec::Atom,
                        simplified: inner.simplified,
                    })
                }
                ConditionKind::Unknown => ConditionKind::Unknown,
            }
        }
        Expr::BoolOp(bool_op) => {
            let is_and = bool_op.op == BoolOp::And;
            let mut remaining = Vec::new();
            let mut dropped_any = false;
            let mut any_simplified = false;

            for value in &bool_op.values {
                match classify_condition(value, module_info) {
                    ConditionKind::AlwaysFalse if is_and => return ConditionKind::AlwaysFalse,
                    ConditionKind::AlwaysTrue if !is_and => return ConditionKind::AlwaysTrue,
                    ConditionKind::AlwaysTrue | ConditionKind::AlwaysFalse => {
                        dropped_any = true;
                    }
                    ConditionKind::SysInfo(cond) => {
                        any_simplified |= cond.simplified;
                        remaining.push(Some(cond));
                    }
                    ConditionKind::Unknown => {
                        remaining.push(None);
                    }
                }
            }

            if remaining.is_empty() {
                return if is_and {
                    ConditionKind::AlwaysTrue
                } else {
                    ConditionKind::AlwaysFalse
                };
            }

            let mut sys_conds = Vec::with_capacity(remaining.len());
            for item in remaining {
                let Some(cond) = item else {
                    return ConditionKind::Unknown;
                };
                sys_conds.push(cond);
            }

            let prec = if is_and { CondPrec::And } else { CondPrec::Or };
            if !dropped_any && !any_simplified {
                return ConditionKind::SysInfo(SysInfoCond {
                    text: expr_source_text(module_info, expr.range()),
                    prec,
                    simplified: false,
                });
            }
            if sys_conds.len() == 1
                && let Some(mut only) = sys_conds.pop()
            {
                only.simplified = true;
                return ConditionKind::SysInfo(only);
            }

            let sep = if is_and { " and " } else { " or " };
            let joined = sys_conds
                .into_iter()
                .map(|c| {
                    if is_and && c.prec == CondPrec::Or {
                        format!("({})", c.text)
                    } else {
                        c.text
                    }
                })
                .collect::<Vec<_>>()
                .join(sep);
            let text = if joined.contains('\n') {
                format!("({joined})")
            } else {
                joined
            };
            ConditionKind::SysInfo(SysInfoCond {
                text,
                prec,
                simplified: true,
            })
        }
        _ => {
            if check_pure_sys_info(expr) == PureSysInfo::DependsOnSysInfo {
                ConditionKind::SysInfo(SysInfoCond {
                    text: expr_source_text(module_info, expr.range()),
                    prec: CondPrec::Atom,
                    simplified: false,
                })
            } else {
                ConditionKind::Unknown
            }
        }
    }
}

fn extract_if(
    if_stmt: &StmtIf,
    ctx: &mut ExtractionContext,
    in_class: bool,
    in_enum: bool,
) -> Vec<StubItem> {
    let mut kept_branches: Vec<(String, Vec<StubItem>)> = Vec::new();
    let mut else_body: Option<Vec<StubItem>> = None;

    for (_, test, body) in Ast::if_branches(if_stmt) {
        match test {
            Some(test_expr) => match classify_condition(test_expr, ctx.module_info) {
                ConditionKind::AlwaysTrue => {
                    let extracted = extract_stmts(body, ctx, in_class, in_enum);
                    if kept_branches.is_empty() {
                        return extracted;
                    }
                    else_body = Some(extracted);
                    break;
                }
                ConditionKind::AlwaysFalse => continue,
                ConditionKind::SysInfo(cond) => {
                    let extracted = extract_stmts(body, ctx, in_class, in_enum);
                    kept_branches.push((cond.text, extracted));
                }
                ConditionKind::Unknown => break,
            },
            None => {
                let extracted = extract_stmts(body, ctx, in_class, in_enum);
                if kept_branches.is_empty() {
                    return extracted;
                }
                else_body = Some(extracted);
                break;
            }
        }
    }

    if else_body.as_ref().is_some_and(Vec::is_empty) {
        else_body = None;
    }
    if else_body.is_none() {
        while kept_branches
            .last()
            .is_some_and(|(_, body)| body.is_empty())
        {
            kept_branches.pop();
        }
    }

    let mut branches = kept_branches.into_iter();
    let Some((test, body)) = branches.next() else {
        return Vec::new();
    };
    let elifs = branches.collect();

    vec![StubItem::If(StubIf {
        test,
        body,
        elifs,
        else_body,
    })]
}

fn extract_function(
    func_def: &StmtFunctionDef,
    ctx: &mut ExtractionContext,
    in_class: bool,
) -> Option<StubFunction> {
    let name = func_def.name.id.as_str();
    if !should_include_name(name, ctx.config, in_class, ctx.dunder_all) {
        return None;
    }

    let decorated = ctx.function_map.get(&func_def.name.range()).copied();

    let decorators: Vec<String> = func_def
        .decorator_list
        .iter()
        .map(|d| format!("@{}", source_text(ctx.module_info, d.expression.range())))
        .collect();

    let params = extract_params(func_def, decorated, ctx);
    let return_type = extract_return_type(func_def, decorated, ctx);
    let docstring = if ctx.config.include_docstrings {
        extract_docstring(&func_def.body)
    } else {
        None
    };

    // Extract PEP 695 type parameters (e.g. `def foo[T](...)`).
    let type_params = func_def
        .type_params
        .as_ref()
        .map(|tp| source_text(ctx.module_info, tp.range()).to_owned());

    // An `async def` that yields is an async generator: calling it returns an
    // `AsyncGenerator`, not a coroutine. A stub drops the body (and its
    // `yield`), so emitting `async def` would mistype the call as
    // `Coroutine[..., AsyncGenerator[...]]`. Follow the typeshed convention and
    // emit a plain `def` returning the async-generator type.
    let is_async = func_def.is_async && !Ast::body_contains_yield(&func_def.body);

    Some(StubFunction {
        name: name.to_owned(),
        is_async,
        type_params,
        decorators,
        params,
        return_type,
        docstring,
    })
}

/// Enrich parameters with inferred types where source annotations are missing.
fn extract_params(
    func_def: &StmtFunctionDef,
    decorated: Option<Idx<KeyDecoratedFunction>>,
    ctx: &mut ExtractionContext,
) -> Vec<StubParam> {
    let ast_params = &func_def.parameters;
    let mut result = Vec::new();

    let undecorated = decorated.map(|idx| {
        let idx = ctx.bindings().get(idx).undecorated_idx;
        ctx.answers
            .get_idx(idx)
            .expect("decorated function must have an undecorated answer")
    });
    let resolved_map: HashMap<&str, &Param> = undecorated
        .map(|d| {
            d.params
                .iter()
                .filter_map(|p| p.name().map(|n| (n.as_str(), p)))
                .collect()
        })
        .unwrap_or_default();

    for pwd in &ast_params.posonlyargs {
        result.push(make_param(
            "",
            &pwd.parameter.name.id,
            pwd.parameter.annotation.as_deref(),
            pwd.default.as_deref(),
            resolved_map.get(pwd.parameter.name.id.as_str()).copied(),
            ctx,
        ));
    }
    if !ast_params.posonlyargs.is_empty() {
        result.push(StubParam {
            prefix: "",
            name: "/".to_owned(),
            annotation: None,
            default: None,
        });
    }

    for pwd in &ast_params.args {
        result.push(make_param(
            "",
            &pwd.parameter.name.id,
            pwd.parameter.annotation.as_deref(),
            pwd.default.as_deref(),
            resolved_map.get(pwd.parameter.name.id.as_str()).copied(),
            ctx,
        ));
    }

    if let Some(vararg) = &ast_params.vararg {
        result.push(make_param(
            "*",
            &vararg.name.id,
            vararg.annotation.as_deref(),
            None,
            resolved_map.get(vararg.name.id.as_str()).copied(),
            ctx,
        ));
    } else if !ast_params.kwonlyargs.is_empty() {
        result.push(StubParam {
            prefix: "",
            name: "*".to_owned(),
            annotation: None,
            default: None,
        });
    }

    for pwd in &ast_params.kwonlyargs {
        result.push(make_param(
            "",
            &pwd.parameter.name.id,
            pwd.parameter.annotation.as_deref(),
            pwd.default.as_deref(),
            resolved_map.get(pwd.parameter.name.id.as_str()).copied(),
            ctx,
        ));
    }

    if let Some(kwarg) = &ast_params.kwarg {
        result.push(make_param(
            "**",
            &kwarg.name.id,
            kwarg.annotation.as_deref(),
            None,
            resolved_map.get(kwarg.name.id.as_str()).copied(),
            ctx,
        ));
    }

    result
}

/// Prefer source annotation, fall back to inferred type from the binding system.
fn make_param(
    prefix: &'static str,
    name: &Name,
    source_annotation: Option<&Expr>,
    default: Option<&Expr>,
    resolved: Option<&Param>,
    ctx: &mut ExtractionContext,
) -> StubParam {
    let annotation = if let Some(ann_expr) = source_annotation {
        Some(expr_source_text(ctx.module_info, ann_expr.range()))
    } else if let Some(param) = resolved {
        format_param_type(param, ctx)
    } else {
        None
    };

    let default_str = default.map(|d| format_default(d, ctx.module_info));

    StubParam {
        prefix,
        name: name.to_string(),
        annotation,
        default: default_str,
    }
}

/// Format a `Param`'s type for use in a stub, or return `None` for
/// `self`/`cls` parameters and unresolvable types.
fn format_param_type(param: &Param, ctx: &mut ExtractionContext) -> Option<String> {
    let ty = param.as_type();
    if let Some(name) = param.name()
        && (name == "self" || name == "cls")
    {
        return None;
    }
    format_type(ty, ctx)
}

/// Returns `Incomplete` for Any and unresolvable types.
fn format_type(ty: &Type, ctx: &mut ExtractionContext) -> Option<String> {
    Some(format_annotation(
        ctx.type_env,
        ty,
        &mut ctx.typing_imports,
        &mut ctx.uses_incomplete,
    ))
}

/// Uses source text for simple literals, `...` for everything else.
fn format_default(expr: &Expr, module_info: &Module) -> String {
    match expr {
        Expr::NoneLiteral(_) => "None".to_owned(),
        Expr::BooleanLiteral(b) => {
            if b.value {
                "True".to_owned()
            } else {
                "False".to_owned()
            }
        }
        Expr::NumberLiteral(_) | Expr::StringLiteral(_) | Expr::BytesLiteral(_) => {
            expr_source_text(module_info, expr.range())
        }
        Expr::UnaryOp(u) => {
            if matches!(u.op, ruff_python_ast::UnaryOp::USub)
                && matches!(u.operand.as_ref(), Expr::NumberLiteral(_))
            {
                expr_source_text(module_info, expr.range())
            } else {
                "...".to_owned()
            }
        }
        Expr::Tuple(t) if t.elts.is_empty() => "()".to_owned(),
        Expr::EllipsisLiteral(_) => "...".to_owned(),
        _ => "...".to_owned(),
    }
}

/// Prefer source annotation, fall back to inferred return type.
fn extract_return_type(
    func_def: &StmtFunctionDef,
    decorated: Option<Idx<KeyDecoratedFunction>>,
    ctx: &mut ExtractionContext,
) -> Option<String> {
    if let Some(returns) = &func_def.returns {
        let expr: &Expr = returns;
        return Some(expr_source_text(ctx.module_info, expr.range()));
    }

    if decorated.is_some() {
        let short_id = ShortIdentifier::new(&func_def.name);
        let ret_key = Key::ReturnType(short_id);
        if let Some(idx) = ctx
            .bindings()
            .key_to_idx_hashed_opt(starlark_map::Hashed::new(&ret_key))
            && let Some(ty) = ctx.answers.get_type_at(idx)
        {
            return format_type(&ty, ctx);
        }
    }

    None
}

/// Names already represented as variables in the extracted class body.
fn stub_class_level_variable_names(body: &[StubItem]) -> HashSet<&str> {
    let mut out = HashSet::new();
    collect_stub_variable_names(body, &mut out);
    out
}

fn collect_stub_variable_names<'a>(items: &'a [StubItem], out: &mut HashSet<&'a str>) {
    for item in items {
        match item {
            StubItem::Variable(v) => {
                out.insert(v.name.as_str());
            }
            StubItem::If(if_stmt) => {
                collect_stub_variable_names(&if_stmt.body, out);
                for (_, branch_body) in &if_stmt.elifs {
                    collect_stub_variable_names(branch_body, out);
                }
                if let Some(else_body) = &if_stmt.else_body {
                    collect_stub_variable_names(else_body, out);
                }
            }
            _ => {}
        }
    }
}

fn has_explicit_init(items: &[StubItem]) -> bool {
    items.iter().any(|item| match item {
        StubItem::Function(f) => f.name == "__init__",
        StubItem::If(if_stmt) => {
            has_explicit_init(&if_stmt.body)
                || if_stmt.elifs.iter().any(|(_, b)| has_explicit_init(b))
                || if_stmt.else_body.as_deref().is_some_and(has_explicit_init)
        }
        _ => false,
    })
}

/// Instance attributes inferred from methods (e.g. `self.name` in `__init__`) that
/// are not already declared in the class body, materialized as stub `name: T` lines.
///
/// Emitted in alphabetical order by field name (stable regardless of map / inference order).
fn extract_instance_attr_stubs_from_class_fields(
    class_def: &StmtClassDef,
    class_body: &[StubItem],
    ctx: &mut ExtractionContext,
) -> Vec<StubVariable> {
    let answers = ctx.answers;
    let bindings = answers.bindings();
    let Some(def_index) = bindings.class_def_index(class_def) else {
        return Vec::new();
    };
    let already = stub_class_level_variable_names(class_body);
    let class_fields = match bindings.get_class_fields(def_index) {
        Some(f) => f,
        None => return Vec::new(),
    };

    let mut out = Vec::new();
    for (name, _) in class_fields.iter() {
        if already.contains(name.as_str()) {
            continue;
        }
        if !should_include_name(name.as_str(), ctx.config, true, ctx.dunder_all) {
            continue;
        }
        let key = KeyClassField(def_index, name.clone());
        let Some(field_idx) = bindings.key_to_idx_hashed_opt(Hashed::new(&key)) else {
            continue;
        };
        let Some(field) = answers.get_idx(field_idx) else {
            continue;
        };
        if !field.is_simple_instance_attribute() {
            continue;
        }
        let Some(ann) = format_type(&field.ty(), ctx) else {
            continue;
        };
        out.push(StubVariable {
            name: name.to_string(),
            annotation: Some(ann),
            value: None,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// Inserts synthesized instance attribute stubs before `__init__` when present,
/// otherwise at the start of the class body.
fn merge_instance_field_stubs(
    synthesized: Vec<StubVariable>,
    mut body: Vec<StubItem>,
) -> Vec<StubItem> {
    if synthesized.is_empty() {
        return body;
    }
    let init_idx = body
        .iter()
        .position(|item| matches!(item, StubItem::Function(f) if f.name == "__init__"));
    let synth: Vec<StubItem> = synthesized.into_iter().map(StubItem::Variable).collect();
    match init_idx {
        Some(i) => {
            body.splice(i..i, synth);
            body
        }
        None => {
            body.splice(0..0, synth);
            body
        }
    }
}

/// Returns `true` when the class is a dataclass or pydantic model, using
/// the resolved `ClassMetadata` from the type checker rather than fragile
/// AST pattern matching on decorator/base-class names.
fn is_dataclass_or_pydantic_model(class_def: &StmtClassDef, ctx: &ExtractionContext) -> bool {
    let Some(def_index) = ctx.bindings().class_def_index(class_def) else {
        return false;
    };
    let key = KeyClassMetadata(def_index);
    let Some(idx) = ctx.bindings().key_to_idx_hashed_opt(Hashed::new(&key)) else {
        return false;
    };
    let Some(metadata) = ctx.answers.get_idx(idx) else {
        return false;
    };
    metadata.dataclass_metadata().is_some() || metadata.is_pydantic_model()
}

/// Returns `true` when the class is an `Enum` (or subclass such as `IntEnum`,
/// `Flag`, etc.), using the resolved `ClassMetadata`. Bare assignments in an
/// enum body are enum members, not class variables, so they must not have
/// inferred annotations or be wrapped in `ClassVar[...]`.
fn is_enum_class(class_def: &StmtClassDef, ctx: &ExtractionContext) -> bool {
    let Some(def_index) = ctx.bindings().class_def_index(class_def) else {
        return false;
    };
    let key = KeyClassMetadata(def_index);
    let Some(idx) = ctx.bindings().key_to_idx_hashed_opt(Hashed::new(&key)) else {
        return false;
    };
    let Some(metadata) = ctx.answers.get_idx(idx) else {
        return false;
    };
    metadata.is_enum()
}

/// Extract a synthesized `__init__` stub for dataclass and pydantic model
/// classes that generate `__init__` at type-check time rather than declaring
/// it in source.
fn extract_synthesized_init_stub(
    class_def: &StmtClassDef,
    ctx: &mut ExtractionContext,
) -> Option<StubFunction> {
    let def_index = ctx.bindings().class_def_index(class_def)?;
    let key = KeyClassSynthesizedFields(def_index);
    let idx = ctx.bindings().key_to_idx_hashed_opt(Hashed::new(&key))?;
    let synth_fields = ctx.answers.get_idx(idx)?;
    let init_field = synth_fields.get(&Name::new("__init__"))?;
    let init_ty = init_field.inner.ty();
    let func = match &init_ty {
        Type::Function(f) => f,
        _ => return None,
    };
    let params = match &func.signature.params {
        Params::List(param_list) => param_list.items(),
        _ => return None,
    };
    Some(StubFunction {
        name: "__init__".to_owned(),
        is_async: false,
        type_params: None,
        decorators: Vec::new(),
        params: synthesized_params_to_stub(params, ctx),
        return_type: Some("None".to_owned()),
        docstring: None,
    })
}

/// Convert resolved `Param`s from a synthesized method into `StubParam`s.
fn synthesized_params_to_stub(params: &[Param], ctx: &mut ExtractionContext) -> Vec<StubParam> {
    let mut result = Vec::new();
    let mut seen_kwonly = false;
    let mut seen_posonly = false;
    let has_varargs = params.iter().any(|p| matches!(p, Param::Varargs(..)));
    for param in params {
        if seen_posonly && !matches!(param, Param::PosOnly(..)) {
            result.push(StubParam {
                prefix: "",
                name: "/".to_owned(),
                annotation: None,
                default: None,
            });
            seen_posonly = false;
        }
        match param {
            Param::PosOnly(..) => {
                seen_posonly = true;
                result.push(StubParam {
                    prefix: "",
                    name: param.name().map_or("_".to_owned(), |n| n.to_string()),
                    annotation: format_param_type(param, ctx),
                    default: required_to_default(param),
                });
            }
            Param::Pos(name, ..) => {
                result.push(StubParam {
                    prefix: "",
                    name: name.to_string(),
                    annotation: format_param_type(param, ctx),
                    default: required_to_default(param),
                });
            }
            Param::Varargs(..) => {
                result.push(StubParam {
                    prefix: "*",
                    name: param.name().map_or("args".to_owned(), |n| n.to_string()),
                    annotation: format_param_type(param, ctx),
                    default: None,
                });
            }
            Param::KwOnly(name, ..) => {
                if !seen_kwonly && !has_varargs {
                    result.push(StubParam {
                        prefix: "",
                        name: "*".to_owned(),
                        annotation: None,
                        default: None,
                    });
                }
                seen_kwonly = true;
                result.push(StubParam {
                    prefix: "",
                    name: name.to_string(),
                    annotation: format_param_type(param, ctx),
                    default: required_to_default(param),
                });
            }
            Param::Kwargs(..) => {
                result.push(StubParam {
                    prefix: "**",
                    name: param.name().map_or("kwargs".to_owned(), |n| n.to_string()),
                    annotation: format_param_type(param, ctx),
                    default: None,
                });
            }
        }
    }
    if seen_posonly {
        result.push(StubParam {
            prefix: "",
            name: "/".to_owned(),
            annotation: None,
            default: None,
        });
    }
    result
}

/// Map a `Param`'s requiredness to a stub default (`= ...` for optional, `None` for required).
fn required_to_default(param: &Param) -> Option<String> {
    let required = match param {
        Param::PosOnly(_, _, r) | Param::Pos(_, _, r) | Param::KwOnly(_, _, r) => r,
        Param::Varargs(..) | Param::Kwargs(..) => return None,
    };
    match required {
        Required::Required => None,
        Required::Optional(_) => Some("...".to_owned()),
    }
}

fn extract_class(class_def: &StmtClassDef, ctx: &mut ExtractionContext) -> Option<StubClass> {
    let name = class_def.name.id.as_str();
    if !should_include_name(name, ctx.config, false, ctx.dunder_all) {
        return None;
    }

    let decorators: Vec<String> = class_def
        .decorator_list
        .iter()
        .map(|d| format!("@{}", source_text(ctx.module_info, d.expression.range())))
        .collect();

    let bases = if let Some(args) = &class_def.arguments {
        let mut parts: Vec<String> = Vec::new();
        for a in &args.args {
            let expr: &Expr = a;
            parts.push(source_text(ctx.module_info, expr.range()).to_owned());
        }
        for kw in &args.keywords {
            let val_expr: &Expr = &kw.value;
            if let Some(arg) = &kw.arg {
                parts.push(format!(
                    "{}={}",
                    arg.as_str(),
                    source_text(ctx.module_info, val_expr.range())
                ));
            } else {
                parts.push(format!(
                    "**{}",
                    source_text(ctx.module_info, val_expr.range())
                ));
            }
        }
        parts.join(", ")
    } else {
        String::new()
    };

    let docstring = if ctx.config.include_docstrings {
        extract_docstring(&class_def.body)
    } else {
        None
    };

    let type_params = class_def
        .type_params
        .as_ref()
        .map(|tp| source_text(ctx.module_info, tp.range()).to_owned());

    let in_enum = is_enum_class(class_def, ctx);
    let mut body = extract_stmts(&class_def.body, ctx, true, in_enum);
    if !has_explicit_init(&body)
        && is_dataclass_or_pydantic_model(class_def, ctx)
        && let Some(init_stub) = extract_synthesized_init_stub(class_def, ctx)
    {
        body.push(StubItem::Function(init_stub));
    }
    let extra = extract_instance_attr_stubs_from_class_fields(class_def, &body, ctx);
    let body = merge_instance_field_stubs(extra, body);

    Some(StubClass {
        name: name.to_owned(),
        type_params,
        bases,
        decorators,
        body,
        docstring,
    })
}

fn extract_ann_assign(
    ann_assign: &ruff_python_ast::StmtAnnAssign,
    ctx: &mut ExtractionContext,
    in_class: bool,
) -> Option<StubVariable> {
    let name_expr = match ann_assign.target.as_ref() {
        Expr::Name(name_expr) => name_expr,
        _ => return None,
    };
    let name = name_expr.id.as_str();
    if !should_include_name(name, ctx.config, in_class, ctx.dunder_all) {
        return None;
    }

    let annotation = expr_source_text(ctx.module_info, ann_assign.annotation.range());

    let def_key = Key::Definition(ShortIdentifier::expr_name(name_expr));
    let is_type_alias = ctx
        .bindings()
        .key_to_idx_hashed_opt(Hashed::new(&def_key))
        .is_some_and(|idx| matches!(ctx.bindings().get(idx), Binding::TypeAlias(_)));
    let value = ann_assign.value.as_deref().and_then(|value| {
        if is_type_alias {
            Some(expr_source_text(ctx.module_info, value.range()))
        } else {
            simple_value_text(value, ctx.module_info)
        }
    });

    Some(StubVariable {
        name: name.to_owned(),
        annotation: Some(annotation),
        value,
    })
}

fn extract_assign(
    assign: &ruff_python_ast::StmtAssign,
    ctx: &mut ExtractionContext,
    in_class: bool,
    in_enum: bool,
) -> Vec<StubVariable> {
    let mut result = Vec::new();

    for target in &assign.targets {
        match target {
            Expr::Name(name_expr)
                if let Some(variable) = extract_assign_name(
                    name_expr,
                    Some(assign.value.as_ref()),
                    ctx,
                    in_class,
                    in_enum,
                ) =>
            {
                result.push(variable);
            }
            Expr::Tuple(_) | Expr::List(_) => {
                Ast::expr_lvalue(target, &mut |name_expr| {
                    if let Some(variable) =
                        extract_assign_name(name_expr, None, ctx, in_class, in_enum)
                    {
                        result.push(variable);
                    }
                });
            }
            _ => {}
        }
    }

    result
}

fn extract_assign_name(
    name_expr: &ExprName,
    assigned_value: Option<&Expr>,
    ctx: &mut ExtractionContext,
    in_class: bool,
    in_enum: bool,
) -> Option<StubVariable> {
    let name = name_expr.id.as_str();

    // Preserve a static `__all__` literal verbatim so the stub keeps the
    // module's re-export semantics (PEP 484): a name imported without a
    // redundant `as` alias is re-exported only if listed in `__all__`.
    // Dropping `__all__` would silently un-export such names. (#3924)
    if !in_class
        && name == "__all__"
        && let Some(assigned_value) = assigned_value
    {
        return dunder_all_value_text(assigned_value, ctx.module_info).map(|value| StubVariable {
            name: "__all__".to_owned(),
            annotation: None,
            value: Some(value),
        });
    }

    if !should_include_name(name, ctx.config, in_class, ctx.dunder_all) {
        return None;
    }

    if in_enum {
        let value = assigned_value.map_or_else(
            || "...".to_owned(),
            |value| format_default(value, ctx.module_info),
        );
        return Some(StubVariable {
            name: name.to_owned(),
            annotation: None,
            value: Some(value),
        });
    }

    let value = assigned_value.and_then(|value| simple_value_text(value, ctx.module_info));
    let def_key = Key::Definition(ShortIdentifier::expr_name(name_expr));
    let mut annotation = ctx
        .bindings()
        .key_to_idx_hashed_opt(Hashed::new(&def_key))
        .and_then(|idx| ctx.answers.get_type_at(idx))
        .and_then(|ty| format_type(&ty, ctx));

    // Keep assignments without inferred types when no literal value is available.
    if annotation.is_none() && value.is_none() {
        ctx.uses_incomplete = true;
        annotation = Some("Incomplete".to_owned());
    }

    // A bare assignment in a class body is an implicit class variable.
    if in_class && let Some(ann) = &annotation {
        ctx.typing_imports.insert("ClassVar");
        annotation = Some(format!("ClassVar[{ann}]"));
    }

    Some(StubVariable {
        name: name.to_owned(),
        annotation,
        value,
    })
}

/// Verbatim text of an `__all__` right-hand side when it's a static list or
/// tuple literal; `None` for computed/dynamic forms we can't safely reproduce.
fn dunder_all_value_text(value: &Expr, module_info: &Module) -> Option<String> {
    match value {
        Expr::List(_) | Expr::Tuple(_) => Some(expr_source_text(module_info, value.range())),
        _ => None,
    }
}

/// Returns `None` for complex expressions.
fn simple_value_text(expr: &Expr, module_info: &Module) -> Option<String> {
    match expr {
        Expr::NoneLiteral(_) => Some("None".to_owned()),
        Expr::BooleanLiteral(b) => Some(if b.value {
            "True".to_owned()
        } else {
            "False".to_owned()
        }),
        Expr::NumberLiteral(_) | Expr::StringLiteral(_) | Expr::BytesLiteral(_) => {
            Some(expr_source_text(module_info, expr.range()))
        }
        Expr::EllipsisLiteral(_) => Some("...".to_owned()),
        _ => None,
    }
}

fn extract_docstring(body: &[Stmt]) -> Option<String> {
    if let Some(Stmt::Expr(expr_stmt)) = body.first()
        && let Expr::StringLiteral(s) = expr_stmt.value.as_ref()
    {
        return Some(format!("\"\"\"{}\"\"\"", s.value));
    }
    None
}

/// Parse `__all__` from the module AST using the existing `Definitions`
/// infrastructure. Returns `Some(names)` when the module explicitly defines
/// `__all__` and it can be statically resolved, `None` otherwise.
fn resolve_dunder_all(body: &[Stmt], module_info: &Module) -> Option<HashSet<Name>> {
    let defs = Definitions::new(
        body,
        module_info.name(),
        module_info.path().is_init(),
        SysInfo::default(),
    );
    if !matches!(defs.dunder_all.kind, DunderAllKind::Specified) {
        return None;
    }
    let mut names = HashSet::new();
    for entry in &defs.dunder_all.entries {
        match entry {
            DunderAllEntry::Name(_, name, _) => {
                names.insert(name.clone());
            }
            DunderAllEntry::Remove(_, name, _) => {
                names.remove(name);
            }
            DunderAllEntry::Module(..) => {
                // Cross module __all__ re-exports require import resolution;
                // fall back to convention-based filtering.
                return None;
            }
        }
    }
    Some(names)
}

fn should_include_name(
    name: &str,
    config: &ExtractConfig,
    in_class: bool,
    dunder_all: &Option<HashSet<Name>>,
) -> bool {
    // At module level with an explicit `__all__`, only export listed names.
    if !in_class && let Some(all_names) = dunder_all {
        return all_names.contains(name);
    }

    // Convention-based filtering when no explicit `__all__` is present.
    // Dunder names are always part of the public protocol.
    if name.starts_with("__") && name.ends_with("__") {
        return true;
    }
    // Double-underscore names are name-mangled in classes but private at module level.
    if name.starts_with("__") && !in_class {
        return false;
    }
    if name.starts_with('_') && !config.include_private {
        return false;
    }
    true
}

/// Matches `@overload`, `@typing.overload`, and `@typing_extensions.overload`.
fn has_overload_decorator(func_def: &StmtFunctionDef) -> bool {
    func_def.decorator_list.iter().any(|d| {
        match &d.expression {
            Expr::Name(name) => name.id.as_str() == "overload",
            Expr::Attribute(attr) => {
                attr.attr.as_str() == "overload"
                    && matches!(&*attr.value, Expr::Name(base) if base.id.as_str() == "typing" || base.id.as_str() == "typing_extensions")
            }
            _ => false,
        }
    })
}

/// Collect function names that have at least one `@overload` variant,
/// so the non-overloaded implementation can be dropped from the stub.
fn collect_overloaded_names(stmts: &[Stmt]) -> HashSet<String> {
    let mut names = HashSet::new();
    for stmt in stmts {
        if let Stmt::FunctionDef(func) = stmt
            && has_overload_decorator(func)
        {
            names.insert(func.name.to_string());
        }
    }
    names
}

fn is_overload_impl(stmt: &Stmt, overloaded: &HashSet<String>) -> bool {
    if let Stmt::FunctionDef(func) = stmt {
        overloaded.contains(func.name.as_str()) && !has_overload_decorator(func)
    } else {
        false
    }
}

/// Returns `true` for calls to type-variable constructors (`TypeVar`,
/// `ParamSpec`, `TypeVarTuple`, `NewType`, `NamedTuple`, `TypedDict`).
fn is_type_constructor_call(value: &Expr) -> bool {
    if let Expr::Call(call) = value
        && let Expr::Name(name) = &*call.func
    {
        return matches!(
            name.id.as_str(),
            "TypeVar" | "ParamSpec" | "TypeVarTuple" | "NewType" | "NamedTuple" | "TypedDict"
        );
    }
    false
}

/// Subscripts (`List[int]`) or union pipes (`int | str`).
/// This is intentionally broad — false positives (e.g. `x = d["key"]`)
/// are benign since they just preserve the assignment verbatim.
fn is_old_style_type_alias(value: &Expr) -> bool {
    match value {
        Expr::Subscript(_) => true,
        Expr::BinOp(op) if op.op == Operator::BitOr => true,
        _ => false,
    }
}

/// Type constructor calls and old-style type aliases are preserved verbatim.
fn is_type_constructor_or_alias(assign: &ruff_python_ast::StmtAssign) -> bool {
    if let [Expr::Name(_)] = assign.targets.as_slice() {
        is_type_constructor_call(&assign.value) || is_old_style_type_alias(&assign.value)
    } else {
        false
    }
}

fn source_text(module_info: &Module, range: TextRange) -> &str {
    module_info.code_at(range)
}

/// Source text for an expression that may span multiple physical lines. The
/// parentheses that make a multi-line expression valid are not part of its AST
/// range, so re-wrap multi-line snippets to keep them valid when emitted on a
/// single logical line in the stub.
fn expr_source_text(module_info: &Module, range: TextRange) -> String {
    let text = source_text(module_info, range);
    if text.contains('\n') {
        format!("({text})")
    } else {
        text.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stubgen::emit::emit_stub;
    use crate::test::util::TestEnv;

    #[test]
    fn test_stubgen_assignments_without_inferred_types() {
        let (state, handle) = TestEnv::one(
            "main",
            "if False:\n    COMPUTED = object()\n    LITERAL = 1\n",
        )
        .to_state();
        let transaction = state.transaction();
        let handle = handle("main");
        let answers = transaction.get_answers(&handle).unwrap();
        let ast = transaction.get_ast(&handle).unwrap();
        let module_info = transaction.get_module_info(&handle).unwrap();
        let type_env = transaction.type_env(&handle);
        let config = ExtractConfig {
            include_private: false,
            include_docstrings: false,
        };
        let Stmt::If(if_stmt) = &ast.body[0] else {
            panic!("Expected an if statement");
        };
        // The binder omits this body. Extract it directly to test missing inferred types.
        for (in_class, expected) in [
            (
                false,
                "from _typeshed import Incomplete\n\nCOMPUTED: Incomplete\nLITERAL = 1\n",
            ),
            (
                true,
                "from typing import ClassVar\nfrom _typeshed import Incomplete\n\nCOMPUTED: ClassVar[Incomplete]\nLITERAL = 1\n",
            ),
        ] {
            let mut ctx = ExtractionContext {
                answers: &answers,
                type_env: &type_env,
                module_info: &module_info,
                config: &config,
                uses_incomplete: false,
                typing_imports: BTreeSet::new(),
                function_map: &HashMap::new(),
                dunder_all: &None,
            };
            let items = extract_stmts(&if_stmt.body, &mut ctx, in_class, false);
            let stub = ModuleStub {
                items,
                uses_incomplete: ctx.uses_incomplete,
                typing_imports: ctx.typing_imports,
            };
            pretty_assertions::assert_str_eq!(expected, emit_stub(&stub));
        }
    }
}
