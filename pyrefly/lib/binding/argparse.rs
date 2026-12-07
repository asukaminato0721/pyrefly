/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! Binding-time recognition of `argparse.ArgumentParser` in-place mutations and escapes.

use ruff_python_ast::Arguments;
use ruff_python_ast::Expr;
use ruff_python_ast::Stmt;
use ruff_python_ast::name::Name;
use ruff_python_ast::visitor::Visitor;
use ruff_python_ast::visitor::walk_expr;
use ruff_python_ast::visitor::walk_stmt;
use ruff_text_size::TextRange;
use starlark_map::small_set::SmallSet;

/// How a statement mutates or escapes a bound `argparse.ArgumentParser`.
#[derive(Clone, Debug)]
pub enum ArgparseMutationKind {
    /// `parser.add_argument(*args, **kwargs)`
    AddArgument(Box<Arguments>),
    /// `parser.set_defaults(**kwargs)`
    SetDefaults(Box<Arguments>),
    /// `parser.add_subparsers(**kwargs)`
    AddSubparsers(Box<Arguments>),
    /// An operation that may add arguments we do not track statically
    /// (e.g. `add_argument_group`, `add_mutually_exclusive_group`, or passing
    /// `parser` to a helper function).
    MakePartial,
}

fn is_argparse_candidate_method(name: &str) -> bool {
    matches!(
        name,
        "add_argument"
            | "set_defaults"
            | "add_subparsers"
            | "add_argument_group"
            | "add_mutually_exclusive_group"
            | "_add_action"
            | "_add_container_actions"
            | "parse_args"
            | "parse_known_args"
            | "parse_intermixed_args"
            | "parse_known_intermixed_args"
    )
}

fn is_argument_parser_constructor(expr: &Expr) -> bool {
    match expr {
        Expr::Name(name) => name.id.as_str() == "ArgumentParser",
        Expr::Attribute(attr) => attr.attr.id.as_str() == "ArgumentParser",
        _ => false,
    }
}

fn is_non_mutating_builtin_call(func: &Expr) -> bool {
    let Expr::Name(name) = func else {
        return false;
    };
    matches!(
        name.id.as_str(),
        "print"
            | "repr"
            | "str"
            | "type"
            | "isinstance"
            | "issubclass"
            | "id"
            | "len"
            | "reveal_type"
            | "assert_type"
            | "getattr"
            | "hasattr"
            | "vars"
            | "dir"
            | "hash"
            | "bool"
    )
}

struct CandidateCollector(SmallSet<Name>);

impl<'a> Visitor<'a> for CandidateCollector {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::Assign(assign)
                if let Expr::Call(call) = &*assign.value
                    && is_argument_parser_constructor(&call.func) =>
            {
                for target in &assign.targets {
                    if let Expr::Name(name) = target {
                        self.0.insert(name.id.clone());
                    }
                }
            }
            Stmt::AnnAssign(assign)
                if let Expr::Name(name) = &*assign.target
                    && let Some(value) = &assign.value
                    && let Expr::Call(call) = &**value
                    && is_argument_parser_constructor(&call.func) =>
            {
                self.0.insert(name.id.clone());
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        if let Expr::Call(call) = expr
            && let Expr::Attribute(func) = &*call.func
            && let Expr::Name(receiver) = &*func.value
            && is_argparse_candidate_method(func.attr.id.as_str())
        {
            self.0.insert(receiver.id.clone());
        }
        walk_expr(self, expr);
    }
}

/// Collect bare variable names in a module that may hold an `ArgumentParser`.
/// Returns an empty set for modules that do not use `ArgumentParser` APIs so
/// non-argparse modules incur no per-statement binding overhead.
pub fn collect_argparse_candidates(stmts: &[Stmt]) -> SmallSet<Name> {
    let mut collector = CandidateCollector(SmallSet::new());
    for stmt in stmts {
        collector.visit_stmt(stmt);
    }
    collector.0
}

struct MutationCollector<'a> {
    candidates: &'a SmallSet<Name>,
    exclude_targets: &'a [&'a Name],
    mutations: Vec<(Name, TextRange, ArgparseMutationKind)>,
}

impl<'a> MutationCollector<'a> {
    fn push(&mut self, name: Name, range: TextRange, kind: ArgparseMutationKind) {
        if self.exclude_targets.iter().any(|t| **t == name) {
            return;
        }
        if matches!(kind, ArgparseMutationKind::MakePartial)
            && self
                .mutations
                .iter()
                .any(|(n, _, k)| *n == name && matches!(k, ArgparseMutationKind::MakePartial))
        {
            return;
        }
        self.mutations.push((name, range, kind));
    }
}

impl<'a> Visitor<'a> for MutationCollector<'a> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        if matches!(expr, Expr::Lambda(_)) {
            return;
        }
        walk_expr(self, expr);
        let Expr::Call(call) = expr else {
            return;
        };
        if let Expr::Attribute(func) = &*call.func
            && let Expr::Name(receiver) = &*func.value
        {
            let kind = match func.attr.id.as_str() {
                "add_argument" => Some(ArgparseMutationKind::AddArgument(Box::new(
                    call.arguments.clone(),
                ))),
                "set_defaults" => Some(ArgparseMutationKind::SetDefaults(Box::new(
                    call.arguments.clone(),
                ))),
                "add_subparsers" => Some(ArgparseMutationKind::AddSubparsers(Box::new(
                    call.arguments.clone(),
                ))),
                "add_argument_group"
                | "add_mutually_exclusive_group"
                | "_add_action"
                | "_add_container_actions" => Some(ArgparseMutationKind::MakePartial),
                _ => None,
            };
            if let Some(kind) = kind {
                self.push(receiver.id.clone(), func.attr.range, kind);
            }
        }
        if !is_non_mutating_builtin_call(&call.func) {
            for arg in &call.arguments.args {
                if let Expr::Name(name) = arg
                    && self.candidates.contains(&name.id)
                {
                    self.push(
                        name.id.clone(),
                        name.range,
                        ArgparseMutationKind::MakePartial,
                    );
                }
            }
            for kw in &call.arguments.keywords {
                if let Expr::Name(name) = &kw.value
                    && self.candidates.contains(&name.id)
                {
                    self.push(
                        name.id.clone(),
                        name.range,
                        ArgparseMutationKind::MakePartial,
                    );
                }
            }
        }
    }
}

/// Collect in-place `ArgumentParser` mutations and call escapes within an expression.
pub fn collect_argparse_mutations(
    expr: &Expr,
    candidates: &SmallSet<Name>,
    exclude_targets: &[&Name],
) -> Vec<(Name, TextRange, ArgparseMutationKind)> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let mut collector = MutationCollector {
        candidates,
        exclude_targets,
        mutations: Vec::new(),
    };
    collector.visit_expr(expr);
    collector.mutations
}
