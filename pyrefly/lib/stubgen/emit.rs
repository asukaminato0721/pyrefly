/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! Generates `.pyi` stub file text from a `ModuleStub`.

use crate::stubgen::extract::ModuleStub;
use crate::stubgen::extract::StubClass;
use crate::stubgen::extract::StubFunction;
use crate::stubgen::extract::StubIf;
use crate::stubgen::extract::StubItem;
use crate::stubgen::extract::StubParam;
use crate::stubgen::extract::StubVariable;

/// Generate the full text of a `.pyi` stub file from a `ModuleStub`.
pub(crate) fn emit_stub(stub: &ModuleStub) -> String {
    let mut out = String::new();
    let has_future_imports = stub.items.iter().any(is_future_import);
    let has_generated_imports = !stub.typing_imports.is_empty() || stub.uses_incomplete;

    for item in &stub.items {
        if let StubItem::Import(imp) = item
            && imp.is_future
        {
            out.push_str(&imp.text);
            out.push('\n');
        }
    }

    if has_future_imports && has_generated_imports {
        out.push('\n');
    }

    if !stub.typing_imports.is_empty() {
        let names = stub.typing_imports.iter().copied().collect::<Vec<_>>();
        out.push_str(&format!("from typing import {}\n", names.join(", ")));
    }

    if stub.uses_incomplete {
        out.push_str("from _typeshed import Incomplete\n");
    }

    if !stub.typing_imports.is_empty() || stub.uses_incomplete {
        out.push('\n');
    }

    let prev_kind = (has_future_imports && !has_generated_imports).then_some(ItemKind::Import);
    emit_items(&stub.items, &mut out, "", prev_kind);

    if !out.ends_with('\n') {
        out.push('\n');
    }

    out
}

/// Emit a list of stub items at a given indentation level.
fn emit_items(items: &[StubItem], out: &mut String, indent: &str, mut prev_kind: Option<ItemKind>) {
    for item in items {
        if is_future_import(item) {
            continue;
        }

        let kind = item_kind(item);

        if let Some(prev) = prev_kind {
            let blanks = blank_lines_between(prev, kind, indent);
            for _ in 0..blanks {
                out.push('\n');
            }
        }

        match item {
            StubItem::Import(imp) => {
                out.push_str(indent);
                out.push_str(&imp.text);
                out.push('\n');
            }
            StubItem::Function(func) => {
                emit_function(func, out, indent);
            }
            StubItem::Class(cls) => {
                emit_class(cls, out, indent);
            }
            StubItem::Variable(var) => {
                emit_variable(var, out, indent);
            }
            StubItem::TypeAlias(ta) => {
                out.push_str(indent);
                out.push_str(&ta.text);
                out.push('\n');
            }
            StubItem::If(if_stmt) => {
                emit_if(if_stmt, out, indent);
            }
        }

        prev_kind = Some(kind);
    }
}

fn is_future_import(item: &StubItem) -> bool {
    matches!(item, StubItem::Import(imp) if imp.is_future)
}

fn emit_function(func: &StubFunction, out: &mut String, indent: &str) {
    for dec in &func.decorators {
        out.push_str(indent);
        out.push_str(dec);
        out.push('\n');
    }

    out.push_str(indent);
    if func.is_async {
        out.push_str("async ");
    }
    out.push_str("def ");
    out.push_str(&func.name);
    if let Some(tp) = &func.type_params {
        out.push_str(tp);
    }
    out.push('(');
    emit_params(&func.params, out);
    out.push(')');

    if let Some(ret) = &func.return_type {
        out.push_str(" -> ");
        out.push_str(ret);
    }

    if let Some(ds) = &func.docstring {
        out.push_str(":\n");
        let body_indent = format!("{}    ", indent);
        out.push_str(&body_indent);
        out.push_str(ds);
        out.push('\n');
        out.push_str(&body_indent);
        out.push_str("...\n");
    } else {
        out.push_str(": ...\n");
    }
}

fn emit_params(params: &[StubParam], out: &mut String) {
    let mut first = true;
    for param in params {
        if !first {
            out.push_str(", ");
        }
        first = false;

        if param.name == "*" || param.name == "/" {
            out.push_str(&param.name);
            continue;
        }

        out.push_str(param.prefix);
        out.push_str(&param.name);
        if let Some(ann) = &param.annotation {
            out.push_str(": ");
            out.push_str(ann);
        }
        if let Some(default) = &param.default {
            if param.annotation.is_some() {
                out.push_str(" = ");
            } else {
                out.push('=');
            }
            out.push_str(default);
        }
    }
}

fn emit_class(cls: &StubClass, out: &mut String, indent: &str) {
    for dec in &cls.decorators {
        out.push_str(indent);
        out.push_str(dec);
        out.push('\n');
    }

    out.push_str(indent);
    out.push_str("class ");
    out.push_str(&cls.name);
    if let Some(tp) = &cls.type_params {
        out.push_str(tp);
    }
    if !cls.bases.is_empty() {
        out.push('(');
        out.push_str(&cls.bases);
        out.push(')');
    }
    out.push_str(":\n");

    let body_indent = format!("{}    ", indent);

    if let Some(ds) = &cls.docstring {
        out.push_str(&body_indent);
        out.push_str(ds);
        out.push('\n');
    }

    if cls.body.is_empty() && cls.docstring.is_none() {
        out.push_str(&body_indent);
        out.push_str("...\n");
    } else {
        emit_items(&cls.body, out, &body_indent, None);

        // If the class body only had items that were filtered out,
        // emit `...` as the body.
        if cls.body.is_empty() {
            out.push_str(&body_indent);
            out.push_str("...\n");
        }
    }
}

fn emit_variable(var: &StubVariable, out: &mut String, indent: &str) {
    out.push_str(indent);
    out.push_str(&var.name);
    if let Some(ann) = &var.annotation {
        out.push_str(": ");
        out.push_str(ann);
    }
    if let Some(val) = &var.value {
        out.push_str(" = ");
        out.push_str(val);
    }
    out.push('\n');
}

fn emit_if(if_stmt: &StubIf, out: &mut String, indent: &str) {
    let body_indent = format!("{indent}    ");

    out.push_str(indent);
    out.push_str("if ");
    out.push_str(&if_stmt.test);
    out.push_str(":\n");
    emit_if_body(&if_stmt.body, out, &body_indent);

    for (test, body) in &if_stmt.elifs {
        out.push_str(indent);
        out.push_str("elif ");
        out.push_str(test);
        out.push_str(":\n");
        emit_if_body(body, out, &body_indent);
    }

    if let Some(else_body) = &if_stmt.else_body {
        out.push_str(indent);
        out.push_str("else:\n");
        emit_if_body(else_body, out, &body_indent);
    }
}

fn emit_if_body(body: &[StubItem], out: &mut String, body_indent: &str) {
    if body.is_empty() {
        out.push_str(body_indent);
        out.push_str("...\n");
    } else {
        emit_items(body, out, body_indent, None);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ItemKind {
    Import,
    Function,
    Class,
    Variable,
    TypeAlias,
    If,
}

fn item_kind(item: &StubItem) -> ItemKind {
    match item {
        StubItem::Import(_) => ItemKind::Import,
        StubItem::Function(_) => ItemKind::Function,
        StubItem::Class(_) => ItemKind::Class,
        StubItem::Variable(_) => ItemKind::Variable,
        StubItem::TypeAlias(_) => ItemKind::TypeAlias,
        StubItem::If(_) => ItemKind::If,
    }
}

fn blank_lines_between(prev: ItemKind, next: ItemKind, indent: &str) -> usize {
    let at_top_level = indent.is_empty();
    match (prev, next) {
        (ItemKind::Import, ItemKind::Import) => 0,
        (ItemKind::Variable, ItemKind::Variable) => 0,
        (_, ItemKind::Function) | (_, ItemKind::Class) if at_top_level => 2,
        (ItemKind::Function, _) | (ItemKind::Class, _) if at_top_level => 2,
        _ => 1,
    }
}
