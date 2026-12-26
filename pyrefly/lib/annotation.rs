/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use std::collections::BTreeSet;

use pyrefly_python::module_name::ModuleName;
use pyrefly_types::callable::Callable;
use pyrefly_types::callable::Param;
use pyrefly_types::callable::Params;
use pyrefly_types::callable::Required;
use pyrefly_types::display::TypeDisplayContext;
use pyrefly_types::env::TypeEnv;
use pyrefly_types::type_output::AnnotationPart;
use pyrefly_types::types::BoundMethodType;
use pyrefly_types::types::Forallable;
use pyrefly_types::types::Overload;
use pyrefly_types::types::OverloadType;
use pyrefly_types::types::Type;

/// Reference to `_typeshed.Incomplete`, used in stubs for `Any` and unrepresentable types.
pub(crate) fn incomplete_part() -> AnnotationPart {
    AnnotationPart::Reference {
        module: ModuleName::from_str("_typeshed"),
        name: "Incomplete".to_owned(),
    }
}

/// Reference to a symbol in `typing`.
pub(crate) fn typing_part(name: &str) -> AnnotationPart {
    AnnotationPart::Reference {
        module: ModuleName::typing(),
        name: name.to_owned(),
    }
}

/// Render an internal type as structured annotation parts suitable for stub generation.
///
/// Top-level `Any`, unresolvable types, and function-local types degrade to
/// `_typeshed.Incomplete`. All non-builtin names are preserved as
/// `AnnotationPart::Reference` so callers can resolve imports or qualify them.
pub(crate) fn format_annotation_parts(env: &dyn TypeEnv, ty: &Type) -> Vec<AnnotationPart> {
    if ty.is_any() {
        return vec![incomplete_part()];
    }
    // Internal function and overload displays use `(args) -> ret` / `Overload[...]`,
    // which are not valid Python annotations. Handle top-level callables explicitly
    // to preserve overload return types and `Incomplete` for unannotated parameters.
    if let Some(parts) = format_callable_parts(env, ty) {
        return parts;
    }
    let Some(parts) = ty.get_annotation_parts_for_edit(env) else {
        return vec![incomplete_part()];
    };
    if parts.iter().any(|part| match part {
        AnnotationPart::Text(text) => text.contains('@') || text.contains("Unknown"),
        AnnotationPart::Reference { .. } => false,
    }) {
        return vec![incomplete_part()];
    }
    parts
}

/// Render an internal type as valid Python annotation syntax.
pub(crate) fn format_annotation(
    env: &dyn TypeEnv,
    ty: &Type,
    typing_imports: &mut BTreeSet<&'static str>,
    uses_incomplete: &mut bool,
) -> String {
    if ty.is_any() {
        *uses_incomplete = true;
        return "Incomplete".to_owned();
    }
    if let Some(parts) = format_callable_parts(env, ty) {
        return flatten_parts(&parts, typing_imports, uses_incomplete);
    }
    // Nested internal callable displays would also produce invalid Python, but
    // rewriting them would require reconstructing the enclosing type. Callers
    // can either emit `Incomplete` or decline to add the annotation.
    if ty.any(is_callable_type) {
        *uses_incomplete = true;
        return "Incomplete".to_owned();
    }
    if ty.any(|sub_type| matches!(sub_type, Type::SelfType(_))) {
        typing_imports.insert("Self");
    }
    if ty.any(|sub_type| matches!(sub_type, Type::Literal(_))) {
        typing_imports.insert("Literal");
    }
    let mut display = TypeDisplayContext::new(env, &[ty]);
    display.render_self_type_as_self();
    display.use_annotation_syntax();
    let annotation = display.display(ty).to_string();
    if annotation.contains('@') || annotation.contains("Unknown") {
        *uses_incomplete = true;
        "Incomplete".to_owned()
    } else {
        annotation
    }
}

/// Flatten structured parts to plain text for callers that track imports separately.
fn flatten_parts(
    parts: &[AnnotationPart],
    typing_imports: &mut BTreeSet<&'static str>,
    uses_incomplete: &mut bool,
) -> String {
    let mut out = String::new();
    for part in parts {
        match part {
            AnnotationPart::Text(text) => out.push_str(text),
            AnnotationPart::Reference { module, name } => {
                if module.as_str() == "_typeshed" && name == "Incomplete" {
                    *uses_incomplete = true;
                } else if *module == ModuleName::typing() {
                    match name.as_str() {
                        "Callable" => {
                            typing_imports.insert("Callable");
                        }
                        "Literal" => {
                            typing_imports.insert("Literal");
                        }
                        "Self" => {
                            typing_imports.insert("Self");
                        }
                        _ => {}
                    }
                }
                out.push_str(name);
            }
        }
    }
    out
}

/// Whether the internal display for this type uses callable-only syntax.
fn is_callable_type(ty: &Type) -> bool {
    match ty {
        Type::Function(_) | Type::Callable(_) | Type::BoundMethod(_) | Type::Overload(_) => true,
        Type::Forall(forall) => matches!(
            &forall.body,
            Forallable::Function(_) | Forallable::Callable(_)
        ),
        _ => false,
    }
}

/// Render a callable-typed value as `typing.Callable[...]`.
fn format_callable_parts(env: &dyn TypeEnv, ty: &Type) -> Option<Vec<AnnotationPart>> {
    match ty {
        Type::Function(func) => Some(callable_from_signature(env, &func.signature)),
        Type::Callable(callable) => Some(callable_from_signature(env, callable)),
        Type::BoundMethod(method) => match &method.func {
            BoundMethodType::Function(func) => {
                let signature = func.signature.strip_first_param().expect(
                    "BoundMethod::Function should always have at least a self/cls parameter",
                );
                Some(callable_from_signature(env, &signature))
            }
            BoundMethodType::Forall(forall) => {
                Some(callable_ellipsis(env, &forall.body.signature.ret))
            }
            BoundMethodType::Overload(overload) => Some(format_overload(env, overload)),
        },
        Type::Overload(overload) => Some(format_overload(env, overload)),
        Type::Forall(forall) => match &forall.body {
            Forallable::Function(func) => Some(callable_ellipsis(env, &func.signature.ret)),
            Forallable::Callable(callable) => Some(callable_ellipsis(env, &callable.ret)),
            Forallable::TypeAlias(_) => None,
        },
        _ => None,
    }
}

/// Preserve required positional parameters and elide signatures that `Callable` cannot express.
fn callable_from_signature(env: &dyn TypeEnv, signature: &Callable) -> Vec<AnnotationPart> {
    let mut parts = vec![typing_part("Callable")];
    let ret = format_annotation_parts(env, &signature.ret);
    match &signature.params {
        Params::List(params)
            if params.items().iter().all(|param| {
                matches!(
                    param,
                    Param::PosOnly(_, _, Required::Required) | Param::Pos(_, _, Required::Required)
                )
            }) =>
        {
            parts.push(AnnotationPart::Text("[[".to_owned()));
            for (i, param) in params.items().iter().enumerate() {
                if i > 0 {
                    parts.push(AnnotationPart::Text(", ".to_owned()));
                }
                parts.extend(format_annotation_parts(env, param.as_type()));
            }
            parts.push(AnnotationPart::Text("], ".to_owned()));
            parts.extend(ret);
            parts.push(AnnotationPart::Text("]".to_owned()));
        }
        _ => {
            parts.push(AnnotationPart::Text("[..., ".to_owned()));
            parts.extend(ret);
            parts.push(AnnotationPart::Text("]".to_owned()));
        }
    }
    parts
}

/// Render a callable whose parameter list cannot be faithfully expressed.
fn callable_ellipsis(env: &dyn TypeEnv, ret: &Type) -> Vec<AnnotationPart> {
    let mut parts = vec![
        typing_part("Callable"),
        AnnotationPart::Text("[..., ".to_owned()),
    ];
    parts.extend(format_annotation_parts(env, ret));
    parts.push(AnnotationPart::Text("]".to_owned()));
    parts
}

/// Render overloads with a shared return type, or an incomplete callable otherwise.
fn format_overload(env: &dyn TypeEnv, overload: &Overload) -> Vec<AnnotationPart> {
    let ret = |signature: &OverloadType| -> Type {
        match signature {
            OverloadType::Function(function) => function.signature.ret.clone(),
            OverloadType::Forall(forall) => forall.body.signature.ret.clone(),
        }
    };
    let first = ret(overload.signatures.first());
    if overload
        .signatures
        .iter()
        .all(|signature| ret(signature) == first)
    {
        callable_ellipsis(env, &first)
    } else {
        vec![
            typing_part("Callable"),
            AnnotationPart::Text("[..., ".to_owned()),
            incomplete_part(),
            AnnotationPart::Text("]".to_owned()),
        ]
    }
}
