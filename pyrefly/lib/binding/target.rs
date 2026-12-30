/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use pyrefly_config::error_kind::ErrorKind;
use pyrefly_graph::index::Idx;
use pyrefly_python::ast::Ast;
use pyrefly_python::short_identifier::ShortIdentifier;
use pyrefly_types::class::AttrsFieldSpecifierKind;
use pyrefly_types::quantified::QuantifiedAnchor;
use pyrefly_util::visit::Visit;
use ruff_python_ast::BoolOp;
use ruff_python_ast::Expr;
use ruff_python_ast::ExprAttribute;
use ruff_python_ast::ExprBinOp;
use ruff_python_ast::ExprContext;
use ruff_python_ast::ExprList;
use ruff_python_ast::ExprName;
use ruff_python_ast::ExprTuple;
use ruff_python_ast::Identifier;
use ruff_python_ast::Operator;
use ruff_python_ast::StmtAugAssign;
use ruff_python_ast::name::Name;
use ruff_text_size::Ranged;
use ruff_text_size::TextRange;
use starlark_map::Hashed;
use starlark_map::small_map::SmallMap;
use starlark_map::small_set::SmallSet;

use crate::binding::binding::AnnotationStyle;
use crate::binding::binding::AssignToAttribute;
use crate::binding::binding::AttrsSpecifier;
use crate::binding::binding::Binding;
use crate::binding::binding::BindingExpect;
use crate::binding::binding::BindingTypeAlias;
use crate::binding::binding::ExprOrBinding;
use crate::binding::binding::FirstUse;
use crate::binding::binding::IsAsync;
use crate::binding::binding::Key;
use crate::binding::binding::KeyAnnotation;
use crate::binding::binding::KeyExpect;
use crate::binding::binding::KeyTypeAlias;
use crate::binding::binding::LegacyTypeParamsSignature;
use crate::binding::binding::MultiTargetReceiver;
use crate::binding::binding::NameAssign;
use crate::binding::binding::SizeExpectation;
use crate::binding::binding::TypeAliasBinding;
use crate::binding::binding::TypeAliasParams;
use crate::binding::binding::UnpackedPosition;
use crate::binding::binding::UnpackedValue;
use crate::binding::bindings::BindingsBuilder;
use crate::binding::expr::Evaluation;
use crate::binding::expr::StaticUsage;
use crate::binding::expr::TypeExpressionContext;
use crate::binding::expr::Usage;
use crate::binding::narrow::AtomicNarrowOp;
use crate::binding::raises::Op;
use crate::binding::raises::Raise;
use crate::binding::scope::FlowStyle;
use crate::export::special::SpecialExport;

/// The name a store through this receiver may narrow. Even a dynamic index
/// leaves the same root, so no facet chain or copies of the indices are needed.
fn store_root(mut receiver: &Expr) -> Option<Identifier> {
    loop {
        receiver = match receiver {
            Expr::Name(name) => return Some(Ast::expr_name_identifier(name.clone())),
            Expr::Attribute(attr) => &attr.value,
            Expr::Subscript(subscript) => &subscript.value,
            _ => return None,
        };
    }
}

/// Statements give up their targets. Comprehensions and walruses keep theirs in
/// the enclosing expression, including any parser-recovered targets.
enum Target<'a> {
    Owned(Expr),
    Borrowed(&'a mut Expr),
}

/// The value supplied to a target. A statement can move its expression into the
/// binding after evaluating it. A walrus must keep it in the enclosing AST.
enum Store<'a> {
    Plain(Box<Expr>),
    Loop {
        iterable: Box<Expr>,
        is_async: IsAsync,
        is_unpacking: bool,
        in_class_body: bool,
        fetch_may_raise: bool,
    },
    Borrowed(
        &'a mut Expr,
        &'a dyn Fn(&Expr, Option<Idx<KeyAnnotation>>) -> Binding,
    ),
    Binding(&'a dyn Fn(Option<Idx<KeyAnnotation>>) -> Binding),
}

impl Store<'_> {
    fn expr_mut(&mut self) -> Option<&mut Expr> {
        match self {
            Self::Plain(expr) | Self::Loop { iterable: expr, .. } => Some(expr),
            Self::Borrowed(expr, _) => Some(expr),
            Self::Binding(_) => None,
        }
    }

    fn into_binding(self, ann: Option<Idx<KeyAnnotation>>) -> Binding {
        match self {
            Self::Plain(expr) => Binding::Expr(ann, expr),
            Self::Loop {
                iterable,
                is_async,
                is_unpacking,
                in_class_body,
                ..
            } => Binding::IterableValueLoop(ann, iterable, is_async, is_unpacking, in_class_body),
            Self::Borrowed(expr, make_binding) => make_binding(expr, ann),
            Self::Binding(make_binding) => make_binding(ann),
        }
    }

    /// Only direct stores contextually type the value against the attribute or item.
    fn into_value(self) -> ExprOrBinding {
        match self {
            Self::Plain(expr) => ExprOrBinding::Expr(*expr),
            other => ExprOrBinding::Binding(other.into_binding(None)),
        }
    }
}

/// An augmented assignment needs the ensured target in both the read and the
/// write binding. Keep the original statement until its operands are bound.
enum FacetStore<'a> {
    Regular(Expr, Store<'a>),
    Augmented(StmtAugAssign),
}

impl<'a> BindingsBuilder<'a> {
    fn ensure_store(&mut self, store: &mut Store, usage: &mut Usage) {
        if let Some(expr) = store.expr_mut() {
            self.ensure_expr(expr, usage);
        }
        if matches!(
            store,
            Store::Loop {
                fetch_may_raise: true,
                ..
            }
        ) {
            self.scopes.raise_point(Op::Fetch);
        }
    }

    /// Each unpacking level binds its source once. Its children, including nested
    /// unpackings, use positions in that binding rather than copies of the source.
    fn bind_unpacking<'t>(
        &mut self,
        elts: impl ExactSizeIterator<Item = Target<'t>>,
        range: TextRange,
        has_star: bool,
        mut store: Store,
    ) {
        let mut unpacked = self.declare_current_idx(Key::Unpack(range));
        self.ensure_store(&mut store, unpacked.usage());
        self.scopes.raise_point(Op::Unpacking);
        let unpack_idx = self.insert_binding_current(unpacked, store.into_binding(None));

        let mut splat = false;
        let len = elts.len();
        let num_targets = if has_star { len - 1 } else { len };
        let in_class_body = self.scopes.in_class_body();
        for (i, target) in elts.enumerate() {
            let position = if !has_star {
                UnpackedPosition::ExactIndex(i, num_targets)
            } else if matches!(
                target,
                Target::Owned(Expr::Starred(_)) | Target::Borrowed(Expr::Starred(_))
            ) {
                splat = true;
                UnpackedPosition::Slice(i, len - i - 1)
            } else if splat {
                // After a splat, only the distance from the end is known.
                UnpackedPosition::ReverseIndex(len - i, num_targets)
            } else {
                UnpackedPosition::Index(i, num_targets)
            };
            self.bind_target(
                target,
                Store::Binding(&|annotation| {
                    Binding::UnpackedValue(Box::new(UnpackedValue {
                        annotation,
                        source: unpack_idx,
                        range,
                        position,
                        receiver: None,
                        in_class_body,
                    }))
                }),
            );
        }
        let expect = if has_star {
            SizeExpectation::Ge(num_targets)
        } else {
            SizeExpectation::Eq(num_targets)
        };
        self.insert_binding(
            KeyExpect::UnpackedLength(range),
            BindingExpect::UnpackedLength(unpack_idx, range, expect),
        );
    }

    /// Record the write `idx` to an attribute or item of a name, which narrows the name to it, if
    /// the name is defined in the current scope stack. We want to allow these narrows whenever the
    /// name was defined, but we don't want them to cause us to treat nonexistent names as defined
    /// downstream.
    pub(crate) fn write_facet_if_name_is_defined(&mut self, identifier: Identifier, idx: Idx<Key>) {
        let name = Hashed::new(&identifier.id);
        // Any implicit builtin read by the store has already been materialized.
        if self.scopes.lexical_read(name, &Usage::Inspection).is_some() {
            self.write_facet_in_current_flow(name, idx);
        }
    }

    /// Bind an attribute or subscript store. Evaluate a plain value before the
    /// target, but read an augmented target before the value and the operator.
    fn bind_facet_store(
        &mut self,
        mut assignment: FacetStore,
        annotation: Option<(Idx<KeyAnnotation>, TextRange)>,
    ) {
        let (target, store) = match &mut assignment {
            FacetStore::Regular(target, store) => (target, Some(store)),
            FacetStore::Augmented(stmt) => (stmt.target.as_mut(), None),
        };
        let augmented = store.is_none();
        let range = target.range();
        // Writes to or beneath an active `unittest.mock.patch` overlay are still checked
        // against the mock, but must not write a facet into the scope's flow where it would
        // outlive the `with` block.
        let root = match &*target {
            Expr::Attribute(attr) => store_root(&attr.value),
            Expr::Subscript(subscript) => store_root(&subscript.value),
            _ => unreachable!("facet stores have attribute or subscript targets"),
        }
        .filter(|identifier| {
            !self
                .scopes
                .has_active_patch_covering(&identifier.id, target)
        });
        let (receiver, slice, metadata_write, allow_assign_to_final) = match target {
            Expr::Attribute(attr) => {
                // Only the direct base of a docstring update is exempt from
                // classmethod tracking. RHS captures still count.
                let metadata_write = self.track_classmethod_uses
                    && attr.attr.id.as_str() == "__doc__"
                    && matches!(attr.value.as_ref(), Expr::Name(_));
                let allow_final = !augmented && self.scopes.may_initialize_final_attr(attr);
                (&mut attr.value, None, metadata_write, allow_final)
            }
            Expr::Subscript(subscript) => (
                &mut subscript.value,
                Some(&mut subscript.slice),
                false,
                false,
            ),
            _ => unreachable!("facet stores have attribute or subscript targets"),
        };
        let mut user = self.declare_current_idx(match &root {
            Some(identifier) => Key::FacetAssign(ShortIdentifier::new(identifier)),
            None => Key::Anon(range),
        });
        if let Some(store) = store {
            self.ensure_store(store, user.usage());
        }
        if metadata_write {
            self.track_classmethod_uses = false;
        }
        self.ensure_expr(receiver, user.usage());
        if metadata_write {
            self.track_classmethod_uses = true;
        }
        let op = if let Some(slice) = slice {
            self.ensure_expr(slice, user.usage());
            if augmented {
                self.scopes.raise_point(Op::AugmentedRead);
            }
            Op::ItemStore
        } else {
            if augmented {
                self.scopes.raise_point(Op::Expression(Raise::Assumed));
            }
            Op::AttributeStore
        };
        let (target, value) = match assignment {
            FacetStore::Regular(target, store) => (target, store.into_value()),
            FacetStore::Augmented(mut stmt) => {
                self.ensure_expr(&mut stmt.value, user.usage());
                self.scopes.raise_point(Op::AugmentedOperator);
                (
                    (*stmt.target).clone(),
                    ExprOrBinding::Binding(Binding::AugAssign(None, Box::new(stmt))),
                )
            }
        };
        self.scopes.raise_point(op);
        let binding = match target {
            Expr::Attribute(attr) => {
                if !augmented {
                    if let Some((ann, range)) = annotation {
                        self.record_annotated_attr(&attr, Some(&value), ann, range);
                    } else {
                        self.scopes
                            .record_self_attr_assign(&attr, Some(&value), None);
                        self.scopes.record_new_instance_attr_assign(&attr);
                    }
                }
                Binding::AssignToAttribute(Box::new(AssignToAttribute {
                    effect: None,
                    attr,
                    value: Box::new(value),
                    allow_assign_to_final,
                }))
            }
            Expr::Subscript(subscript) => {
                Binding::AssignToSubscript(Box::new((subscript, Box::new(value))))
            }
            _ => unreachable!("facet stores have attribute or subscript targets"),
        };
        let idx = self.insert_binding_current(user, binding);
        if let Some(identifier) = root {
            self.write_facet_if_name_is_defined(identifier, idx);
        }
    }

    pub(super) fn bind_augmented_facet(&mut self, stmt: StmtAugAssign) {
        self.bind_facet_store(FacetStore::Augmented(stmt), None);
    }

    pub(super) fn bind_annotated_attr(
        &mut self,
        mut attr: ExprAttribute,
        value: Option<Box<Expr>>,
        ann: Idx<KeyAnnotation>,
        range: TextRange,
    ) {
        if let Some(value) = value {
            self.bind_facet_store(
                FacetStore::Regular(Expr::Attribute(attr), Store::Plain(value)),
                Some((ann, range)),
            );
        } else {
            self.ensure_expr(&mut attr.value, &mut Usage::Unchecked);
            self.record_annotated_attr(&attr, None, ann, range);
        }
    }

    fn record_annotated_attr(
        &mut self,
        attr: &ExprAttribute,
        value: Option<&ExprOrBinding>,
        ann: Idx<KeyAnnotation>,
        range: TextRange,
    ) {
        if !self.scopes.record_self_attr_assign(attr, value, Some(ann)) {
            self.error(
                range,
                ErrorKind::BadAssignment,
                format!(
                    "Cannot annotate non-self attribute `{}.{}`",
                    self.module_info.display(&attr.value),
                    attr.attr.id
                ),
            );
        }
    }

    /// Bind one target. Only attribute and subscript leaves need their own AST
    /// in the binding; borrow the other leaves even when the parent is retained.
    fn bind_target(&mut self, mut target: Target, mut store: Store) {
        match target {
            Target::Owned(expr @ (Expr::Attribute(_) | Expr::Subscript(_))) => {
                self.bind_facet_store(FacetStore::Regular(expr, store), None);
            }
            Target::Borrowed(expr @ (Expr::Attribute(_) | Expr::Subscript(_))) => {
                self.bind_facet_store(FacetStore::Regular(expr.clone(), store), None);
            }
            Target::Owned(
                Expr::Tuple(ExprTuple { elts, range, .. })
                | Expr::List(ExprList { elts, range, .. }),
            ) => {
                let has_star = elts.iter().any(Expr::is_starred_expr);
                self.bind_unpacking(elts.into_iter().map(Target::Owned), range, has_star, store);
            }
            Target::Borrowed(
                Expr::Tuple(ExprTuple { elts, range, .. })
                | Expr::List(ExprList { elts, range, .. }),
            ) => {
                let has_star = elts.iter().any(Expr::is_starred_expr);
                self.bind_unpacking(
                    elts.iter_mut().map(Target::Borrowed),
                    *range,
                    has_star,
                    store,
                );
            }
            Target::Owned(Expr::Starred(x)) => self.bind_target(Target::Owned(*x.value), store),
            Target::Borrowed(Expr::Starred(x)) => {
                self.bind_target(Target::Borrowed(&mut x.value), store)
            }
            _ => {
                let expr = match &mut target {
                    Target::Owned(expr) => expr,
                    Target::Borrowed(expr) => *expr,
                };
                if let Expr::Name(name) = expr {
                    self.bind_target_name(name, store);
                    return;
                }
                // The parser reports invalid targets. Still resolve their names and the RHS,
                // using a distinct key in case the target itself needs an anonymous binding.
                let mut user = self.declare_current_idx(Key::InvalidTarget(expr.range()));
                self.ensure_store(&mut store, user.usage());
                self.ensure_expr(expr, &mut Usage::Unchecked);
                self.insert_binding_current(user, store.into_binding(None));
            }
        }
    }

    pub(crate) fn bind_target_with_expr(
        &mut self,
        target: &mut Expr,
        assigned: &mut Expr,
        make_binding: &dyn Fn(&Expr, Option<Idx<KeyAnnotation>>) -> Binding,
    ) {
        self.bind_target(
            Target::Borrowed(target),
            Store::Borrowed(assigned, make_binding),
        );
    }

    pub(super) fn bind_loop_target(
        &mut self,
        target: Expr,
        iterable: Box<Expr>,
        is_async: IsAsync,
        fetch_may_raise: bool,
    ) {
        let store = Store::Loop {
            iterable,
            is_async,
            is_unpacking: matches!(target, Expr::Tuple(_) | Expr::List(_)),
            in_class_body: self.scopes.in_class_body(),
            fetch_may_raise,
        };
        self.bind_target(Target::Owned(target), store);
    }

    pub(crate) fn bind_target_no_expr(
        &mut self,
        target: &mut Expr,
        make_binding: &dyn Fn(Option<Idx<KeyAnnotation>>) -> Binding,
    ) {
        self.bind_target(Target::Borrowed(target), Store::Binding(make_binding));
    }

    pub(super) fn bind_owned_target(
        &mut self,
        target: Expr,
        make_binding: &dyn Fn(Option<Idx<KeyAnnotation>>) -> Binding,
    ) {
        self.bind_target(Target::Owned(target), Store::Binding(make_binding));
    }

    /// Similar to `bind_target`, but specifically for assignments that are *not* to a single name
    /// - Handles attribute and subscript assignment. If there is only one target
    ///   we will use contextual typing.
    /// - Handles multi-target assignment; in this case we will create an anonymous
    ///   binding to type check the RHS non-contextually, and then type check each
    ///   assignment - this is needed both for usage tracking and to avoid overly
    ///   aggressive contextual typing.
    pub(super) fn bind_targets_with_value(&mut self, mut targets: Vec<Expr>, mut value: Box<Expr>) {
        match targets.len() {
            0 => {}
            1 => {
                let target = targets.pop().expect("one assignment target");
                // attrs collects one field per binding site, so `x, y = attr.ib(), field()` binds
                // each name to its own specifier rather than opaque unpacking that drops the fields.
                // Ensure the whole RHS once before binding any name (like `bind_unpacking`) so a later
                // specifier mentioning an earlier name (`x, y = attr.ib(), x`) sees the outer binding.
                if self.scopes.in_class_body()
                    && self
                        .attrs_unpacked_specifier_elements(&target, &value)
                        .is_some()
                {
                    let mut rhs = self.declare_current_idx(Key::Anon(value.range()));
                    self.ensure_expr(&mut value, rhs.usage());
                    self.insert_binding_current(rhs, Binding::Expr(None, value.clone()));
                    let (target_elements, value_elements) = self
                        .attrs_unpacked_specifier_elements(&target, &value)
                        .expect("structure is unchanged by ensure_expr");
                    for (t, v) in target_elements.iter().zip(value_elements) {
                        let Expr::Name(name) = t else {
                            unreachable!(
                                "attrs_unpacked_specifier_elements guarantees name targets"
                            )
                        };
                        self.bind_single_name_assign(
                            &Ast::expr_name_identifier(name.clone()),
                            Box::new(v.clone()),
                            None,
                            false,
                        );
                    }
                    return;
                }
                self.bind_target(Target::Owned(target), Store::Plain(value));
            }
            _ => {
                // Bind the RHS once; every target shares it via `MultiTargetAssign`.
                let mut user = self.declare_current_idx(Key::Anon(value.range()));
                self.ensure_expr(&mut value, user.usage());
                // A specifier chained to several names (`p = q = attr.ib()`) declares one field per
                // name, matching runtime attrs, so tag each name a class field carrying the specifier.
                if self.scopes.in_class_body()
                    && self.is_attrs_specifier_call(&value)
                    && targets.iter().all(|t| matches!(t, Expr::Name(_)))
                {
                    let rhs_idx =
                        self.insert_binding_current(user, Binding::Expr(None, value.clone()));
                    self.ensure_attrs_specifier_type_forward_ref(&mut value);
                    for target in &targets {
                        let Expr::Name(name) = target else {
                            unreachable!("guarded above: every chained specifier target is a name")
                        };
                        let user = self
                            .declare_current_idx(Key::Definition(ShortIdentifier::expr_name(name)));
                        let ann = self.bind_current(
                            &name.id,
                            &user,
                            FlowStyle::ClassField {
                                initial_value: Some(value.clone()),
                            },
                        );
                        // These names flow through the generic `MultiTargetAssign`, not the
                        // attrs-aware `NameAssign { attrs_field_specifier }` of the single-name
                        // path, so a chained specifier skips its converter-aware
                        // default-vs-annotation check (a `converter=` default can be wrongly
                        // flagged) and `@p.default` sibling attribution (`q` may look
                        // defaultless).
                        self.insert_binding_current(
                            user,
                            Binding::MultiTargetAssign(ann, rhs_idx, name.range(), None),
                        );
                    }
                } else {
                    let rhs_idx = self.insert_binding_current(user, Binding::Expr(None, value));
                    for target in targets {
                        let range = target.range();
                        self.bind_owned_target(target, &|ann| {
                            Binding::MultiTargetAssign(ann, rhs_idx, range, None)
                        });
                    }
                }
            }
        }
    }

    /// Bind a name supplied by a loop, unpacking, or other non-single-name store.
    fn bind_target_name(&mut self, name: &ExprName, mut store: Store) {
        if Ast::is_synthesized_empty_name(name) {
            // An empty name from parser recovery binds nothing, but its RHS still runs.
            if let Some(expr) = store.expr_mut() {
                self.ensure_expr(expr, &mut Usage::Unchecked);
            }
            return;
        }
        let identifier = ShortIdentifier::expr_name(name);
        let mut user = self.declare_current_idx(Key::Definition(identifier));
        self.ensure_store(&mut store, user.usage());
        // Receiver detection mirrors `bind_single_name_assign`: a same-scope
        // rebind of a name originally bound to a class behaves as if the
        // original `class` declaration were an implicit annotation. We restrict
        // to non-class-body scopes (class-body assignments stay class-field
        // shaped). For the targets that flow through this helper, only
        // `MultiTargetAssign` and `UnpackedValue` participate — the for-loop,
        // with-stmt, and comprehension forms construct other binding kinds
        // and intentionally retain `FlowStyle::Other`.
        let previous = self.scopes.current_flow_style(&name.id);
        let receiver_idx = if !self.scopes.in_class_body() {
            previous
                .as_ref()
                .and_then(|s| s.canonical_class_receiver_idx())
        } else {
            None
        };
        // If the name was annotation-only (`x: T`, `FlowStyle::Uninitialized`) before this
        // assignment, it is the initialization rather than a reassignment — record it so
        // the solver can suppress the "Final must be initialized" error.
        let was_uninitialized = matches!(previous, Some(FlowStyle::Uninitialized));
        let style = match receiver_idx {
            // `pristine: false` because the visible binding is this
            // multi-target / unpacked assignment, not the original class
            // definition. Sticky across both compatible and incompatible
            // writes so future same-scope rebinds keep checking against the
            // original receiver.
            Some(idx) => FlowStyle::ClassDef {
                class_idx: idx,
                pristine: false,
            },
            None => FlowStyle::Other,
        };
        let ann = self.bind_current(&name.id, &user, style);
        if was_uninitialized && let Some(ann_idx) = ann {
            self.insert_subsequently_initialized(ann_idx);
        }
        let binding = store.into_binding(ann);
        let binding = match (receiver_idx, binding) {
            (Some(idx), Binding::MultiTargetAssign(a, rhs, range, _)) => {
                let receiver = Box::new(MultiTargetReceiver {
                    name: name.id.clone(),
                    idx,
                });
                Binding::MultiTargetAssign(a, rhs, range, Some(receiver))
            }
            (Some(idx), Binding::UnpackedValue(mut value)) => {
                value.receiver = Some(Box::new(MultiTargetReceiver {
                    name: name.id.clone(),
                    idx,
                }));
                Binding::UnpackedValue(value)
            }
            (_, binding) => binding,
        };
        self.insert_binding_current(user, binding);
    }

    /// A string `type=` on a legacy `attr.ib` specifier (`attr.ib(type="D")`) is a forward
    /// reference; bind it as a type so the string's names resolve. Call once per specifier (a
    /// chained `p = q = attr.ib(type="D")` shares one specifier, so binding it per-name would
    /// double-insert the string's type binding).
    fn ensure_attrs_specifier_type_forward_ref(&mut self, value: &mut Expr) {
        if self.scopes.in_class_body()
            && let Expr::Call(call) = value
            && self.attrs_field_specifier_kind(&call.func) == Some(AttrsFieldSpecifierKind::Attrib)
        {
            for kw in call.arguments.keywords.iter_mut() {
                if kw.arg.as_ref().is_some_and(|id| id.as_str() == "type")
                    && let Expr::StringLiteral(lit) = &kw.value
                    && lit.as_single_part_string().is_some()
                {
                    self.ensure_type(&mut kw.value, Evaluation::Eager);
                }
            }
        }
    }

    /// The names that `expr`, which has just been bound, assigns with walruses after first reading
    /// them, given that the walruses it bound recorded their targets from `walruses` on. A write
    /// gives a name a new value in this scope's flow, while a merge of its narrows does not, so a
    /// target is assigned after its first read if its value at that read is not its value now. This
    /// leaves it to the binder to decide where each walrus assigns: in this scope from a
    /// comprehension or a lambda's defaults, but not from a lambda's body. A traversal of `expr`
    /// finds the first read, and it reaches every read that narrowing tests. A read in a lambda's
    /// defaults counts too, as one in a call's arguments does, though it tests nothing.
    fn names_written_after_read(&mut self, expr: &Expr, walruses: usize) -> SmallSet<Name> {
        fn first_reads<'e>(expr: &'e Expr, reads: &mut SmallMap<Name, &'e ExprName>) {
            if let Expr::Name(x) = expr
                && x.ctx == ExprContext::Load
            {
                let first = reads.entry(x.id.clone()).or_insert(x);
                if x.range.start() < first.range.start() {
                    *first = x;
                }
            }
            expr.recurse(&mut |child| first_reads(child, reads));
        }
        let targets: SmallSet<Name> = self.walrus_targets.drain(walruses..).collect();
        let mut reads = SmallMap::new();
        first_reads(expr, &mut reads);
        targets
            .into_iter()
            .filter(|name| {
                reads.get(name).is_some_and(|read| {
                    let at_read = self.value_idx_at_name_read(ShortIdentifier::expr_name(read));
                    let now = self.scopes.binding_idx_for_name(name).map(|(idx, _)| idx);
                    !matches!((at_read, now), (Some(at_read), Some(now)) if self.flow_idx_is(name, now, at_read))
                })
            })
            .collect()
    }

    /// Handle single assignment: this is closely related to `bind_target_name`, but
    /// handles additional concerns (such as type alias logic) that don't apply to
    /// other target name assignments.
    ///
    /// It is used for
    /// - single-name `Assign` statements
    /// - for `AnnAssign` when there is a value assigned
    ///
    /// This is the only scenario where Pyrefly allows placeholder types to leak
    /// into a binding result as `Var`s. To do that, we create two separate bindings:
    /// the `Key::Definition` binding, which potentially contains placeholder type `Var`s
    /// in its result, and a `Key::PinnedDefinition` binding which will attempt to
    /// infer types based on the first use, and force them to default types otherwise.
    ///
    /// The pinned definition is the one that goes into scopes, and normal name lookups
    /// will see that - only a first use binding may see the raw, unpinned result.
    ///
    /// `ensure_assigned` selects who resolves the RHS `value`. When `true`, this function
    /// resolves it. When `false`, the caller has already resolved the whole RHS once (e.g.
    /// parallel/tuple unpacking, which evaluates it before binding any name), so this call
    /// leaves `value` untouched.
    pub(crate) fn bind_single_name_assign(
        &mut self,
        name: &Identifier,
        mut value: Box<Expr>,
        direct_ann: Option<(&Expr, Idx<KeyAnnotation>)>,
        ensure_assigned: bool,
    ) -> Option<Idx<KeyAnnotation>> {
        if Ast::is_synthesized_empty_identifier(name) {
            // An empty name from parse-error recovery binds nothing, so only its
            // value is resolved.
            if ensure_assigned {
                let range = value.range();
                let mut user = self.declare_current_idx(Key::Anon(range));
                self.ensure_expr(&mut value, user.usage());
                self.insert_binding_current(user, Binding::Expr(None, Box::new(*value)));
            }
            return None;
        }
        let identifier = ShortIdentifier::new(name);
        let mut current = self.declare_current_idx(Key::Definition(identifier));
        // A receiver-constrained class assignment is a same-scope rebind of a
        // name already bound to a class. The implicit class receiver acts
        // like an annotation, so it suppresses type-alias inference and pins
        // the assignment onto the normal `NameAssign` path even when the RHS
        // looks alias-shaped. We require there to be no explicit annotation
        // (annotated assignments already have their own receiver semantics)
        // and that we are not in a class body (class-body assignments are
        // out of scope for the first patch).
        let receiver_idx = if direct_ann.is_none() && !self.scopes.in_class_body() {
            self.scopes
                .current_flow_style(&name.id)
                .and_then(|s| s.canonical_class_receiver_idx())
        } else {
            None
        };
        let has_type_alias_qualifier = direct_ann
            .is_some_and(|(e, _)| self.as_special_export(e) == Some(SpecialExport::TypeAlias));
        let is_definitely_type_alias = receiver_idx.is_none()
            && (has_type_alias_qualifier
                || (direct_ann.is_none() && self.is_definitely_type_alias_rhs(value.as_ref())));
        let has_typeform_annotation = direct_ann.is_some_and(|(e, _)| {
            self.as_special_export(e) == Some(SpecialExport::TypeForm)
                || matches!(e, Expr::Subscript(x) if self.as_special_export(&x.value) == Some(SpecialExport::TypeForm))
        });
        // Track whether this name assignment participates in partial type inference.
        // Receiver-constrained class assignments do not participate, since the
        // receiver pins the visible type without needing first-use feedback.
        let uses_first_use = !is_definitely_type_alias
            && receiver_idx.is_none()
            && self.solver.config.infer_with_first_use;
        let scope_idx = current.idx();
        let type_alias_index = is_definitely_type_alias.then(|| self.type_alias_index(name));
        // The names the value assigns after reading them (see `NarrowOps::without_stale_tests`).
        let mut written_after_read = SmallSet::new();
        if ensure_assigned {
            if type_alias_index.is_some() {
                self.ensure_type_with_usage(
                    &mut value,
                    &mut Usage::Static(
                        StaticUsage::TypeExpression(TypeExpressionContext::TypeAliasValue),
                        Evaluation::Eager,
                    ),
                );
            } else if has_typeform_annotation && value.is_string_literal_expr() {
                self.ensure_type(&mut value, Evaluation::Eager);
            } else {
                let walruses = self.walrus_targets.len();
                self.ensure_expr(&mut value, current.usage());
                if self.walrus_targets.len() > walruses {
                    written_after_read = self.names_written_after_read(&value, walruses);
                }
            }
        }
        self.ensure_attrs_specifier_type_forward_ref(value.as_mut());
        let style = if self.scopes.in_class_body() {
            if is_definitely_type_alias {
                // As for a `type` statement, the class attribute takes its type from the alias
                // binding rather than from re-inferring the value.
                FlowStyle::Other
            } else {
                FlowStyle::ClassField {
                    initial_value: Some(value.clone()),
                }
            }
        } else if let Some(base_idx) = receiver_idx {
            // `pristine: false` because the visible binding is this
            // `NameAssign`, not the original class definition. Sticky across
            // both compatible and incompatible writes so future same-scope
            // rebinds keep checking against the original receiver.
            FlowStyle::ClassDef {
                class_idx: base_idx,
                pristine: false,
            }
        } else {
            self.scopes.register_variable(name);
            FlowStyle::Other
        };
        // Must check before bind_name updates the flow.
        let last_value_or_narrow = self
            .scopes
            .last_value_or_narrow_for(&name.id)
            .map(|idx| self.flow_idx_key(&name.id, idx));
        let canonical_ann = self.bind_name(&name.id, scope_idx, style);
        // A stored `and` or `or` guards the initializations of its operands by its own name.
        if let Some((range, op, names)) = self.bool_op_initializations.take()
            && range == value.range()
        {
            let test = match op {
                BoolOp::And => AtomicNarrowOp::IsTruthy,
                BoolOp::Or => AtomicNarrowOp::IsFalsy,
            };
            self.scopes
                .guard_initializations_by_value(&name.id, test, names, range);
        }
        let ann = match direct_ann {
            Some((_, idx)) => Some((AnnotationStyle::Direct, idx)),
            None => canonical_ann.map(|idx| (AnnotationStyle::Forwarded, idx)),
        };
        // Compute def_idx before building the binding, since the NameAssign needs
        // its own idx for partial type inference support.
        let def_idx = current.into_idx();
        if !written_after_read.is_empty() {
            self.condition_writes.insert(def_idx, written_after_read);
        }
        // Only an in-class-body `field()`/`attr.ib()` is an attrs field specifier; gating on the
        // class body keeps this off the hot path for ordinary assignments.
        let attrs_field_specifier = if let Expr::Call(call) = value.as_ref()
            && let Some(class_def_index) = self.scopes.current_class_def_index()
            && let Some(kind) = self.attrs_field_specifier_kind(&call.func)
        {
            Some(AttrsSpecifier {
                kind,
                class_def_index,
            })
        } else {
            None
        };
        let binding = if let Some(type_alias_index) = type_alias_index {
            let range = value.range();
            let key_type_alias = KeyTypeAlias(type_alias_index);
            let binding_type_alias = BindingTypeAlias::Legacy {
                name: name.id.clone(),
                range: name.range,
                annotation: ann,
                expr: value,
                is_explicit: has_type_alias_qualifier,
            };
            let idx_type_alias = self.insert_binding(key_type_alias, binding_type_alias);
            // An alias whose value is bound here decides its legacy type parameters from it.
            let tparams = ensure_assigned.then(|| {
                let tparams = self.bind_legacy_type_params(
                    name,
                    QuantifiedAnchor::TypeAlias(type_alias_index),
                    false,
                    LegacyTypeParamsSignature::TypeAlias(idx_type_alias),
                );
                self.record_signature_scope(range, tparams, false);
                tparams
            });
            Binding::TypeAlias(Box::new(TypeAliasBinding {
                name: name.id.clone(),
                tparams: TypeAliasParams::Legacy(tparams),
                key_type_alias: idx_type_alias,
                range,
            }))
        } else {
            let narrowed_params = if ann.is_some() {
                self.scopes.narrowed_parameters()
            } else {
                Box::new([])
            };
            Binding::NameAssign(Box::new(NameAssign {
                name: name.id.clone(),
                name_range: name.range,
                annotation: ann,
                expr: value,
                is_in_function_scope: self.scopes.in_function_scope(),
                is_mutable_capture: (self.scopes.in_class_body()
                    || !self.scopes.in_module_or_class_top_level())
                    && self.scopes.is_mutable_capture(&name.id),
                class_key: self.scopes.current_class_key(),
                first_use: FirstUse::Undetermined,
                def_idx: if uses_first_use { Some(def_idx) } else { None },
                receiver_idx,
                attrs_field_specifier,
                last_value_or_narrow,
                narrowed_params,
            }))
        };
        self.insert_binding_idx(def_idx, binding);
        canonical_ann
    }

    /// If someone does `x = C["test"]`, that might be a type alias, it might not.
    /// Use this heuristic to detect things that are definitely type aliases.
    fn is_definitely_type_alias_rhs(&mut self, x: &Expr) -> bool {
        match x {
            Expr::Subscript(x) => matches!(
                self.as_special_export(&x.value),
                Some(
                    SpecialExport::Union
                        | SpecialExport::Optional
                        | SpecialExport::Annotated
                        | SpecialExport::Shaped
                        | SpecialExport::Callable
                        | SpecialExport::BuiltinsDict
                        | SpecialExport::TypingDict
                        | SpecialExport::BuiltinsList
                        | SpecialExport::TypingList
                        | SpecialExport::BuiltinsTuple
                        | SpecialExport::TypingTuple
                        | SpecialExport::BuiltinsType
                        | SpecialExport::TypingType
                        | SpecialExport::TypingMapping
                )
            ),
            Expr::BinOp(ExprBinOp {
                left,
                op: Operator::BitOr,
                right,
                ..
            }) => {
                self.is_definitely_type_alias_rhs(left) || self.is_definitely_type_alias_rhs(right)
            }
            _ => false,
        }
    }
}
