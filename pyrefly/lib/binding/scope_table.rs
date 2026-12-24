/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! The scopes of a module: one row for every scope that the binder creates, with its kind, the
//! range of the node that creates it, and its parent, the scope its code is evaluated in. Classes
//! keep their rows and class and function bodies the data that solving reads from them (see
//! `BodyScope`).

use std::iter;
use std::sync::OnceLock;

use pyrefly_graph::index::Idx;
use ruff_python_ast::name::Name;
use ruff_text_size::TextRange;
use ruff_text_size::TextSize;
use starlark_map::small_set::SmallSet;

use crate::binding::binding::Key;
use crate::binding::binding::KeyClass;
use crate::binding::binding::KeyLegacyTypeParams;

/// The kind of a scope in the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScopeTableKind {
    Module,
    Class,
    Function,
    Method,
    Lambda,
    Comprehension,
    /// The scope of the type parameters of a generic class, function or method. Definitions
    /// without type parameters have no row for it.
    Annotation,
    /// The scope of the type parameters and value of a `type` statement.
    TypeAlias,
}

impl ScopeTableKind {
    const ALL: [Self; 8] = [
        Self::Module,
        Self::Class,
        Self::Function,
        Self::Method,
        Self::Lambda,
        Self::Comprehension,
        Self::Annotation,
        Self::TypeAlias,
    ];
}

/// A scope in a module's `ScopeRows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScopeId(u32);

/// The parent of a scope that has none, the module.
const NO_PARENT: u32 = (1 << 24) - 1;

#[derive(Clone, Copy, Debug)]
struct ScopeRow {
    range: TextRange,
    /// The parent's index in the top 24 bits, and the index of the kind in `ScopeTableKind::ALL`
    /// in the low 8.
    parent_and_kind: u32,
}

impl ScopeRow {
    fn new(range: TextRange, kind: ScopeTableKind, parent: Option<u32>) -> Self {
        let parent = parent.unwrap_or(NO_PARENT);
        assert!(parent <= NO_PARENT, "a module has fewer than 2^24 scopes");
        let kind = ScopeTableKind::ALL
            .iter()
            .position(|k| *k == kind)
            .expect("every kind is in `ScopeTableKind::ALL`") as u32;
        Self {
            range,
            parent_and_kind: parent << 8 | kind,
        }
    }

    fn kind(self) -> ScopeTableKind {
        ScopeTableKind::ALL[(self.parent_and_kind & 0xff) as usize]
    }

    fn parent(self) -> Option<u32> {
        let parent = self.parent_and_kind >> 8;
        (parent != NO_PARENT).then_some(parent)
    }

    fn with_parent(self, parent: Option<u32>) -> Self {
        Self::new(self.range, self.kind(), parent)
    }
}

/// The body of a class or function, from its first statement to its last. The decorators,
/// bases, signature and type parameters of the definition lie outside it.
#[derive(Debug)]
pub(crate) struct BodyScope {
    pub(crate) range: TextRange,
    /// The class whose body this is, or `None` for a function body.
    pub(crate) class: Option<Idx<KeyClass>>,
    /// The legacy type parameters of the definition, if it may have any.
    pub(crate) legacy_tparams: Option<Idx<KeyLegacyTypeParams>>,
    /// The index of the innermost body that contains this one.
    parent: Option<u32>,
}

/// The scope rows of a module as the binder creates them, in the order it creates them.
#[derive(Clone, Debug, Default)]
pub(crate) struct ScopeRows {
    rows: Vec<ScopeRow>,
    /// The row of each class, with the class, in source order.
    classes: Vec<(u32, Idx<KeyClass>)>,
    /// The row of the class whose statement has started but whose body scope is not pushed yet.
    reserved_class: Option<u32>,
}

impl ScopeRows {
    /// Record a scope created by the node at `range`, evaluated in `parent`.
    pub(crate) fn push(
        &mut self,
        range: TextRange,
        kind: ScopeTableKind,
        parent: Option<ScopeId>,
    ) -> ScopeId {
        if kind == ScopeTableKind::Class
            && let Some(row) = self.reserved_class.take()
        {
            debug_assert_eq!(self.rows[row as usize].range, range);
            self.rows[row as usize] = ScopeRow::new(range, kind, parent.map(|p| p.0));
            return ScopeId(row);
        }
        let id = ScopeId(self.rows.len() as u32);
        self.rows
            .push(ScopeRow::new(range, kind, parent.map(|p| p.0)));
        id
    }

    /// Record the class whose statement at `range` starts here, before its bases, which may need
    /// to find it, are bound. Its body scope takes the row when it is pushed.
    pub(crate) fn reserve_class(&mut self, range: TextRange, class: Idx<KeyClass>) {
        debug_assert!(
            self.reserved_class.is_none(),
            "class statements do not nest before their bodies"
        );
        debug_assert!(
            self.classes
                .last()
                .is_none_or(|(row, _)| self.rows[*row as usize].range.start() < range.start()),
            "classes are recorded in source order"
        );
        let row = self.rows.len() as u32;
        self.rows
            .push(ScopeRow::new(range, ScopeTableKind::Class, None));
        self.classes.push((row, class));
        self.reserved_class = Some(row);
    }

    /// The innermost class whose statement contains `range`, among the classes recorded so far.
    pub(crate) fn enclosing_class_statement(&self, range: TextRange) -> Option<Idx<KeyClass>> {
        enclosing_class_statement(&self.rows, &self.classes, range)
    }
}

/// The innermost of `classes`, in source order, whose statement contains `range`. A class
/// statement includes the class's decorators, bases and type parameters, unlike its body.
fn enclosing_class_statement(
    rows: &[ScopeRow],
    classes: &[(u32, Idx<KeyClass>)],
    range: TextRange,
) -> Option<Idx<KeyClass>> {
    classes
        .iter()
        .rev()
        .find(|(row, _)| rows[*row as usize].range.contains_range(range))
        .map(|(_, class)| *class)
}

/// What each scope binds, as the binder records it when the scope ends, for the IDE (see
/// `ScopeNames`).
#[derive(Clone, Debug, Default)]
pub(crate) struct ScopeNamesBuilder {
    /// For each scope, in the order the scopes end: its row, the end of its names in `statics` and
    /// `flows`, and whether it blocks the flow of its enclosing scopes.
    scopes: Vec<(ScopeId, u32, u32, bool)>,
    statics: Vec<(Name, Key, TextRange)>,
    flows: Vec<Idx<Key>>,
}

impl ScopeNamesBuilder {
    /// Record the scope at `row`, which has just ended: the names it binds, with the key and the
    /// range of the first definition of each, the bindings its names have at its end, and whether
    /// it blocks the flow of its enclosing scopes.
    pub(crate) fn record(
        &mut self,
        row: ScopeId,
        statics: impl IntoIterator<Item = (Name, Key, TextRange)>,
        flows: impl IntoIterator<Item = Idx<Key>>,
        blocks_flow: bool,
    ) {
        self.statics.extend(statics);
        self.flows.extend(flows);
        self.scopes.push((
            row,
            self.statics.len() as u32,
            self.flows.len() as u32,
            blocks_flow,
        ));
    }
}

/// The bodies of classes and functions as the binder records them, in source order.
#[derive(Debug, Default)]
pub(crate) struct BodyScopes(Vec<BodyScope>);

impl BodyScopes {
    /// Record the body of a class or function that covers `range`.
    pub(crate) fn push(
        &mut self,
        range: TextRange,
        class: Option<Idx<KeyClass>>,
        legacy_tparams: Option<Idx<KeyLegacyTypeParams>>,
    ) {
        let scopes = &self.0;
        debug_assert!(
            scopes
                .last()
                .is_none_or(|scope| scope.range.start() <= range.start()),
            "bodies are recorded in source order"
        );
        let parent = iter::successors(scopes.len().checked_sub(1), |i| {
            scopes[*i].parent.map(|p| p as usize)
        })
        .find(|i| scopes[*i].range.contains_range(range))
        .map(|i| i as u32);
        self.0.push(BodyScope {
            range,
            class,
            legacy_tparams,
            parent,
        });
    }
}

/// Every scope of a module, sorted by the start of the node that creates it. Of the two scopes of a
/// generic definition, whose node is the same, the annotation scope comes first.
#[derive(Debug, Default)]
pub(crate) struct ScopeTable {
    rows: Box<[ScopeRow]>,
    /// The row of each class, with the class, in source order.
    classes: Box<[(u32, Idx<KeyClass>)]>,
    bodies: Box<[BodyScope]>,
    /// What each scope binds, for the IDE; only recorded when the module keeps traces.
    names: Option<Box<ScopeNames>>,
}

impl ScopeTable {
    /// `resolve` finds the binding of a key, if the bindings have one.
    pub(crate) fn new(
        rows: ScopeRows,
        bodies: BodyScopes,
        names: Option<ScopeNamesBuilder>,
        resolve: impl Fn(&Key) -> Option<Idx<Key>>,
    ) -> Self {
        let ScopeRows { rows, classes, .. } = rows;
        let mut order: Vec<u32> = (0..rows.len() as u32).collect();
        order.sort_by_key(|i| {
            let row = rows[*i as usize];
            (row.range.start(), row.kind() != ScopeTableKind::Annotation)
        });
        let mut position = vec![0u32; rows.len()];
        for (new, old) in order.iter().enumerate() {
            position[*old as usize] = new as u32;
        }
        let rows: Box<[ScopeRow]> = order
            .iter()
            .map(|old| {
                let row = rows[*old as usize];
                row.with_parent(row.parent().map(|p| position[p as usize]))
            })
            .collect();
        let classes = classes
            .into_iter()
            .map(|(row, class)| (position[row as usize], class))
            .collect();
        let names = names.map(|names| Box::new(ScopeNames::new(names, &rows, &position, resolve)));
        Self {
            rows,
            classes,
            bodies: bodies.0.into_boxed_slice(),
            names,
        }
    }

    /// The bindings visible at `position`, for completions: in each scope that contains
    /// `position`, the bindings of its names, and the bindings its names have at its end unless a
    /// nested scope that contains `position` blocks them. Empty unless the module keeps traces.
    pub(crate) fn available_definitions(&self, position: TextSize) -> SmallSet<Idx<Key>> {
        let mut definitions = SmallSet::new();
        if let Some(names) = &self.names
            && contains_inclusive(
                self.rows[names.scopes[names.root as usize].row as usize].range,
                position,
            )
        {
            names.visit_available_definitions(names.root, position, &mut definitions);
        }
        definitions
    }

    /// The range of the first definition of `name` in the innermost scope that contains `position`
    /// and binds `name`. `None` unless the module keeps traces.
    pub(crate) fn first_definition_range(
        &self,
        name: &Name,
        position: TextSize,
    ) -> Option<TextRange> {
        let names = self.names.as_ref()?;
        let root = &names.scopes[names.root as usize];
        if !contains_inclusive(self.rows[root.row as usize].range, position) {
            return None;
        }
        names.first_definition_range(names.root, name, position)
    }

    /// The innermost class whose statement contains `range`.
    pub(crate) fn enclosing_class_statement(&self, range: TextRange) -> Option<Idx<KeyClass>> {
        enclosing_class_statement(&self.rows, &self.classes, range)
    }

    /// The class whose statement is at `range`, if the binder bound one there.
    pub(crate) fn class_at(&self, range: TextRange) -> Option<Idx<KeyClass>> {
        self.classes
            .binary_search_by_key(&range.start(), |(row, _)| {
                self.rows[*row as usize].range.start()
            })
            .ok()
            .map(|i| self.classes[i].1)
    }

    /// The class and function bodies that contain `range`, innermost first.
    pub(crate) fn body_scopes(&self, range: TextRange) -> impl Iterator<Item = &BodyScope> {
        // Bodies are recorded in source order and nest, so the last one that starts at or before
        // `range` is the innermost body around it, or a body nested in one of those.
        let scopes = &self.bodies;
        let last = scopes
            .partition_point(|scope| scope.range.start() <= range.start())
            .checked_sub(1);
        iter::successors(last, |i| scopes[*i].parent.map(|p| p as usize))
            .map(|i| &scopes[i])
            .filter(move |scope| scope.range.contains_range(range))
    }

    /// Every scope as its kind, the range of its node and its parent's index, for tests.
    #[cfg(test)]
    pub(crate) fn debug_rows(&self) -> Vec<(ScopeTableKind, TextRange, Option<usize>)> {
        self.rows
            .iter()
            .map(|row| (row.kind(), row.range, row.parent().map(|p| p as usize)))
            .collect()
    }
}

/// Determines if a range contains a position, inclusive on both ends.
fn contains_inclusive(range: TextRange, position: TextSize) -> bool {
    range.start() <= position && position <= range.end()
}

/// What each scope with a row binds: the names it binds, with the binding and the range of the
/// first definition of each, and the bindings its names have at its end. The IDE reads it for
/// completions and semantic tokens.
#[derive(Debug)]
struct ScopeNames {
    /// The scopes, in the order they ended: a scope's nested scopes end before it.
    scopes: Box<[NamedScope]>,
    /// The index in `scopes` of the module.
    root: u32,
    statics: Box<[(Name, Option<Idx<Key>>, TextRange)]>,
    /// For each scope, the indices of its entries in `statics` sorted by name. Built on the first
    /// `first_definition_range`, which only semantic tokens ask, so other users of traces do not
    /// pay for the sort.
    statics_by_name: OnceLock<Box<[u32]>>,
    flows: Box<[Idx<Key>]>,
    /// For each row, its nested scopes in `scopes`, in the order they ended: those of row `i` are
    /// `children[children_start[i]..children_start[i + 1]]`.
    children_start: Box<[u32]>,
    /// Each nested scope's range, which queries test before visiting it, and index in `scopes`.
    children: Box<[(TextRange, u32)]>,
}

#[derive(Debug)]
struct NamedScope {
    row: u32,
    statics: (u32, u32),
    flows: (u32, u32),
    blocks_flow: bool,
}

impl ScopeNames {
    fn new(
        builder: ScopeNamesBuilder,
        rows: &[ScopeRow],
        position: &[u32],
        resolve: impl Fn(&Key) -> Option<Idx<Key>>,
    ) -> Self {
        let ScopeNamesBuilder {
            scopes,
            statics,
            flows,
        } = builder;
        let mut static_start = 0;
        let mut flow_start = 0;
        let scopes: Box<[NamedScope]> = scopes
            .into_iter()
            .map(|(row, static_end, flow_end, blocks_flow)| {
                let scope = NamedScope {
                    row: position[row.0 as usize],
                    statics: (static_start, static_end),
                    flows: (flow_start, flow_end),
                    blocks_flow,
                };
                static_start = static_end;
                flow_start = flow_end;
                scope
            })
            .collect();
        let statics: Box<[(Name, Option<Idx<Key>>, TextRange)]> = statics
            .into_iter()
            .map(|(name, key, first)| {
                let binding = resolve(&key);
                (name, binding, first)
            })
            .collect();
        let root = scopes
            .iter()
            .position(|scope| rows[scope.row as usize].parent().is_none())
            .expect("the module's scope is recorded") as u32;
        // Group the scopes by their parent's row, keeping the order they ended in.
        let mut children_start = vec![0u32; rows.len() + 1];
        for scope in &scopes {
            if let Some(parent) = rows[scope.row as usize].parent() {
                children_start[parent as usize + 1] += 1;
            }
        }
        for i in 1..children_start.len() {
            children_start[i] += children_start[i - 1];
        }
        let mut next = children_start.clone();
        let mut children = vec![(TextRange::default(), 0u32); children_start[rows.len()] as usize];
        for (i, scope) in scopes.iter().enumerate() {
            if let Some(parent) = rows[scope.row as usize].parent() {
                children[next[parent as usize] as usize] =
                    (rows[scope.row as usize].range, i as u32);
                next[parent as usize] += 1;
            }
        }
        Self {
            scopes,
            root,
            statics,
            statics_by_name: OnceLock::new(),
            flows: flows.into_boxed_slice(),
            children_start: children_start.into_boxed_slice(),
            children: children.into_boxed_slice(),
        }
    }

    fn statics_by_name(&self) -> &[u32] {
        self.statics_by_name.get_or_init(|| {
            self.scopes
                .iter()
                .flat_map(|scope| {
                    let mut indices: Vec<u32> = (scope.statics.0..scope.statics.1).collect();
                    indices.sort_by(|a, b| {
                        self.statics[*a as usize]
                            .0
                            .cmp(&self.statics[*b as usize].0)
                    });
                    indices
                })
                .collect()
        })
    }

    /// The scopes nested in `scope` that contain `position`, in the order they ended.
    fn children_at(&self, scope: &NamedScope, position: TextSize) -> impl Iterator<Item = u32> {
        self.children(scope)
            .iter()
            .filter(move |(range, _)| contains_inclusive(*range, position))
            .map(|(_, child)| *child)
    }

    fn children(&self, scope: &NamedScope) -> &[(TextRange, u32)] {
        let row = scope.row as usize;
        &self.children[self.children_start[row] as usize..self.children_start[row + 1] as usize]
    }

    /// Add to `definitions` the bindings visible at `position` from the scope at `index`, which
    /// contains `position`, and the scopes nested in it, and return whether a scope that contains
    /// `position` blocks the flow of the scopes around it.
    fn visit_available_definitions(
        &self,
        index: u32,
        position: TextSize,
        definitions: &mut SmallSet<Idx<Key>>,
    ) -> bool {
        let scope = &self.scopes[index as usize];
        let mut blocked = false;
        for child in self.children_at(scope, position) {
            blocked |= self.visit_available_definitions(child, position, definitions);
        }
        if !blocked {
            definitions.extend(
                self.flows[scope.flows.0 as usize..scope.flows.1 as usize]
                    .iter()
                    .copied(),
            );
        }
        definitions.extend(
            self.statics[scope.statics.0 as usize..scope.statics.1 as usize]
                .iter()
                .filter_map(|(_, binding, _)| *binding),
        );
        blocked || scope.blocks_flow
    }

    /// The first definition of `name` in the innermost scope that binds it among the scope at
    /// `index`, which contains `position`, and the scopes nested in it that contain `position`.
    fn first_definition_range(
        &self,
        index: u32,
        name: &Name,
        position: TextSize,
    ) -> Option<TextRange> {
        let scope = &self.scopes[index as usize];
        self.children_at(scope, position)
            .find_map(|child| self.first_definition_range(child, name, position))
            .or_else(|| {
                let by_name =
                    &self.statics_by_name()[scope.statics.0 as usize..scope.statics.1 as usize];
                let i = by_name
                    .binary_search_by(|i| self.statics[*i as usize].0.cmp(name))
                    .ok()?;
                Some(self.statics[by_name[i] as usize].2)
            })
    }
}
