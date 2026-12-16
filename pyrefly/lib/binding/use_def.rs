/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! Use-def information: the definitions that reach a name read, and whether the name is set
//! there.
//!
//! The bindings are the use-def graph. A read's entry in the read table points at the key of the
//! value it sees, a phi lists the keys of its branches, and a narrow points at the value it
//! refines. What reaches a read is what a walk back over those keys from the read's entry finds,
//! so nothing is stored for it.
//!
//! Use-def and def-use chains follow the flow: from a read to the definitions that reach it, and
//! from a definition to the reads that it reaches. Scoped names follow the scope instead: the
//! definitions that belong to one name in one scope, wherever the flow goes, and they know nothing
//! about reads. Rename needs both: the scoped name of a definition gives the definitions to change
//! together, and def-use gives the reads of each of them.

use std::mem;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::anyhow;
use dupe::Dupe;
use pyrefly_config::config::StepSettings;
use pyrefly_graph::index::Idx;
use pyrefly_python::ignore::PhysicalLines;
use pyrefly_python::module::Module;
use pyrefly_python::module_name::ModuleName;
use pyrefly_python::module_path::ModulePath;
use pyrefly_python::short_identifier::ShortIdentifier;
use pyrefly_python::sys_info::SysInfo;
use pyrefly_types::function::Deprecation;
use pyrefly_types::type_info::JoinStyle;
use ruff_python_ast::Expr;
use ruff_python_ast::name::Name;
use ruff_text_size::Ranged;
use ruff_text_size::TextRange;
use starlark_map::Hashed;
use starlark_map::small_map::SmallMap;
use starlark_map::small_set::SmallSet;

use crate::binding::binding::Binding;
use crate::binding::binding::BindingExpect;
use crate::binding::binding::BranchInfo;
use crate::binding::binding::ClassFallback;
use crate::binding::binding::Key;
use crate::binding::binding::KeyExpect;
use crate::binding::binding::KeyTypeAlias;
use crate::binding::binding::Keyed;
use crate::binding::binding::LoopPhi;
use crate::binding::binding::ReadInitialization;
use crate::binding::bindings::Bindings;
use crate::binding::bindings::InitializationStatus;
use crate::binding::narrow::identifier_and_chain_prefix_for_expr;
use crate::binding::scope::ShadowedImport;
use crate::binding::scope::UnusedImport;
use crate::error::collector::ErrorCollector;
use crate::error::style::ErrorStyle;
use crate::export::exports::ExportLocation;
use crate::export::exports::ExportOrigin;
use crate::export::exports::Exports;
use crate::export::exports::LookupExport;
use crate::export::special::SpecialExport;
use crate::module::parse::module_parse;
use crate::solver::solver::Solver;
use crate::state::ide::key_to_intermediate_definition;
use crate::state::loader::FindError;
use crate::state::loader::FindingOrError;

/// A walk that left more joins than this in its set of seen joins gives the set back, so that one
/// large walk does not make the next ones clear a large set.
const MAX_KEPT_SEEN: usize = 256;

/// Past this many steps along a chain of single steps, a walk goes from a key whose chain's end a
/// walk recorded straight to that end, and records the end of its own chain for the keys it passes.
const LONG_CHAIN_STEPS: usize = 8;

/// Where the walk from a read toward the definitions that reach it goes from a key.
enum Step<'a> {
    /// The key's value comes from this other key.
    Next(Idx<Key>),
    /// The key joins the values of these branches.
    Join(&'a [BranchInfo]),
    /// The key joins the value entering a loop and the values its back edges carry.
    LoopJoin(&'a LoopPhi),
    /// A class body looks in the class namespace before the module and builtins.
    ClassFallback(&'a ClassFallback),
    /// The key is a definition, or a value computed in place of one.
    End,
    /// The key is a definition, an import, whose module also has the submodules that this other
    /// key, an earlier import of it under the same name, gives it.
    EndThen(Idx<Key>),
    /// The key is a definition, an import under another name, whose module also has the submodules
    /// that the imports from this other key back load (see `submodule_imports`).
    EndThenSubmodules(Idx<Key>),
}

impl Step<'_> {
    /// Where a chain of single steps that reaches `key`, the key of this step, ends, unless the
    /// chain goes on.
    fn chain_end(&self, key: Idx<Key>) -> Option<ChainEnd> {
        match self {
            Step::Next(_) => None,
            Step::End => Some(ChainEnd::End(key)),
            Step::Join(_)
            | Step::LoopJoin(_)
            | Step::ClassFallback(_)
            | Step::EndThen(_)
            | Step::EndThenSubmodules(_) => Some(ChainEnd::Fork(key)),
        }
    }
}

/// Where a chain of single steps ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChainEnd {
    /// At a key from which a walk goes on to more than one key: a join, to its branches, or an
    /// import that ends the walk and goes on to an earlier import too.
    Fork(Idx<Key>),
    /// At a key that ends a walk.
    End(Idx<Key>),
}

impl Bindings {
    /// Whether the name read at `read` is set there, for a read whose usage checks initialization:
    /// the answer the binder gave when it bound the read, which typing uses (for `Deferred`, the
    /// read's `KeyExpect::UninitializedCheck` holds the paths the solver decides). A read in a
    /// runtime-evaluated annotation is not covered, although typing may report it as unbound.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Whether a read's name is set has no consumer outside its tests yet."
        )
    )]
    pub(crate) fn initialization(&self, read: ShortIdentifier) -> Option<InitializationStatus> {
        Some(match self.read(read)?.initialization {
            ReadInitialization::NotChecked => return None,
            ReadInitialization::Set => InitializationStatus::Initialized,
            ReadInitialization::PossiblyUnset => InitializationStatus::PossiblyUninitialized,
            ReadInitialization::Unset => InitializationStatus::Uninitialized,
            ReadInitialization::Deferred => {
                let idx = self.key_to_idx(&KeyExpect::UninitializedCheck(read.range()));
                let BindingExpect::UninitializedCheck { unset_nodes, .. } = self.get(idx) else {
                    unreachable!("a deferred read's expectation is its uninitialized check")
                };
                InitializationStatus::Deferred(unset_nodes.clone())
            }
        })
    }

    /// A walk over this module's bindings that answers which definitions reach its reads, which
    /// reuses its buffers from one read to the next.
    pub(crate) fn use_def(&self) -> UseDefWalk<'_> {
        UseDefWalk {
            bindings: self,
            seen: SmallSet::new(),
            pending: Vec::new(),
            definitions: Vec::new(),
            chain_keys: Vec::new(),
            chain_ends: SmallMap::new(),
        }
    }

    /// Where the walk goes from `idx` (see `UseDefWalk::reaching_definitions`). With `JOINS_OF_ONE`
    /// false, a join of narrows of one value, and a loop's phi whose back edges only write facets
    /// of the value entering the loop, are joins of their branches, which all lead back to that
    /// value.
    fn use_def_step<const JOINS_OF_ONE: bool>(&self, idx: Idx<Key>) -> Step<'_> {
        let key = self.idx_to_key(idx);
        match self.get(idx) {
            // A definition that takes its value from another key, such as the target of a
            // comprehension, is still where the name is set.
            Binding::Forward(target)
            | Binding::PromoteForward(target)
            | Binding::ForwardToFirstUse(target)
                if !matches!(key, Key::Definition(_)) =>
            {
                Step::Next(*target)
            }
            Binding::Narrow(target, ..) => Step::Next(*target),
            Binding::FieldRead { receiver, .. } => Step::Next(*receiver),
            Binding::FlowCheckpoint(checkpoint) => Step::Next(checkpoint.target),
            // Every branch of a narrow-only join leads back to the same definitions as its base.
            Binding::Phi(JoinStyle::NarrowOf(base), ..) if JOINS_OF_ONE => Step::Next(*base),
            Binding::Gated(gated) => Step::Next(gated.1),
            Binding::ClearFacets(cleared) => Step::Next(cleared.0),
            Binding::Phi(_, branches, _) => Step::Join(branches),
            Binding::LoopPhi(phi) if JOINS_OF_ONE && phi.written_facets.is_some() => {
                Step::Next(phi.entering)
            }
            Binding::LoopPhi(phi) => Step::LoopJoin(phi),
            Binding::ClassFallback(fallback) => Step::ClassFallback(fallback),
            Binding::AssignToAttribute(..) | Binding::AssignToSubscript(..)
                if let Key::FacetAssign(root) = key
                    && let Some(read) = self.read_target(*root) =>
            {
                Step::Next(read)
            }
            Binding::Delete(target)
                if let Expr::Attribute(_) = &**target
                    && let Some((root, _)) = identifier_and_chain_prefix_for_expr(target)
                    && let Some(read) = self.read_target(ShortIdentifier::new(&root)) =>
            {
                Step::Next(read)
            }
            Binding::TypeAliasRef(alias)
                if let Some(definition) = self.key_to_idx_hashed_opt(Hashed::new(
                    &Key::Definition(ShortIdentifier::from_text_range(KeyTypeAlias::range_with(
                        alias.key_type_alias,
                        self,
                    ))),
                )) =>
            {
                Step::Next(definition)
            }
            Binding::ClassDef(class, _)
                if matches!(key, Key::ComputedRead(_))
                    && let Some(definition) = self.key_to_idx_hashed_opt(Hashed::new(
                        &Key::Definition(self.idx_to_key(*class).0),
                    )) =>
            {
                Step::Next(definition)
            }
            // An import binds the name to a module, which also has the submodules of the module that
            // an earlier import of it bound the name to: `import a.b` after `import a`, and a module
            // alias that `import a.b` makes of an earlier `import a as c`. The import is a
            // definition, and the earlier import's definitions reach the name through it.
            Binding::Module(module)
                if let Some(earlier) = module.2
                    && !matches!(key, Key::Definition(_)) =>
            {
                Step::EndThen(earlier)
            }
            // `import a as c` after an import of `a` binds `c` to that module, which has the
            // submodules that the imports of `a` loaded: those imports reach `c` too, and an
            // import of `a` alone does not.
            Binding::Module(module) if let Some(earlier) = module.2 => {
                Step::EndThenSubmodules(earlier)
            }
            // Any other binding ends the walk. Where the walk starts at the value of a name, that
            // is a definition, or the value computed in place of one for a name with no definition
            // (see `UseDefWalk::reaching_definitions`): the other bindings here are never the value
            // of a name.
            Binding::Forward(_)
            | Binding::PromoteForward(_)
            | Binding::ForwardToFirstUse(_)
            | Binding::AttributeEffect(..)
            | Binding::AssignToAttribute(..)
            | Binding::AssignToSubscript(..)
            | Binding::Delete(_)
            | Binding::TypeAliasRef(_)
            | Binding::ClassDef(..)
            | Binding::Expr(..)
            | Binding::MultiTargetAssign(..)
            | Binding::LegacyTParam(..)
            | Binding::IterableValueLoop(..)
            | Binding::ContextValue(..)
            | Binding::UnpackedValue(..)
            | Binding::AnnotatedType(..)
            | Binding::AugAssign(..)
            | Binding::Global(..)
            | Binding::TypeParameter(..)
            | Binding::Function { .. }
            | Binding::Import(..)
            | Binding::PatternCapture(..)
            | Binding::PatternMatchMappingRest(..)
            | Binding::Module(..)
            | Binding::NameAssign(..)
            | Binding::TypeAlias(..)
            | Binding::ExceptionHandler(..)
            | Binding::LambdaParameter(..)
            | Binding::StaticLambdaParameter(..)
            | Binding::TypeLevelLambdaParameter(..)
            | Binding::FunctionParameter(..)
            | Binding::Sentinel(..)
            | Binding::Any(..)
            | Binding::Quantified(..)
            | Binding::ClassBodyUnknownName(..)
            | Binding::StmtExpr(..)
            | Binding::None
            | Binding::ReturnExplicit(..)
            | Binding::ReturnImplicit(..)
            | Binding::ReturnType(..)
            | Binding::ContextExit(..)
            | Binding::SuperInstance(..)
            | Binding::PatternMatchMapping(..)
            | Binding::PatternMatchClassPositional(..)
            | Binding::PatternMatchClassKeyword(..)
            | Binding::ExceptionClass(..)
            | Binding::UsageLink(..)
            | Binding::Exhaustive(..)
            | Binding::SuppressedException(..)
            | Binding::BranchTest(..)
            | Binding::BranchEnd(..)
            | Binding::FunctoolsWrapperMutation(..) => Step::End,
        }
    }

    /// How a test listing describes the definition `idx`, or `None` for an import of a builtin:
    /// its `line:column`, with its kind when it is not an assignment.
    #[cfg(test)]
    fn describe_definition(&self, idx: Idx<Key>) -> Option<String> {
        let module = self.module();
        let at = module.display_pos(self.idx_to_key(idx).range().start());
        let described = match (self.idx_to_key(idx), self.get(idx)) {
            (Key::Import(_), Binding::Import(import))
                if import.module == ModuleName::builtins() =>
            {
                return None;
            }
            (Key::Import(_) | Key::ModuleAlias(_) | Key::OverlayImport(_), _) => {
                format!("import {at}")
            }
            (Key::Definition(_), Binding::FunctionParameter(_)) => {
                format!("parameter {at}")
            }
            (Key::Definition(_), Binding::Import(_) | Binding::Module(..)) => {
                format!("import {at}")
            }
            (Key::Definition(_), Binding::LambdaParameter(..)) => "lambda parameter".to_owned(),
            (Key::Definition(_), _) => at.to_string(),
            (Key::Delete(_), _) => format!("del {at}"),
            (Key::ImplicitGlobal(_), _) => "module attribute".to_owned(),
            (Key::ComputedRead(_), _) | (Key::MutableCapture(_), Binding::Any(_)) => {
                "no definition".to_owned()
            }
            (key, _) => module.display(key).to_string(),
        };
        Some(described)
    }

    /// A listing of every name read of the module, in source order, with the definitions that
    /// reach it (`UseDefWalk::reaching_definitions`), for tests. Reads that only builtins reach
    /// are left out.
    #[cfg(test)]
    pub(crate) fn debug_use_def(&self) -> String {
        let module = self.module();
        let mut reads: Vec<ShortIdentifier> = self.reads().map(|(read, _)| read).collect();
        reads.sort_by_key(|read| read.range().start());
        let mut walk = self.use_def();
        let mut out = String::new();
        for read in reads {
            let definitions: Vec<String> = walk
                .reaching_definitions(read)
                .expect("a read of the module")
                .iter()
                .filter_map(|idx| self.describe_definition(*idx))
                .collect();
            if definitions.is_empty() {
                continue;
            }
            out.push_str(&format!(
                "{} {}: {}\n",
                module.display_pos(read.range().start()),
                module.code_at(read.range()),
                definitions.join(", ")
            ));
        }
        out
    }
}

impl Bindings {
    /// The reads that each key of the module reaches (see `DefUseIndex`), from one walk over all
    /// of the module's reads.
    pub(crate) fn def_use_index(&self) -> DefUseIndex {
        let mut walk = self.use_def();
        let mut uses = Vec::new();
        for (read, _) in self.reads() {
            let definitions = walk
                .reaching_definitions(read)
                .expect("a read of the module");
            uses.extend(definitions.iter().map(|definition| (*definition, read)));
        }
        uses.sort_unstable_by_key(|(definition, read)| (definition.idx(), read.range().start()));
        // The count of each key's uses, at the index after the key's, summed into where the uses
        // of each key start.
        let mut counts = vec![0usize; self.keys::<Key>().len() + 1];
        for (definition, _) in &uses {
            counts[definition.idx() + 1] += 1;
        }
        let mut total = 0;
        let starts = counts
            .into_iter()
            .map(|count| {
                total += count;
                u32::try_from(total).expect("a module has fewer than 2^32 uses")
            })
            .collect();
        let mut imports: Vec<Idx<Key>> = uses
            .iter()
            .map(|(definition, _)| *definition)
            .filter(|definition| matches!(self.get(*definition), Binding::Import(_)))
            .collect();
        imports.dedup();
        DefUseIndex {
            starts,
            reads: uses.into_iter().map(|(_, read)| read).collect(),
            imports: imports.into_boxed_slice(),
        }
    }

    /// A listing of every definition of the module that a read reaches, in source order, with the
    /// reads it reaches (`DefUseIndex::uses`), for tests. Imports of builtins are left out.
    #[cfg(test)]
    pub(crate) fn debug_def_use_index(&self) -> String {
        let module = self.module();
        let index = self.def_use_index();
        let mut definitions: Vec<Idx<Key>> = self
            .keys::<Key>()
            .filter(|idx| !index.uses(*idx).is_empty())
            .collect();
        definitions.sort_by_key(|idx| (self.idx_to_key(*idx).range().start(), idx.idx()));
        definitions
            .into_iter()
            .filter_map(|idx| {
                let described = self.describe_definition(idx)?;
                let uses: Vec<String> = index
                    .uses(idx)
                    .iter()
                    .map(|read| module.display_pos(read.range().start()).to_string())
                    .collect();
                Some(format!(
                    "{described} {}: {}\n",
                    module.code_at(self.idx_to_key(idx).range()),
                    uses.join(", ")
                ))
            })
            .collect()
    }
}

impl Bindings {
    /// The imports among `shadowed`, each replaced by the same import before anything read it, that
    /// no read of the module reaches either: a read after the later import reaches it alone (see
    /// `BindingsBuilder::past_same_imports`), but a read can still reach the earlier one, as a
    /// function's read of a module name reaches every definition of it.
    pub(crate) fn unused_shadowed_imports(&self, shadowed: &[ShadowedImport]) -> Vec<UnusedImport> {
        if shadowed.is_empty() {
            return Vec::new();
        }
        let mut reached = vec![false; shadowed.len()];
        let mut walk = self.use_def();
        for (_, entry) in self.reads() {
            let _ = walk.walk(entry.target, |end| {
                let end_key = self.idx_to_key(end);
                for (import, reached) in shadowed.iter().zip(&mut reached) {
                    // An import of a submodule also adds it to the module's other names, as module
                    // aliases at the import (see `Key::ModuleAlias`), which keep the import used.
                    *reached |= import.key == end
                        || matches!(end_key, Key::ModuleAlias(alias) if alias.1 == import.range);
                }
                ControlFlow::Continue(())
            });
            if reached.iter().all(|reached| *reached) {
                break;
            }
        }
        shadowed
            .iter()
            .zip(reached)
            .filter(|(_, reached)| !reached)
            .map(|(import, _)| UnusedImport {
                name: import.name.clone(),
                range: import.range,
            })
            .collect()
    }
}

/// The inverse of `UseDefWalk::reaching_definitions` over every name read of a module: for each key
/// of the module, the reads that it reaches, in source order. A key that ends no walk reaches none.
/// Use-def chains go from a read to the definitions that reach it, as `UseDefWalk` walks them, and
/// def-use chains go from a definition to the reads that it reaches, as this index holds them.
///
/// The reads are those of the binder's read table, with its semantics. A `del` of a name, and an
/// augmented assignment to it, read the name too. A function defined in the name's scope reads it
/// whenever it is called, so its reads are uses of every definition of the name in the scope. A
/// lambda or a comprehension reads the name where it is created, as typing does: after
/// `f = lambda: foo` and `foo += 1`, the lambda is not among the uses of the second definition, so
/// a consumer that looks for definitions with no uses has to allow for lambdas created before them.
#[derive(Debug)]
pub(crate) struct DefUseIndex {
    /// The reads that the key with index `i` reaches are `reads[starts[i]..starts[i + 1]]`.
    starts: Box<[u32]>,
    reads: Box<[ShortIdentifier]>,
    /// The keys that reach a read and import a name from a module, in index order.
    imports: Box<[Idx<Key>]>,
}

impl DefUseIndex {
    /// The keys that reach a read and import a name from a module: the definitions here that
    /// stand for one in another module, or, through an import there, for one in this module.
    pub(crate) fn imports(&self) -> &[Idx<Key>] {
        &self.imports
    }

    /// The reads that `definition` reaches, in source order.
    pub(crate) fn uses(&self, definition: Idx<Key>) -> &[ShortIdentifier] {
        let i = definition.idx();
        &self.reads[self.starts[i] as usize..self.starts[i + 1] as usize]
    }
}

/// See `Bindings::scoped_name_of`.
#[derive(Clone, Copy)]
pub(crate) struct ScopedName<'a> {
    pub(crate) first: TextRange,
    pub(crate) definitions: &'a [Idx<Key>],
    pub(crate) captures: &'a [TextRange],
}

/// The scoped names of a module (see `Bindings::scoped_name_of`), built the first time one is
/// asked for.
#[derive(Debug)]
pub(crate) struct ScopedNames {
    /// The scoped name of each definition and capture, by its range.
    of: SmallMap<TextRange, u32>,
    /// For each scoped name, the range of its first definition, where its definitions start and
    /// end in `definitions`, and where its captures start and end in `captures`.
    scoped_names: Vec<(TextRange, (u32, u32), (u32, u32))>,
    definitions: Vec<Idx<Key>>,
    captures: Vec<TextRange>,
}

impl ScopedNames {
    pub(crate) fn new(bindings: &Bindings) -> Self {
        let definition_at = |range: TextRange| {
            bindings.key_to_idx_hashed_opt(Hashed::new(&Key::Definition(
                ShortIdentifier::from_text_range(range),
            )))
        };
        // The definitions and captures of each scoped name, by the range of its first definition. A
        // name that its scope defines more than once has an `Anywhere` binding that merges the
        // definitions.
        let mut scoped_names: SmallMap<TextRange, (SmallSet<Idx<Key>>, Vec<TextRange>)> =
            SmallMap::new();
        for idx in bindings.keys::<Key>() {
            let Key::Anywhere(name_and_range) = bindings.idx_to_key(idx) else {
                continue;
            };
            let Binding::Phi(_, branches, _) = bindings.get(idx) else {
                unreachable!("An Anywhere binding must merge assignments");
            };
            let (definitions, _) = scoped_names.entry(name_and_range.1).or_default();
            // A parameter is bound before the scope's other definitions, so the merge leaves it
            // out, but it is the first definition.
            definitions.extend(definition_at(name_and_range.1));
            definitions.extend(branches.iter().map(|branch| branch.value_key));
        }
        // Each captured definition has no capture of its own, so it is the first definition of a
        // scoped name, which has no `Anywhere` binding if its scope defines the name once.
        for (occurrence, captured) in bindings.captured_definitions() {
            let (_, captures) = scoped_names.entry(*captured).or_insert_with(|| {
                let name = Name::new(bindings.module().code_at(*occurrence));
                let import = Key::Import(Box::new((name, *captured)));
                let definition = definition_at(*captured)
                    .or_else(|| bindings.key_to_idx_hashed_opt(Hashed::new(&import)));
                (definition.into_iter().collect(), Vec::new())
            });
            captures.push(*occurrence);
        }
        let mut of = SmallMap::new();
        let mut ranges = Vec::with_capacity(scoped_names.len());
        let mut all_definitions = Vec::new();
        let mut all_captures = Vec::new();
        for (first, (definitions, captures)) in scoped_names {
            let scoped_name = ranges.len() as u32;
            let definitions_start = all_definitions.len() as u32;
            let captures_start = all_captures.len() as u32;
            of.insert(first, scoped_name);
            for idx in definitions {
                of.insert(bindings.idx_to_key(idx).range(), scoped_name);
                all_definitions.push(idx);
            }
            for range in captures {
                of.insert(range, scoped_name);
                all_captures.push(range);
            }
            ranges.push((
                first,
                (definitions_start, all_definitions.len() as u32),
                (captures_start, all_captures.len() as u32),
            ));
        }
        Self {
            of,
            scoped_names: ranges,
            definitions: all_definitions,
            captures: all_captures,
        }
    }

    /// See `Bindings::scoped_name_of`.
    pub(crate) fn get(&self, range: TextRange) -> Option<ScopedName<'_>> {
        let scoped_name = *self.of.get(&range)?;
        let (first, (start, end), (captures_start, captures_end)) =
            self.scoped_names[scoped_name as usize];
        Some(ScopedName {
            first,
            definitions: &self.definitions[start as usize..end as usize],
            captures: &self.captures[captures_start as usize..captures_end as usize],
        })
    }
}

/// A walk over one module's bindings from its reads to the definitions that reach them, with the
/// buffers it reuses from one read to the next.
///
/// Many reads can share one long chain of single steps, such as a name narrowed by each of many
/// consecutive `if` statements and read after each. A walk along such a chain records, for the
/// chain's keys, the key where the chain ends, so that a later walk goes from such a key straight
/// to the chain's end instead of walking back through all of it. Where a chain of single steps
/// ends depends only on the bindings, so a walk finds the same ends in the same order whatever
/// earlier walks recorded, and the records hold at most one key for each key of the module.
pub(crate) struct UseDefWalk<'a> {
    bindings: &'a Bindings,
    /// The joins that the current walk has passed. Every cycle passes one, so a chain of single
    /// steps needs no record.
    seen: SmallSet<Idx<Key>>,
    /// The branches of those joins that the current walk has yet to follow.
    pending: Vec<Idx<Key>>,
    /// The definitions that the latest walk found.
    definitions: Vec<Idx<Key>>,
    /// The keys past `LONG_CHAIN_STEPS` steps of the chain of single steps that the walk is on,
    /// whose end the walk has yet to reach.
    chain_keys: Vec<Idx<Key>>,
    /// For each key of a long chain of single steps that a walk passed, where the chain ends.
    chain_ends: SmallMap<Idx<Key>, ChainEnd>,
}

impl<'a> UseDefWalk<'a> {
    /// The bindings that the walk walks over.
    pub(crate) fn bindings(&self) -> &'a Bindings {
        self.bindings
    }

    /// The definitions that reach the name read `read`, in source order, or `None` if `read` is
    /// not a name read of this module.
    ///
    /// The walk starts at the key whose answer is the read's type and passes:
    /// - forwards to another value, by a phi, a mutable capture or a key computed for reads;
    /// - narrows, to the value they refine, and a value after `finally` with the narrows of the
    ///   attributes or items the `finally` body assigns forgotten, to that value;
    /// - phis, to their branches: for a loop's phi, the value entering the loop and those its back
    ///   edges carry. A join of a name's definitions anywhere in its scope (what a deferred read
    ///   sees) and the merge that a loop's back edge carries without the loop's phi are phis too,
    ///   and so is the empty join that a name unset entering a loop has there, which reaches
    ///   nothing. A join of narrows of one value, and a loop's phi whose back edges only write
    ///   facets of the value entering the loop, pass to that value, to which all their branches
    ///   lead;
    /// - a class body's read of a name the class may leave unset, to the class's binding first,
    ///   then the module's or the builtins' binding;
    /// - a value that a join takes only where its path's gate is not `Never`, to the value;
    /// - an assignment to an attribute or item of the name, and a deletion of an attribute, to the
    ///   value of the name that it writes into, which the read of the name in its target sees;
    /// - a reference to a type alias, to the alias's definition, and a reference to a class in its
    ///   own decorators, to the class's definition.
    ///
    /// An import whose module has the submodules that an earlier import of it gives it, as
    /// `import a.b` after `import a` does, is a definition, and the walk also passes it to the
    /// earlier import. An import under another name, as `import a as c` after imports of `a`, passes
    /// only to those earlier imports that load a submodule. The binder links an import past an
    /// earlier import of the same module, which adds nothing (see
    /// `BindingsBuilder::past_same_imports`): after `import os` and `import os`, a read after them
    /// reaches the second alone.
    ///
    /// Any other key ends the walk: a definition (a `del` of the name included), or, for a name
    /// with no definition (one found nowhere, or read in unreachable code), the value computed in
    /// place of one, for the read alone or for a `global` or `nonlocal` declaration of the name.
    ///
    /// The walk follows every branch of a phi and every gated value without consulting whether the
    /// path reaches the merge, which only the solver's answers for termination keys decide.
    pub(crate) fn reaching_definitions(&mut self, read: ShortIdentifier) -> Option<&[Idx<Key>]> {
        let bindings = self.bindings;
        let start = bindings.read(read)?.target;
        let mut definitions = mem::take(&mut self.definitions);
        definitions.clear();
        let _ = self.walk(start, |idx| {
            debug_assert!(
                matches!(
                    bindings.idx_to_key(idx),
                    Key::Definition(_)
                        | Key::Import(_)
                        | Key::ModuleAlias(_)
                        | Key::OverlayImport(_)
                        | Key::ImplicitGlobal(_)
                        | Key::Delete(_)
                        | Key::MutableCapture(_)
                        | Key::ComputedRead(_)
                ),
                "the walk from a read ends only at a definition or at the value computed in place of one, not at {:?}",
                bindings.idx_to_key(idx)
            );
            definitions.push(idx);
            ControlFlow::Continue(())
        });
        if definitions.len() > 1 {
            sort_in_source_order(self.bindings, &mut definitions);
        }
        if cfg!(debug_assertions) {
            // A join of narrows of one value passes straight to that value, to which the binder
            // makes each of its branches lead. A walk that follows every branch, and records and
            // skips no chains, finds the same definitions.
            let mut every_branch = Vec::new();
            let _ = self.bindings.use_def().walk_with::<false>(start, |idx| {
                every_branch.push(idx);
                ControlFlow::Continue(())
            });
            sort_in_source_order(self.bindings, &mut every_branch);
            debug_assert_eq!(
                definitions, every_branch,
                "the walk's shortcuts change which definitions reach the read"
            );
        }
        self.definitions = definitions;
        Some(&self.definitions)
    }

    /// Walks from `start` toward the definitions that reach it (see `reaching_definitions`),
    /// calling `end` at each key that ends the walk, and stops when `end` breaks. A definition
    /// that several paths reach may be passed to `end` more than once.
    ///
    /// Ends are found nearest first: the first branch of a phi, and the value entering a loop,
    /// come before the others, so a caller that stops at the first end of a read in a loop gets
    /// the value from before the loop, and an import comes before the earlier import that it
    /// extends.
    pub(crate) fn walk(
        &mut self,
        start: Idx<Key>,
        end: impl FnMut(Idx<Key>) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        self.walk_with::<true>(start, end)
    }

    /// `walk`, or with `JOINS_OF_ONE` false, a walk that follows every branch of the joins that
    /// `walk` passes straight to their value (see `Bindings::use_def_step`).
    fn walk_with<const JOINS_OF_ONE: bool>(
        &mut self,
        start: Idx<Key>,
        mut end: impl FnMut(Idx<Key>) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        if !self.seen.is_empty() {
            if self.seen.len() > MAX_KEPT_SEEN {
                self.seen = SmallSet::new();
            } else {
                self.seen.clear();
            }
        }
        self.pending.clear();
        self.chain_keys.clear();
        let bindings = self.bindings;
        let mut current = start;
        // The steps since the walk last took a branch from `pending`.
        let mut chain = 0;
        loop {
            let step = bindings.use_def_step::<JOINS_OF_ONE>(current);
            if !self.chain_keys.is_empty()
                && let Some(chain_end) = step.chain_end(current)
            {
                // The chain of single steps that the walk is on ends here.
                self.end_chain(chain_end);
            }
            match step {
                Step::Next(next) => {
                    chain += 1;
                    if chain < LONG_CHAIN_STEPS {
                        current = next;
                        continue;
                    }
                    if let Some(next) =
                        self.long_chain_step::<JOINS_OF_ONE>(current, next, chain, &mut end)?
                    {
                        current = next;
                        continue;
                    }
                }
                Step::End => end(current)?,
                Step::EndThen(earlier) => {
                    end(current)?;
                    current = earlier;
                    chain = 0;
                    continue;
                }
                Step::EndThenSubmodules(earlier) => {
                    end(current)?;
                    submodule_imports(|idx| Some(bindings.get(idx)), earlier, &mut end)?;
                }
                Step::Join(branches) => {
                    if self.seen.insert(current) {
                        // Popped in order, the first branch first.
                        self.pending
                            .extend(branches.iter().rev().map(|branch| branch.value_key));
                    }
                }
                Step::ClassFallback(fallback) => {
                    if self.seen.insert(current) {
                        self.pending.push(fallback.module);
                        self.pending.push(fallback.class);
                    }
                }
                Step::LoopJoin(phi) => {
                    if self.seen.insert(current) {
                        // Popped in order, the value entering the loop first.
                        self.pending.extend(
                            phi.branches
                                .iter()
                                .rev()
                                .filter(|branch| **branch != phi.entering),
                        );
                        self.pending.push(phi.entering);
                    }
                }
            }
            chain = 0;
            match self.pending.pop() {
                Some(branch) => current = branch,
                None => return ControlFlow::Continue(()),
            }
        }
    }

    /// The walk's step from `current` to `next`, past `LONG_CHAIN_STEPS` steps of a chain of single
    /// steps: to the join where the chain ends, if a walk recorded it, after `end` saw the key that
    /// ends the walk where the chain ends instead, if a walk recorded that, or else to `next`, or
    /// nowhere, for a chain that loops. Out of line, so that the loop of a walk along short chains
    /// keeps its state in registers.
    #[cold]
    #[inline(never)]
    fn long_chain_step<const JOINS_OF_ONE: bool>(
        &mut self,
        current: Idx<Key>,
        next: Idx<Key>,
        chain: usize,
        end: &mut impl FnMut(Idx<Key>) -> ControlFlow<()>,
    ) -> ControlFlow<(), Option<Idx<Key>>> {
        // A chain of more single steps than the module has keys repeats a key, which only a cycle
        // of single steps does, and the phi of a loop breaks every cycle.
        let keys = self.bindings.keys::<Key>().len();
        debug_assert!(
            chain <= keys,
            "a chain of single steps loops without a join"
        );
        if chain > keys {
            self.chain_keys.clear();
            return ControlFlow::Continue(None);
        }
        // The walk that checks the shortcuts of `walk` takes no shortcuts along chains either.
        if !JOINS_OF_ONE {
            return ControlFlow::Continue(Some(next));
        }
        self.chain_keys.push(current);
        let Some(&chain_end) = self.chain_ends.get(&next) else {
            return ControlFlow::Continue(Some(next));
        };
        self.end_chain(chain_end);
        ControlFlow::Continue(match chain_end {
            ChainEnd::Fork(fork) => Some(fork),
            ChainEnd::End(definition) => {
                end(definition)?;
                None
            }
        })
    }

    /// Records `chain_end` as where the chain of single steps from each key of `chain_keys` ends.
    fn end_chain(&mut self, chain_end: ChainEnd) {
        // Record from the end back. Each key's successor is then either the end itself or
        // a key whose end we already checked. Rewalking the suffix on every cache hit would
        // make indexing a long chain quadratic in debug builds.
        for key in self.chain_keys.drain(..).rev() {
            #[cfg(debug_assertions)]
            {
                let expected = match self.bindings.use_def_step::<true>(key) {
                    Step::Next(next) => self
                        .chain_ends
                        .get(&next)
                        .copied()
                        .or_else(|| self.bindings.use_def_step::<true>(next).chain_end(next)),
                    _ => None,
                };
                debug_assert_eq!(expected, Some(chain_end));
            }
            self.chain_ends.insert(key, chain_end);
        }
    }

    /// The number of keys for which a walk recorded the end of their chain of single steps.
    #[cfg(test)]
    pub(crate) fn recorded_chain_keys(&self) -> usize {
        self.chain_ends.len()
    }
}

/// Calls `end` at each import that loads a submodule, such as `import a.b`, among `start` and the
/// earlier imports of the module that it links to, nearest first, where `binding` gives each key's
/// binding, and the search passes no key that `binding` has none for. A plain `import a` loads
/// none, and passes on to its own earlier import. These are the imports whose submodules a binding
/// of the module under another name, such as `import a as c` after them, has: the use-def walk
/// takes them as reaching `c`, and the binder counts them as used where `c` is.
pub(crate) fn submodule_imports<'b>(
    binding: impl Fn(Idx<Key>) -> Option<&'b Binding>,
    start: Idx<Key>,
    end: &mut impl FnMut(Idx<Key>) -> ControlFlow<()>,
) -> ControlFlow<()> {
    let mut pending = vec![start];
    let mut seen = SmallSet::new();
    while let Some(idx) = pending.pop() {
        if !seen.insert(idx) {
            continue;
        }
        match binding(idx) {
            Some(Binding::Module(module)) => {
                if module.0.as_str().contains('.') {
                    end(idx)?;
                }
                pending.extend(module.2);
            }
            Some(Binding::Phi(_, branches, _)) => {
                pending.extend(branches.iter().rev().map(|branch| branch.value_key));
            }
            Some(Binding::LoopPhi(phi)) => {
                pending.extend(
                    phi.branches
                        .iter()
                        .rev()
                        .filter(|branch| **branch != phi.entering),
                );
                pending.push(phi.entering);
            }
            Some(binding) => pending.extend(binding.forward_target()),
            None => {}
        }
    }
    ControlFlow::Continue(())
}

/// Sorts `definitions` in source order, without duplicates.
fn sort_in_source_order(bindings: &Bindings, definitions: &mut Vec<Idx<Key>>) {
    definitions.sort_by_key(|idx| {
        let range = bindings.idx_to_key(*idx).range();
        (range.start(), range.end(), *idx)
    });
    definitions.dedup();
}

/// For benchmarks: the bindings of one module, whose every name read `walk_every_read` walks to
/// the definitions that reach it.
#[doc(hidden)]
pub struct UseDefBench(Bindings);

impl UseDefBench {
    /// Binds `source` as a module of its own, without solving it. No other module exists for it,
    /// so a builtin that it reads is a name found nowhere.
    pub fn new(source: &str) -> Self {
        let module = Module::new(
            ModuleName::from_str("bench"),
            ModulePath::memory(PathBuf::from("bench.py")),
            Arc::new(source.to_owned()),
        );
        let sys_info = SysInfo::default();
        let errors = ErrorCollector::new(module.dupe(), ErrorStyle::Never);
        let (ast, _, _) = module_parse(
            &PhysicalLines::new(module.contents()),
            sys_info.version(),
            module.source_type(),
            &errors,
            false,
        );
        let exports = Exports::new(&ast.body, &module, false, sys_info.dupe(), false);
        Self(Bindings::new(
            ast,
            module,
            errors.finish(),
            None,
            &exports,
            &Solver::new(
                StepSettings {
                    check_unannotated_defs: true,
                    ..Default::default()
                },
                false,
            ),
            &NoModules,
            sys_info,
            ErrorStyle::Never,
            false,
            false,
        ))
    }

    /// Finds the definition that go-to-definition takes for every name read of the module, as
    /// references and the reports do, with one walk for all of them or a new walk for each, and
    /// returns how many have one.
    pub fn find_every_definition(&self, one_walk: bool) -> usize {
        let mut walk = self.0.use_def();
        self.0
            .reads()
            .filter(|(read, _)| {
                let target = self.0.read_target(*read).expect("a read of the module");
                if one_walk {
                    key_to_intermediate_definition(&mut walk, target).is_some()
                } else {
                    key_to_intermediate_definition(&mut self.0.use_def(), target).is_some()
                }
            })
            .count()
    }

    /// The number of name reads of the module.
    pub fn reads(&self) -> usize {
        self.0.reads().count()
    }

    /// Builds the module's def-use index, and returns how many uses it holds.
    pub fn index_every_read(&self) -> usize {
        let index = self.0.def_use_index();
        self.0.keys::<Key>().map(|idx| index.uses(idx).len()).sum()
    }

    /// Walks every name read of the module to the definitions that reach it, and returns how many
    /// definitions it found.
    pub fn walk_every_read(&self) -> usize {
        let mut walk = self.0.use_def();
        self.0
            .reads()
            .map(|(read, _)| {
                walk.reaching_definitions(read)
                    .map_or(0, |found| found.len())
            })
            .sum()
    }
}

/// The other modules of a module bound on its own: there are none.
struct NoModules;

impl LookupExport for NoModules {
    fn export_exists(&self, _module: ModuleName, _name: &Name) -> bool {
        false
    }

    fn module_exists(&self, module: ModuleName) -> FindingOrError<()> {
        FindingOrError::Error(FindError::missing_import(
            anyhow!("no other module exists"),
            module,
        ))
    }

    fn get_wildcard(&self, _module: ModuleName) -> Option<Arc<SmallSet<Name>>> {
        None
    }

    fn get_environment_wildcard(&self, _module: ModuleName) -> Option<Arc<SmallSet<Name>>> {
        None
    }

    fn get_every_export_untracked(&self, _module: ModuleName) -> Option<SmallSet<Name>> {
        None
    }

    fn get_every_export(&self, _module: ModuleName) -> Option<SmallSet<Name>> {
        None
    }

    fn defined_names(&self, _module: ModuleName) -> Option<SmallSet<Name>> {
        None
    }

    fn is_submodule_imported_implicitly(&self, _module: ModuleName, _name: &Name) -> bool {
        false
    }

    fn get_deprecated(&self, _module: ModuleName, _name: &Name) -> Option<Deprecation> {
        None
    }

    fn reexport_source(&self, _module: ModuleName, _name: &Name) -> Option<ModuleName> {
        None
    }

    fn is_implicit_reexport(&self, _module: ModuleName, _name: &Name) -> bool {
        false
    }

    fn private_export(&self, _module: ModuleName, _name: &Name) -> Option<ExportLocation> {
        None
    }

    fn is_special_export(&self, _module: ModuleName, _name: &Name) -> Option<SpecialExport> {
        None
    }

    fn export_origin(&self, module: ModuleName, name: &Name) -> ExportOrigin {
        ExportOrigin {
            origin: (module, name.clone()),
            is_final: false,
            final_has_declared_type: false,
            defined_under_environment: false,
            ends_at_definition: false,
        }
    }

    fn django_installed_apps(&self, _module: ModuleName) -> Vec<Box<str>> {
        Vec::new()
    }

    fn django_package_submodules(&self, _module: ModuleName) -> Vec<ModuleName> {
        Vec::new()
    }
}
