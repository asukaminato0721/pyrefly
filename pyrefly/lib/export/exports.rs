/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use std::fmt;
use std::fmt::Debug;
use std::fmt::Display;
use std::sync::Arc;

use pyrefly_graph::calculation::Calculation;
use pyrefly_python::ast::Ast;
use pyrefly_python::docstring::DocRanges;
use pyrefly_python::docstring::Docstring;
use pyrefly_python::dunder;
use pyrefly_python::module::Module;
use pyrefly_python::module_name::ModuleName;
use pyrefly_python::symbol_kind::SymbolKind;
use pyrefly_python::sys_info::SysInfo;
use pyrefly_types::function::Deprecation;
use ruff_python_ast::ExceptHandler;
use ruff_python_ast::Expr;
use ruff_python_ast::ExprAttribute;
use ruff_python_ast::ExprCall;
use ruff_python_ast::Operator;
use ruff_python_ast::Stmt;
use ruff_python_ast::name::Name;
use ruff_text_size::TextRange;
use ruff_text_size::TextSize;
use starlark_map::small_map::SmallMap;
use starlark_map::small_set::SmallSet;

use crate::export::definitions::DefinitionStyle;
use crate::export::definitions::Definitions;
use crate::export::definitions::DunderAllEntry;
use crate::export::definitions::DunderAllKind;
use crate::export::doc_ranges::visit_trailing_docstring;
use crate::export::special::SpecialExport;
use crate::export::symbols::FlatSymbols;
use crate::state::loader::FindingOrError;
use crate::state::module_timings::TimingScope;
use crate::state::pytest::PytestFixtureDefinition;
use crate::state::pytest::collect_pytest_fixture_definitions;
use crate::state::state::ModuleChanges;
use crate::state::state::NameDep;

/// Find the exports of a given module. Beware: these APIs record dependencies between modules during lookups. Using the
/// wrong API can lead to invalidation bugs.
pub(crate) trait LookupExport {
    /// Check if a specific export exists in a module. Records a dependency on `name` from `module` regardless of if it exists.
    fn export_exists(&self, module: ModuleName, name: &Name) -> bool;

    /// Check if a module exists and do nothing with it. Note: if we rely on the exports of `module`, we need to call
    /// `module_exists_and_record_export_dependency` instead.
    fn module_exists(&self, module: ModuleName) -> FindingOrError<()>;

    /// Get the wildcard exports for a module. Records a dependency on `module` regardless of if it exists.
    fn get_wildcard(&self, module: ModuleName) -> Option<Arc<SmallSet<Name>>>;

    /// Get `Exports::environment_wildcard` for a module. Records a dependency on `module`
    /// regardless of if it exists.
    fn get_environment_wildcard(&self, module: ModuleName) -> Option<Arc<SmallSet<Name>>>;

    /// Get all export names for a module. Records no dependencies.
    fn get_every_export_untracked(&self, module: ModuleName) -> Option<SmallSet<Name>>;

    /// Get all export names for a module. Records a dependency on which names the module exports.
    fn get_every_export(&self, module: ModuleName) -> Option<SmallSet<Name>>;

    /// Get the names that a module defines itself, rather than through a star import, other than
    /// implicit globals such as `__name__` and names defined only under
    /// `if __name__ == "__main__":`, which aren't exported. Records a dependency on which names the
    /// module defines.
    fn defined_names(&self, module: ModuleName) -> Option<SmallSet<Name>>;

    /// Check if a submodule is imported implicitly. Records a dependency on `name` from `module` regardless of if it exists.
    fn is_submodule_imported_implicitly(&self, module: ModuleName, name: &Name) -> bool;

    /// Get deprecation info for an export. Records a dependency on `name` from `module` regardless of if it exists.
    fn get_deprecated(&self, module: ModuleName, name: &Name) -> Option<Deprecation>;

    /// If `name` is a re-export, return the module it is re-exported from. Records a dependency on `name` from `module` regardless of if it exists.
    fn reexport_source(&self, module: ModuleName, name: &Name) -> Option<ModuleName>;

    /// Check if a name is only an *implicit* re-export (available via a plain
    /// import, not part of the module's public interface). Records a dependency
    /// on `name` from `module` regardless of if it exists.
    fn is_implicit_reexport(&self, module: ModuleName, name: &Name) -> bool;

    /// Get an export that is private in the immediate module's namespace. Records a
    /// dependency on the name's metadata, including its membership in an explicit `__all__`.
    fn private_export(&self, module: ModuleName, name: &Name) -> Option<ExportLocation>;

    /// Check if an export is a special export. Records a dependency on `name` from `module` regardless of if it exists.
    fn is_special_export(&self, module: ModuleName, name: &Name) -> Option<SpecialExport>;

    /// Get where an export originates. Records a dependency on `name` from `module` regardless of if it exists.
    fn export_origin(&self, module: ModuleName, name: &Name) -> ExportOrigin;

    /// A scope for computing a lazy calculation of the `Exports` of this lookup's module, as
    /// `Exports` is always given the lookup of its own module. See `ModuleTimings`.
    fn time_exports(&self) -> Option<TimingScope<'_>> {
        None
    }

    /// Collect static `INSTALLED_APPS` string entries from a Django settings module,
    /// following imports and re-exports. Records dependencies on every visited settings module.
    fn django_installed_apps(&self, module: ModuleName) -> Vec<Box<str>>;

    /// Return candidate submodules directly imported by a package (`__init__.py`),
    /// used to expand Django `models/` packages. Records a dependency on `module`.
    fn django_package_submodules(&self, module: ModuleName) -> Vec<ModuleName>;
}

pub(crate) const DJANGO_INSTALLED_APPS: Name = Name::new_static("INSTALLED_APPS");

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DjangoInstalledAppsItem {
    /// A literal app entry, e.g. `"accounts"` or `"project.books.apps.BooksConfig"`.
    Literal(Box<str>),
    /// Reference to `INSTALLED_APPS` imported from another module.
    Import(ModuleName),
    /// Removal of a literal app entry, e.g. `INSTALLED_APPS.remove("...")`.
    Remove(Box<str>),
}

/// Result of checking whether an export is `Final`, including the defining module and name
/// found by following re-export chains.
pub(crate) struct ExportOrigin {
    /// The module and name where the export is ultimately defined.
    pub(crate) origin: (ModuleName, Name),
    pub(crate) is_final: bool,
    /// Whether the export is `Final` with a declared type rather than an inferred one.
    pub(crate) final_has_declared_type: bool,
    /// Whether some module on the way to the export defines or imports the name inside an `if`
    /// whose tests depend on the environment, so another configuration may export another value.
    pub(crate) defined_under_environment: bool,
    /// Whether the chain ends at a definition, rather than at an imported module, a submodule,
    /// or nothing. Only a definition can hold a value that another module chose, such as a
    /// module.
    pub(crate) ends_at_definition: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct Export {
    pub(crate) location: TextRange,
    pub(crate) symbol_kind: Option<SymbolKind>,
    pub(crate) doc_ranges: DocRanges,
    pub(crate) deprecation: Option<Deprecation>,
    /// Whether the exported symbol is marked with the `Final` special form.
    pub(crate) is_final: bool,
    pub(crate) special_export: Option<SpecialExport>,
}

impl Export {
    /// Whether this is a module itself, which is defined at the start of its file, rather than a
    /// name that the module defines.
    pub(crate) fn is_module(&self) -> bool {
        self.symbol_kind == Some(SymbolKind::Module) && self.location == TextRange::default()
    }
}

/// Where is this export defined?
#[derive(Debug, Clone)]
pub(crate) enum ExportLocation {
    /// This export is defined in this module.
    ThisModule(Export),
    /// Export from another module ModuleName. If it's aliased, the old name (before the alias) is provided.
    OtherModule(ModuleName, Option<Name>),
}

#[derive(Debug)]
pub(crate) struct Exports {
    module_name: ModuleName,
    is_init: bool,
    /// The underlying definitions.
    /// Note that these aren't actually required, once we have calculated the other fields,
    /// but they take up very little space, so not worth the hassle to detect when
    /// calculation completes.
    definitions: Definitions,
    /// Names statically known to be in a partially resolvable explicit `__all__`.
    partially_known_dunder_all: SmallSet<Name>,
    /// Names statically known to be in a user-defined explicit `__all__`.
    explicit_dunder_all_names: Option<SmallSet<Name>>,
    /// Names that are available via `from <this_module> import *`
    wildcard: Calculation<Arc<SmallSet<Name>>>,
    /// See `Exports::environment_wildcard`.
    environment_wildcard: Calculation<Arc<SmallSet<Name>>>,
    /// Names that are available via `from <this_module> import <name>` along with their locations
    exports: Calculation<Arc<SmallMap<Name, ExportLocation>>>,
    // The fields below are derived from the AST but are not exports. They live
    // here because `Exports` is the only per-module artifact that is always
    // available: `Module` does not carry the AST, and the AST itself is evicted
    // once answers are computed unless the module is required at `Everything`.
    /// The range of this module's docstring, if it has one. Docstrings for the
    /// exports themselves are stored in `exports`.
    docstring_range: Option<TextRange>,
    /// Trailing docstrings by declaration site, including sites not selected as exports.
    declaration_docstrings: SmallMap<TextRange, TextRange>,
    /// Flat table of supported source declarations, including nested ones such
    /// as methods, backing IDE symbol features. Built only while indexing a
    /// first-party module; `None` everywhere else.
    symbols: Option<FlatSymbols>,
    /// Fixture metadata remains available after the module AST is evicted.
    pytest_fixtures: Vec<PytestFixtureDefinition>,
    /// For a partial shape-stub file, the module beneath it. Every name that the module beneath
    /// exports and the file doesn't define is also a name of the file.
    upstream: Option<ModuleName>,
    /// Static `INSTALLED_APPS` entries extracted from Django settings modules.
    /// `None` for modules that do not define or mutate `INSTALLED_APPS`.
    django_installed_apps: Option<Box<[DjangoInstalledAppsItem]>>,
}

impl Display for Exports {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for x in self.definitions.dunder_all.entries.iter() {
            match x {
                DunderAllEntry::Name(_, x, _) => writeln!(f, "export {x}")?,
                DunderAllEntry::Module(_, x) => writeln!(f, "from {x} import *")?,
                DunderAllEntry::Remove(_, x, _) => writeln!(f, "unexport {x}")?,
            }
        }
        Ok(())
    }
}

impl Exports {
    /// When `build_symbols` is true, retain the flat table of supported source
    /// declarations used by IDE symbol features; exports are always built. `is_partial` says
    /// whether the module is a partial shape-stub file.
    pub(crate) fn new(
        x: &[Stmt],
        module_info: &Module,
        is_partial: bool,
        sys_info: SysInfo,
        build_symbols: bool,
    ) -> Self {
        let mut definitions = Definitions::new(
            x,
            module_info.name(),
            module_info.path().is_init(),
            true,
            sys_info,
        );
        let mut declaration_docstrings = SmallMap::new();
        for (i, stmt) in x.iter().enumerate() {
            visit_trailing_docstring(stmt, &x[i + 1..], |name, docstring| {
                declaration_docstrings.insert(name.range, docstring);
            });
        }
        definitions.inject_implicit_globals();
        let partially_known_dunder_all = Self::get_partially_known_dunder_all(&definitions);
        let explicit_dunder_all_names = Self::compute_explicit_dunder_all_names(&definitions);
        definitions.ensure_dunder_all(module_info.path().style());
        let upstream = is_partial.then(|| ModuleName::upstream(module_info.name()));
        // Without an `__all__` of its own, a partial file's star imports also import those of the
        // module beneath it.
        if let Some(upstream) = upstream
            && definitions.dunder_all.kind != DunderAllKind::Specified
        {
            definitions
                .dunder_all
                .entries
                .push(DunderAllEntry::Module(TextRange::default(), upstream));
        }
        if module_info.name() == ModuleName::builtins() {
            // The `builtins` module is a bit weird. It has no `__all__` in TypeShed,
            // if you do `from builtins import *` it behaves weirdly, and things that
            // would otherwise be hidden show up.
            //
            // Eventually it would be good to make TypeShed the source of truth, but
            // until then, manually extend the synthetic `__all__` to match runtime.
            definitions.extend_dunder_all(&[
                Name::new_static("__build_class__"),
                Name::new_static("__import__"),
            ]);
        }

        let symbols = build_symbols.then(|| FlatSymbols::new(x));
        let django_installed_apps = if definitions.definitions.contains_key(&DJANGO_INSTALLED_APPS)
            || (!definitions.import_all.is_empty() && has_installed_apps_mutation(x))
        {
            collect_django_installed_apps(x, module_info.name(), module_info.path().is_init())
        } else {
            None
        };

        Self {
            module_name: module_info.name(),
            is_init: module_info.path().is_init(),
            definitions,
            partially_known_dunder_all,
            explicit_dunder_all_names,
            wildcard: Calculation::new(),
            environment_wildcard: Calculation::new(),
            exports: Calculation::new(),
            docstring_range: Docstring::range_from_stmts(x),
            declaration_docstrings,
            symbols,
            pytest_fixtures: collect_pytest_fixture_definitions(x),
            upstream,
            django_installed_apps,
        }
    }

    /// The module scope has already been walked, including its implicit globals. The
    /// binder consumes these tables but needs none of the export-only metadata.
    pub(crate) fn definitions_for_binding(&self) -> Definitions {
        Definitions {
            definitions: self.definitions.definitions.clone(),
            import_all: self.definitions.import_all.clone(),
            final_names: self.definitions.final_names.clone(),
            last_finally_or_class: self.definitions.last_finally_or_class,
            ..Definitions::default()
        }
    }

    /// For a partial shape-stub file, the module beneath it.
    pub(crate) fn upstream(&self) -> Option<ModuleName> {
        self.upstream
    }

    /// The module beneath this partial shape-stub file, if `name` is one of the file's names only
    /// because the module beneath exports it.
    pub(crate) fn upstream_of(&self, name: &Name, lookup: &dyn LookupExport) -> Option<ModuleName> {
        self.upstream.filter(|upstream| {
            !self.definitions.definitions.contains_key(name)
                && matches!(
                    self.exports(lookup).get(name),
                    Some(ExportLocation::OtherModule(module, None)) if module == upstream
                )
        })
    }

    pub(crate) fn pytest_fixtures(&self) -> &[PytestFixtureDefinition] {
        &self.pytest_fixtures
    }

    pub(crate) fn django_installed_apps(&self) -> Option<&[DjangoInstalledAppsItem]> {
        self.django_installed_apps.as_deref()
    }

    /// Submodules of this package imported by its `__init__.py` (via `from .sub import ...`,
    /// `from . import sub`, `from .sub import *`, or `import pkg.sub`). Empty for non-packages.
    pub(crate) fn django_imported_submodules(&self) -> Vec<ModuleName> {
        if !self.is_init {
            return Vec::new();
        }
        let prefix = self.module_name.as_str();
        let is_strict_submodule = |m: ModuleName| {
            m.as_str()
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.starts_with('.'))
        };
        let mut submodules = SmallSet::new();
        for sub in &self.definitions.implicitly_imported_submodules {
            submodules.insert(self.module_name.append(sub));
        }
        for &module in self.definitions.import_all.keys() {
            if is_strict_submodule(module) {
                submodules.insert(module);
            }
        }
        for (name, def) in &self.definitions.definitions {
            match &def.style {
                DefinitionStyle::Import(m) | DefinitionStyle::ImportAsEq(m) => {
                    if *m == self.module_name {
                        submodules.insert(self.module_name.append(name));
                    } else if is_strict_submodule(*m) {
                        submodules.insert(*m);
                    }
                }
                DefinitionStyle::ImportAs(m, orig) => {
                    if *m == self.module_name {
                        submodules.insert(self.module_name.append(orig));
                    } else if is_strict_submodule(*m) {
                        submodules.insert(*m);
                    }
                }
                DefinitionStyle::ImportModule(m) | DefinitionStyle::ImportModuleAs(m)
                    if is_strict_submodule(*m) =>
                {
                    submodules.insert(*m);
                }
                _ => {}
            }
        }
        let mut result: Vec<ModuleName> = submodules.into_iter().collect();
        result.sort();
        result
    }

    /// The trailing docstring for the resolved declaration site.
    pub(crate) fn declaration_docstring(&self, definition_range: TextRange) -> Option<TextRange> {
        self.declaration_docstrings.get(&definition_range).copied()
    }

    /// See `LookupExport::defined_names`.
    pub(crate) fn defined_names(&self) -> SmallSet<Name> {
        self.definitions
            .definitions
            .iter()
            .filter(|(_, definition)| {
                definition.style != DefinitionStyle::ImplicitGlobal && !definition.main_guard_only
            })
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// The range of the name that defines `name` in this module, such as `y` in
    /// `from m import x as y`.
    pub(crate) fn definition_range(&self, name: &Name) -> Option<TextRange> {
        Some(self.definitions.definitions.get(name)?.range)
    }

    /// Look up a fixture import by its Python name without resolving unrelated imports.
    /// An explicit fixture name on a differently named imported function is not discoverable
    /// from this module's metadata; discovering it would require inspecting other imports.
    pub(crate) fn pytest_fixture_import(&self, name: &Name) -> Option<(ModuleName, Name)> {
        match &self.definitions.definitions.get(name)?.style {
            DefinitionStyle::ImportAs(module, original) => Some((*module, original.clone())),
            DefinitionStyle::ImportAsEq(module) | DefinitionStyle::Import(module) => {
                Some((*module, name.clone()))
            }
            _ => None,
        }
    }

    /// The flat symbol table, if one was built for this module.
    pub(crate) fn symbols(&self) -> Option<&FlatSymbols> {
        self.symbols.as_ref()
    }

    /// What symbols will I get if I do `from <this_module> import *`?
    pub(crate) fn wildcard(&self, lookup: &dyn LookupExport) -> Arc<SmallSet<Name>> {
        let f = || {
            let _timed = lookup.time_exports();
            let mut result = SmallSet::new();
            for x in &self.definitions.dunder_all.entries {
                match x {
                    DunderAllEntry::Name(_, x, _) => {
                        // An empty entry names nothing importable, and the binding pass
                        // does not export empty names, so exporting one here would
                        // promise an export that never exists.
                        if x.is_empty() {
                            continue;
                        }
                        // A name listed in `__all__` but only defined inside an
                        // `if __name__ == "__main__":` guard is not importable, so it must be
                        // excluded from the wildcard surface to match `exports()`.
                        if self
                            .definitions
                            .definitions
                            .get(x)
                            .is_some_and(|def| def.main_guard_only)
                        {
                            continue;
                        }
                        result.insert(x.clone());
                    }
                    DunderAllEntry::Module(_, x) => {
                        // They did `__all__.extend(foo.__all__)`, but didn't import `foo`.
                        if let Some(wildcard) = lookup.get_wildcard(*x) {
                            for y in wildcard.iter_hashed() {
                                result.insert_hashed(y.cloned());
                            }
                        }
                    }
                    DunderAllEntry::Remove(_, x, _) => {
                        // This is O(n), but we'd appreciate the determism, and remove is rare in `__all__`.
                        result.shift_remove(x);
                    }
                }
            }
            Arc::new(result)
        };
        self.wildcard.calculate(f).unwrap_or_default()
    }

    /// Diff two Exports and merge changes into `changed`.
    ///
    /// Checks three kinds of changes:
    /// - Name existence: name added or removed from the module's definitions.
    ///   Recorded as a default NameDep (both flags false) — presence in the
    ///   names map denotes an existence change, which overlaps with any dep
    ///   on that name.
    /// - Metadata: something recorded about a name, other than its type, changed.
    ///   Sets the metadata flag.
    /// - Wildcard set: the set of names exported via `from M import *` changed.
    ///   Sets the wildcard flag. Only checked if the old wildcard was previously
    ///   forced (meaning some rdep depends on it); if not, no rdep can be
    ///   affected by wildcard changes.
    pub(crate) fn changed_exports(
        &self,
        other: &Exports,
        lookup: &dyn LookupExport,
        changed: &mut ModuleChanges,
    ) {
        let self_defs = &self.definitions;
        let other_defs = &other.definitions;

        // Single pass over old definitions: detect removals and metadata changes.
        for (name, self_def) in self_defs.definitions.iter() {
            match other_defs.definitions.get(name) {
                Some(other_def) if self_def.main_guard_only != other_def.main_guard_only => {
                    // `exports()` skips names defined only under `if __name__ == "__main__":`, so
                    // the name was added or removed. Existence change.
                    changed.0.names.entry(name.clone()).or_default();
                }
                Some(other_def) => {
                    // Name exists in both. Check metadata.
                    if self_def.style.is_import() != other_def.style.is_import()
                        // Both sides are imports here; full equality is safe (and necessary) only
                        // for import variants — others carry positional data
                        || (self_def.style.is_import() && self_def.style != other_def.style)
                        || self_defs.final_names.get(name) != other_defs.final_names.get(name)
                        || self_defs.implicitly_imported_submodules.contains(name)
                            != other_defs.implicitly_imported_submodules.contains(name)
                        || self_defs.deprecated.get(name) != other_defs.deprecated.get(name)
                        || self_defs.special_exports.get(name)
                            != other_defs.special_exports.get(name)
                        || self.partially_known_dunder_all.contains(name)
                            != other.partially_known_dunder_all.contains(name)
                        || self
                            .explicit_dunder_all_names
                            .as_ref()
                            .is_some_and(|all| all.contains(name))
                            != other
                                .explicit_dunder_all_names
                                .as_ref()
                                .is_some_and(|all| all.contains(name))
                    {
                        changed.0.names.entry(name.clone()).or_default().metadata = true;
                    }
                }
                None => {
                    // Name removed. Existence change.
                    changed.0.names.entry(name.clone()).or_default();
                }
            }
        }

        // Detect additions: names in new but not old. Existence change.
        for name in other_defs.definitions.keys() {
            if !self_defs.definitions.contains_key(name) {
                changed.0.names.entry(name.clone()).or_default();
            }
        }

        let old_all = if self.definitions.dunder_all.kind == DunderAllKind::Specified {
            self.wildcard.get()
        } else {
            None
        };
        let new_all = (other.definitions.dunder_all.kind == DunderAllKind::Specified)
            .then(|| other.wildcard(lookup));
        // An entry for an added or removed name already invalidates every dependency on the name,
        // and must stay that way, so only a name without an entry gets a metadata change.
        let mut metadata_changed = |name: &Name| {
            changed.0.names.entry(name.clone()).or_insert(NameDep {
                metadata: true,
                type_: false,
            });
        };
        // Explicit __all__ can change privacy without changing the bound names.
        for names in [
            Some(&self.partially_known_dunder_all),
            self.explicit_dunder_all_names.as_ref(),
            old_all.as_deref(),
            Some(&other.partially_known_dunder_all),
            other.explicit_dunder_all_names.as_ref(),
            new_all.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            for name in names {
                if !(Ast::is_protected_attr(name) || Ast::is_mangled_attr(name)) {
                    continue;
                }
                let was_public = self.is_dunder_all_export(name)
                    || old_all.as_ref().is_some_and(|all| all.contains(name));
                let is_public = other.is_dunder_all_export(name)
                    || new_all.as_ref().is_some_and(|all| all.contains(name));
                if was_public != is_public {
                    metadata_changed(name);
                }
            }
        }

        // A name that enters or leaves the environment wildcard changes whether the environment
        // chooses it, whether this module or a module it star-imports binds it. Only compare if
        // the old set was forced, since otherwise no rdep read it.
        if let Some(old) = self.environment_wildcard.get() {
            let new = other.environment_wildcard(lookup);
            for name in old
                .iter()
                .filter(|name| !new.contains(*name))
                .chain(new.iter().filter(|name| !old.contains(*name)))
            {
                metadata_changed(name);
            }
        }

        // Star imports, and the module beneath a partial file, add names that are not in the
        // module's own definitions. Only compare if the old exports were forced, since otherwise
        // no rdep read them.
        if let Some(old_exports) = self.exports.get() {
            let new_exports = other.exports(lookup);
            for name in old_exports
                .keys()
                .filter(|name| !new_exports.contains_key(*name))
                .chain(
                    new_exports
                        .keys()
                        .filter(|name| !old_exports.contains_key(*name)),
                )
            {
                changed.0.names.entry(name.clone()).or_default();
            }
        }

        // Check wildcard set changes. Only compare if the old wildcard was
        // forced (some rdep called get_wildcard and depends on the set).
        if let Some(old_wildcard) = self.wildcard.get() {
            let new_wildcard = other.wildcard(lookup);
            changed.0.wildcard = old_wildcard != new_wildcard;
        }

        if self.django_installed_apps != other.django_installed_apps
            || self
                .definitions
                .import_all
                .keys()
                .ne(other.definitions.import_all.keys())
        {
            changed
                .0
                .names
                .entry(DJANGO_INSTALLED_APPS)
                .or_default()
                .metadata = true;
        }

        if (self.is_init || other.is_init)
            && self.django_imported_submodules() != other.django_imported_submodules()
        {
            changed.0.django_relations = true;
        }
    }

    /// Get the docstring for this module.
    pub(crate) fn docstring_range(&self) -> Option<TextRange> {
        self.docstring_range
    }

    /// If `position` is inside a user-specified `__all__` string entry, return its range and name.
    pub(crate) fn dunder_all_name_at(&self, position: TextSize) -> Option<(TextRange, Name)> {
        self.dunder_all_names().find_map(|(range, name, _)| {
            range
                .contains_inclusive(position)
                .then(|| (range, name.clone()))
        })
    }

    /// Return expression ranges, names, and content ranges from a user-specified `__all__`.
    pub(crate) fn dunder_all_names(
        &self,
    ) -> impl Iterator<Item = (TextRange, &Name, Option<TextRange>)> {
        let entries = if self.definitions.dunder_all.kind == DunderAllKind::Specified {
            self.definitions.dunder_all.entries.as_slice()
        } else {
            &[]
        };
        entries.iter().filter_map(|entry| match entry {
            DunderAllEntry::Name(range, name, content_range)
            | DunderAllEntry::Remove(range, name, content_range) => {
                Some((*range, name, *content_range))
            }
            DunderAllEntry::Module(_, _) => None,
        })
    }

    /// Whether `name` is defined in this module as a `Final` whose type is declared rather than
    /// inferred, as `FinalName::has_declared_type` describes.
    pub(crate) fn final_has_declared_type(&self, name: &Name) -> bool {
        self.definitions
            .final_names
            .get(name)
            .is_some_and(|final_name| final_name.has_declared_type)
    }

    /// The module that `import x`, `import x.y` or `import x as name` binds to `name`.
    pub(crate) fn imported_module(&self, name: &Name) -> Option<ModuleName> {
        match self.definitions.definitions.get(name)?.style {
            DefinitionStyle::ImportModule(_) => Some(ModuleName::from_name(name)),
            DefinitionStyle::ImportModuleAs(module) => Some(module),
            _ => None,
        }
    }

    /// The names that this module, or a star import of it, may bind differently under another
    /// configuration: those it defines, imports or star-imports inside an `if` whose tests depend
    /// on the environment, including in a suite this configuration rules out, and those that the
    /// modules it star-imports may bind differently.
    pub(crate) fn environment_wildcard(&self, lookup: &dyn LookupExport) -> Arc<SmallSet<Name>> {
        let f = || {
            let _timed = lookup.time_exports();
            let mut names = self.definitions.environment_names.clone();
            for module in &self.definitions.environment_import_all {
                if let Some(wildcard) = lookup.get_wildcard(*module) {
                    names.extend(wildcard.iter().cloned());
                }
            }
            for module in self.definitions.import_all.keys() {
                if let Some(wildcard) = lookup.get_environment_wildcard(*module) {
                    names.extend(wildcard.iter().cloned());
                }
            }
            Arc::new(names)
        };
        self.environment_wildcard.calculate(f).unwrap_or_default()
    }

    pub(crate) fn is_submodule_imported_implicitly(&self, name: &Name) -> bool {
        self.definitions
            .implicitly_imported_submodules
            .contains(name)
    }

    /// Returns the entries in a user-defined `__all__`, or `None` if `__all__` was not present.
    pub(crate) fn explicit_dunder_all_names(&self) -> Option<&SmallSet<Name>> {
        self.explicit_dunder_all_names.as_ref()
    }

    /// Returns statically known entries in an explicit `__all__`.
    fn compute_explicit_dunder_all_names(definitions: &Definitions) -> Option<SmallSet<Name>> {
        if definitions.dunder_all.kind != DunderAllKind::Specified {
            return None;
        }

        let mut names = SmallSet::new();

        for entry in &definitions.dunder_all.entries {
            match entry {
                DunderAllEntry::Name(_, name, _) => {
                    names.insert(name.clone());
                }
                DunderAllEntry::Remove(_, name, _) => {
                    names.shift_remove(name);
                }
                DunderAllEntry::Module(..) => {}
            }
        }

        Some(names)
    }

    // Returns statically known entries in an unresolvable `__all__`.
    pub(crate) fn get_partially_known_dunder_all(definitions: &Definitions) -> SmallSet<Name> {
        let mut names = SmallSet::new();

        if !matches!(definitions.dunder_all.kind, DunderAllKind::Unresolvable(_)) {
            return names;
        }

        for entry in &definitions.dunder_all.entries {
            match entry {
                DunderAllEntry::Name(_, name, _) => {
                    names.insert(name.clone());
                }
                DunderAllEntry::Remove(_, name, _) => {
                    names.shift_remove(name);
                }
                DunderAllEntry::Module(..) => {}
            }
        }

        names
    }

    /// Returns entries in `__all__` that don't exist in the module's definitions.
    /// Only validates explicitly user-defined `__all__` entries, not synthesized ones.
    /// Returns a vector of (range, name) tuples for invalid entries.
    pub(crate) fn invalid_dunder_all_entries(
        &self,
        lookup: &dyn LookupExport,
    ) -> Vec<(TextRange, Name)> {
        // Only validate if __all__ was explicitly defined and resolvable
        if self.definitions.dunder_all.kind != DunderAllKind::Specified {
            return Vec::new();
        }
        // If the module defines __getattr__, any name could be dynamically provided
        if self.definitions.definitions.contains_key(&dunder::GETATTR) {
            return Vec::new();
        }
        let mut invalid = Vec::new();
        for entry in &self.definitions.dunder_all.entries {
            if let DunderAllEntry::Name(range, name, _) = entry {
                // Check if name exists in definitions
                if self.definitions.definitions.contains_key(name) {
                    continue;
                }
                // Check if name is available through a wildcard import
                let mut found_in_import = false;
                for (module, _) in self.definitions.import_all.iter() {
                    if let Some(wildcard) = lookup.get_wildcard(*module)
                        && wildcard.contains(name)
                    {
                        found_in_import = true;
                        break;
                    }
                }
                if found_in_import {
                    continue;
                }
                // A partial file's other names come from the module beneath it.
                if let Some(upstream) = self.upstream
                    && lookup.export_exists(upstream, name)
                {
                    continue;
                }
                // In __init__.py, __all__ can list submodule names
                if self.is_init {
                    let submodule = self.module_name.append(name);
                    if lookup.module_exists(submodule).finding().is_some() {
                        continue;
                    }
                }
                invalid.push((*range, name.clone()));
            }
        }
        invalid
    }

    pub(crate) fn exports(&self, lookup: &dyn LookupExport) -> Arc<SmallMap<Name, ExportLocation>> {
        let f = || {
            let _timed = lookup.time_exports();
            let mut result: SmallMap<Name, ExportLocation> = SmallMap::new();
            for (name, definition) in self.definitions.definitions.iter_hashed() {
                if definition.main_guard_only {
                    continue;
                }
                let deprecation = self.definitions.deprecated.get_hashed(name).cloned();
                let special_export = self.definitions.special_exports.get_hashed(name).copied();
                let is_final = self.definitions.final_names.contains_key_hashed(name);
                let export = match &definition.style {
                    DefinitionStyle::Annotated(symbol_kind, ..)
                    | DefinitionStyle::Unannotated(symbol_kind) => {
                        ExportLocation::ThisModule(Export {
                            location: definition.range,
                            symbol_kind: Some(*symbol_kind),
                            // A rebound export's canonical declaration may not supply its final value.
                            doc_ranges: if definition.doc_ranges.is_empty()
                                && !definition.needs_anywhere
                            {
                                DocRanges::of_docstring(
                                    self.declaration_docstring(definition.range),
                                )
                            } else {
                                definition.doc_ranges.clone()
                            },
                            deprecation,
                            is_final,
                            special_export,
                        })
                    }
                    // The final location is this module in several edge cases that can occur analyzing invalid code:
                    // - An invalid import
                    // - A variable defined only by a `del` statement but never initialized
                    // - A `nonlocal` statement at the top-level
                    DefinitionStyle::ImportInvalidRelative
                    | DefinitionStyle::Delete
                    | DefinitionStyle::MutableCapture(..) => ExportLocation::ThisModule(Export {
                        location: definition.range,
                        symbol_kind: None,
                        doc_ranges: definition.doc_ranges.clone(),
                        deprecation,
                        is_final,
                        special_export,
                    }),
                    DefinitionStyle::ImplicitGlobal => ExportLocation::ThisModule(Export {
                        location: definition.range,
                        symbol_kind: Some(SymbolKind::Constant),
                        doc_ranges: DocRanges::default(),
                        deprecation,
                        is_final,
                        special_export,
                    }),
                    DefinitionStyle::ImportAs(from, name) => {
                        ExportLocation::OtherModule(*from, Some(name.clone()))
                    }
                    // Like `import x`, this leads to the name of the module inside the module.
                    // Code that resolves the module itself uses `imported_module`.
                    DefinitionStyle::ImportModuleAs(from) => {
                        ExportLocation::OtherModule(*from, Some(Name::new(from.as_str())))
                    }
                    DefinitionStyle::ImportAsEq(from)
                    | DefinitionStyle::Import(from)
                    | DefinitionStyle::ImportModule(from) => {
                        ExportLocation::OtherModule(*from, None)
                    }
                };
                result.insert_hashed(name.cloned(), export);
            }
            for m in self.definitions.import_all.keys() {
                if let Some(wildcard) = lookup.get_wildcard(*m) {
                    for name in wildcard.iter_hashed() {
                        result.insert_hashed(name.cloned(), ExportLocation::OtherModule(*m, None));
                    }
                }
            }
            // A partial file's other names come from the module beneath it.
            if let Some(upstream) = self.upstream {
                for name in lookup.get_every_export(upstream).unwrap_or_default() {
                    if !result.contains_key(&name) {
                        result.insert(name, ExportLocation::OtherModule(upstream, None));
                    }
                }
            }
            // Invalid __all__ entries get a ThisModule export so importers resolve
            // them through normal import resolution (to the synthesized
            // Binding::Any(AnyStyle::Error) created in bindings.rs). An empty entry
            // is skipped for the reason given in `wildcard`.
            for (range, name) in self.invalid_dunder_all_entries(lookup) {
                if name.is_empty() {
                    continue;
                }
                result.insert(
                    name,
                    ExportLocation::ThisModule(Export {
                        location: range,
                        symbol_kind: None,
                        doc_ranges: DocRanges::default(),
                        deprecation: None,
                        is_final: false,
                        special_export: None,
                    }),
                );
            }
            Arc::new(result)
        };
        self.exports.calculate(f).unwrap_or_default()
    }

    /// Returns true if `name` appears in the statically known part of an explicit `__all__`.
    pub(crate) fn is_dunder_all_export(&self, name: &Name) -> bool {
        self.partially_known_dunder_all.contains(name)
            || self
                .explicit_dunder_all_names
                .as_ref()
                .is_some_and(|all| all.contains(name))
    }

    /// Get an export whose bound name is private in this module's namespace.
    pub(crate) fn private_export(
        &self,
        name: &Name,
        lookup: &dyn LookupExport,
    ) -> Option<ExportLocation> {
        if !(Ast::is_protected_attr(name) || Ast::is_mangled_attr(name))
            || self.is_dunder_all_export(name)
            || (self.definitions.dunder_all.kind == DunderAllKind::Specified
                && self.wildcard(lookup).contains(name))
        {
            return None;
        }
        self.exports(lookup).get(name).cloned()
    }

    pub(crate) fn is_explicit_reexport(&self, name: &Name) -> bool {
        self.definitions
            .definitions
            .get(name)
            .is_some_and(|definition| matches!(definition.style, DefinitionStyle::ImportAsEq(_)))
    }

    /// Returns true if `name` is available from this module only as an *implicit*
    /// re-export: it was brought in by a plain `import`/`from ... import ...`
    /// (without a redundant `as` alias) and is not listed in an explicit `__all__`.
    /// Per the typing spec such names are not part of the module's public interface.
    /// Names defined locally, redundantly aliased (`as` same-name), or introduced
    /// via a wildcard import are not implicit re-exports.
    pub(crate) fn is_implicit_reexport(&self, name: &Name) -> bool {
        if self.is_dunder_all_export(name) {
            return false;
        }
        self.definitions
            .definitions
            .get(name)
            .is_some_and(|def| match &def.style {
                // `from . import x` in a package's `__init__` binds the submodule `x`, with or
                // without an alias.
                DefinitionStyle::Import(from) | DefinitionStyle::ImportAs(from, _) => {
                    !(self.is_init && *from == self.module_name)
                }
                DefinitionStyle::ImportModule(_) | DefinitionStyle::ImportModuleAs(_) => true,
                _ => false,
            })
    }

    /// Returns the range of the unresolvable `__all__` RHS, if applicable.
    pub(crate) fn unresolvable_dunder_all_range(&self) -> Option<TextRange> {
        match self.definitions.dunder_all.kind {
            DunderAllKind::Unresolvable(range) => Some(range),
            _ => None,
        }
    }
}

fn has_installed_apps_mutation(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|stmt| match stmt {
        Stmt::Expr(expr_stmt) => matches!(
            &*expr_stmt.value,
            Expr::Call(ExprCall { func, .. })
                if matches!(
                    &**func,
                    Expr::Attribute(ExprAttribute { value, attr, .. })
                        if matches!(&**value, Expr::Name(n) if n.id == DJANGO_INSTALLED_APPS)
                            && matches!(attr.as_str(), "append" | "extend" | "insert" | "remove")
                )
        ),
        Stmt::If(stmt_if) => {
            Ast::if_branches(stmt_if).any(|(_, _, body)| has_installed_apps_mutation(body))
        }
        Stmt::Try(stmt_try) => {
            has_installed_apps_mutation(&stmt_try.body)
                || stmt_try.handlers.iter().any(|handler| {
                    let ExceptHandler::ExceptHandler(h) = handler;
                    has_installed_apps_mutation(&h.body)
                })
                || has_installed_apps_mutation(&stmt_try.orelse)
                || has_installed_apps_mutation(&stmt_try.finalbody)
        }
        _ => false,
    })
}

/// Statically extract `INSTALLED_APPS` entries from a module's top-level statements
/// (including simple local list/tuple helpers, `+` / `+=` / `*` unpacking, list mutations,
/// and imports from base settings modules).
fn collect_django_installed_apps(
    stmts: &[Stmt],
    module_name: ModuleName,
    is_init: bool,
) -> Option<Box<[DjangoInstalledAppsItem]>> {
    fn eval_list(
        expr: &Expr,
        vars: &SmallMap<Name, Vec<DjangoInstalledAppsItem>>,
        star_imports: &[ModuleName],
    ) -> Vec<DjangoInstalledAppsItem> {
        match expr {
            Expr::List(list) => eval_elements(&list.elts, vars, star_imports),
            Expr::Tuple(tuple) => eval_elements(&tuple.elts, vars, star_imports),
            Expr::BinOp(binop) if binop.op == Operator::Add => {
                let mut result = eval_list(&binop.left, vars, star_imports);
                result.extend(eval_list(&binop.right, vars, star_imports));
                result
            }
            Expr::Name(name) => {
                if let Some(items) = vars.get(&name.id) {
                    items.clone()
                } else if name.id == DJANGO_INSTALLED_APPS {
                    star_imports
                        .iter()
                        .copied()
                        .map(DjangoInstalledAppsItem::Import)
                        .collect()
                } else {
                    Vec::new()
                }
            }
            Expr::Call(call)
                if call.arguments.args.len() == 1
                    && call.arguments.keywords.is_empty()
                    && matches!(
                        &*call.func,
                        Expr::Name(n) if matches!(n.id.as_str(), "list" | "tuple")
                    ) =>
            {
                eval_list(&call.arguments.args[0], vars, star_imports)
            }
            _ => Vec::new(),
        }
    }

    fn eval_elements(
        elts: &[Expr],
        vars: &SmallMap<Name, Vec<DjangoInstalledAppsItem>>,
        star_imports: &[ModuleName],
    ) -> Vec<DjangoInstalledAppsItem> {
        let mut result = Vec::new();
        for elt in elts {
            match elt {
                Expr::StringLiteral(s) => {
                    result.push(DjangoInstalledAppsItem::Literal(s.value.to_str().into()));
                }
                Expr::Starred(starred) => {
                    result.extend(eval_list(&starred.value, vars, star_imports));
                }
                _ => {}
            }
        }
        result
    }

    fn seed_from_star_imports(
        name: &Name,
        vars: &mut SmallMap<Name, Vec<DjangoInstalledAppsItem>>,
        star_imports: &[ModuleName],
    ) {
        if *name == DJANGO_INSTALLED_APPS && !vars.contains_key(name) && !star_imports.is_empty() {
            vars.insert(
                name.clone(),
                star_imports
                    .iter()
                    .copied()
                    .map(DjangoInstalledAppsItem::Import)
                    .collect(),
            );
        }
    }

    fn walk(
        stmts: &[Stmt],
        module_name: ModuleName,
        is_init: bool,
        in_branch: bool,
        vars: &mut SmallMap<Name, Vec<DjangoInstalledAppsItem>>,
        star_imports: &mut Vec<ModuleName>,
    ) {
        for stmt in stmts {
            match stmt {
                Stmt::ImportFrom(imp) => {
                    let Some(from_mod) = module_name.new_maybe_relative(
                        is_init,
                        imp.level,
                        imp.module.as_ref().map(|x| &x.id),
                    ) else {
                        continue;
                    };
                    for alias in &imp.names {
                        if &alias.name == "*" {
                            if !star_imports.contains(&from_mod) {
                                star_imports.push(from_mod);
                            }
                        } else if alias.name.id == DJANGO_INSTALLED_APPS {
                            let local = alias
                                .asname
                                .as_ref()
                                .map_or_else(|| alias.name.id.clone(), |x| x.id.clone());
                            vars.insert(local, vec![DjangoInstalledAppsItem::Import(from_mod)]);
                        }
                    }
                }
                Stmt::Assign(assign) => {
                    let rhs = eval_list(&assign.value, vars, star_imports);
                    for target in &assign.targets {
                        if let Expr::Name(n) = target {
                            if in_branch {
                                if !rhs.is_empty() {
                                    vars.entry(n.id.clone()).or_default().extend(rhs.clone());
                                }
                            } else if !rhs.is_empty() || n.id == DJANGO_INSTALLED_APPS {
                                vars.insert(n.id.clone(), rhs.clone());
                            }
                        }
                    }
                }
                Stmt::AnnAssign(ann) => {
                    if let Some(value) = &ann.value
                        && let Expr::Name(n) = &*ann.target
                    {
                        let rhs = eval_list(value, vars, star_imports);
                        if in_branch {
                            if !rhs.is_empty() {
                                vars.entry(n.id.clone()).or_default().extend(rhs);
                            }
                        } else if !rhs.is_empty() || n.id == DJANGO_INSTALLED_APPS {
                            vars.insert(n.id.clone(), rhs);
                        }
                    }
                }
                Stmt::AugAssign(aug) if aug.op == Operator::Add => {
                    if let Expr::Name(n) = &*aug.target {
                        let rhs = eval_list(&aug.value, vars, star_imports);
                        seed_from_star_imports(&n.id, vars, star_imports);
                        vars.entry(n.id.clone()).or_default().extend(rhs);
                    }
                }
                Stmt::Expr(expr_stmt) => {
                    if let Expr::Call(ExprCall {
                        func, arguments, ..
                    }) = &*expr_stmt.value
                        && arguments.keywords.is_empty()
                        && let Expr::Attribute(ExprAttribute { value, attr, .. }) = &**func
                        && let Expr::Name(n) = &**value
                    {
                        match attr.as_str() {
                            "append" if arguments.args.len() == 1 => {
                                if let Expr::StringLiteral(s) = &arguments.args[0] {
                                    seed_from_star_imports(&n.id, vars, star_imports);
                                    vars.entry(n.id.clone()).or_default().push(
                                        DjangoInstalledAppsItem::Literal(s.value.to_str().into()),
                                    );
                                }
                            }
                            "insert" if arguments.args.len() == 2 => {
                                if let Expr::StringLiteral(s) = &arguments.args[1] {
                                    seed_from_star_imports(&n.id, vars, star_imports);
                                    vars.entry(n.id.clone()).or_default().push(
                                        DjangoInstalledAppsItem::Literal(s.value.to_str().into()),
                                    );
                                }
                            }
                            "extend" if arguments.args.len() == 1 => {
                                let rhs = eval_list(&arguments.args[0], vars, star_imports);
                                seed_from_star_imports(&n.id, vars, star_imports);
                                vars.entry(n.id.clone()).or_default().extend(rhs);
                            }
                            "remove" if !in_branch && arguments.args.len() == 1 => {
                                if let Expr::StringLiteral(s) = &arguments.args[0] {
                                    seed_from_star_imports(&n.id, vars, star_imports);
                                    vars.entry(n.id.clone()).or_default().push(
                                        DjangoInstalledAppsItem::Remove(s.value.to_str().into()),
                                    );
                                }
                            }
                            _ => {}
                        }
                    }
                }
                Stmt::If(stmt_if) => {
                    for (_, _, body) in Ast::if_branches(stmt_if) {
                        walk(body, module_name, is_init, true, vars, star_imports);
                    }
                }
                Stmt::Try(stmt_try) => {
                    walk(
                        &stmt_try.body,
                        module_name,
                        is_init,
                        true,
                        vars,
                        star_imports,
                    );
                    for handler in &stmt_try.handlers {
                        let ExceptHandler::ExceptHandler(h) = handler;
                        walk(&h.body, module_name, is_init, true, vars, star_imports);
                    }
                    walk(
                        &stmt_try.orelse,
                        module_name,
                        is_init,
                        true,
                        vars,
                        star_imports,
                    );
                    walk(
                        &stmt_try.finalbody,
                        module_name,
                        is_init,
                        true,
                        vars,
                        star_imports,
                    );
                }
                _ => {}
            }
        }
    }

    let mut vars = SmallMap::new();
    let mut star_imports = Vec::new();
    walk(
        stmts,
        module_name,
        is_init,
        false,
        &mut vars,
        &mut star_imports,
    );
    vars.shift_remove(&DJANGO_INSTALLED_APPS)
        .map(Vec::into_boxed_slice)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use anyhow::anyhow;
    use dupe::Dupe;
    use pyrefly_python::ast::Ast;
    use pyrefly_python::module_path::ModulePath;
    use pyrefly_python::module_path::ModuleStyle;
    use ruff_python_ast::PySourceType;
    use starlark_map::small_map::SmallMap;
    use starlark_map::smallmap;

    use super::*;
    use crate::state::loader::FindError;

    impl LookupExport for SmallMap<ModuleName, Arc<Exports>> {
        fn export_exists(&self, module: ModuleName, k: &Name) -> bool {
            self.get(&module)
                .is_some_and(|x| x.exports(self).contains_key(k))
        }

        fn get_wildcard(&self, module: ModuleName) -> Option<Arc<SmallSet<Name>>> {
            self.get(&module).map(|x| x.wildcard(self))
        }

        fn get_environment_wildcard(&self, module: ModuleName) -> Option<Arc<SmallSet<Name>>> {
            self.get(&module).map(|x| x.environment_wildcard(self))
        }

        fn get_every_export_untracked(&self, module: ModuleName) -> Option<SmallSet<Name>> {
            self.get(&module)
                .map(|x| x.exports(self).keys().cloned().collect::<SmallSet<Name>>())
        }

        fn get_every_export(&self, module: ModuleName) -> Option<SmallSet<Name>> {
            self.get_every_export_untracked(module)
        }

        fn defined_names(&self, module: ModuleName) -> Option<SmallSet<Name>> {
            self.get(&module).map(|x| x.defined_names())
        }

        fn module_exists(&self, module: ModuleName) -> FindingOrError<()> {
            match self.get(&module) {
                Some(_) => FindingOrError::new_finding(()),
                None => FindingOrError::Error(FindError::missing_import(anyhow!("Error"), module)),
            }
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

        fn private_export(&self, module: ModuleName, name: &Name) -> Option<ExportLocation> {
            self.get(&module)?.private_export(name, self)
        }

        fn is_special_export(&self, _module: ModuleName, _name: &Name) -> Option<SpecialExport> {
            None
        }

        fn is_submodule_imported_implicitly(&self, _module: ModuleName, _name: &Name) -> bool {
            false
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

        fn django_package_submodules(&self, module: ModuleName) -> Vec<ModuleName> {
            self.get(&module)
                .map_or_else(Vec::new, |x| x.django_imported_submodules())
        }
    }

    fn mk_exports(contents: &str, style: ModuleStyle) -> Arc<Exports> {
        let ast = Ast::parse(contents, PySourceType::Python).0;
        let path = ModulePath::filesystem(PathBuf::from(if style == ModuleStyle::Interface {
            "foo.pyi"
        } else {
            "foo.py"
        }));
        let module_info = Module::new(
            ModuleName::from_str("foo"),
            path,
            Arc::new(contents.to_owned()),
        );
        Arc::new(Exports::new(
            &ast.body,
            &module_info,
            false,
            SysInfo::default(),
            true,
        ))
    }

    #[test]
    fn test_build_symbols_gate() {
        let ast = Ast::parse("class C:\n  def method(self): pass\n", PySourceType::Python).0;
        let module_info = Module::new(
            ModuleName::from_str("foo"),
            ModulePath::filesystem(PathBuf::from("foo.py")),
            Arc::new("class C:\n  def method(self): pass\n".to_owned()),
        );

        assert!(
            Exports::new(&ast.body, &module_info, false, SysInfo::default(), false)
                .symbols()
                .is_none()
        );
        assert!(
            Exports::new(&ast.body, &module_info, false, SysInfo::default(), true)
                .symbols()
                .is_some()
        );
    }

    fn eq_wildcards(exports: &Exports, lookup: &dyn LookupExport, all: &[&str]) {
        assert_eq!(
            exports
                .wildcard(lookup)
                .iter()
                .map(|x| x.as_str())
                .collect::<Vec<_>>(),
            all
        );
    }

    #[must_use]
    fn contains(exports: &Exports, lookup: &dyn LookupExport, name: &str) -> bool {
        exports.exports(lookup).contains_key(&Name::new(name))
    }

    #[test]
    fn test_dunder_all_exports_are_distinct_from_explicit_reexports() {
        for (dunder_all, has_export) in [
            ("", false),
            ("__all__ = ['local', 'imported']", true),
            (
                "__all__ = ['local', 'imported']\nfor name in []:\n    __all__.append(name)",
                true,
            ),
        ] {
            let exports = mk_exports(
                &format!(
                    "from source import imported, unlisted, redundant as redundant\nlocal = 1\n{dunder_all}\n"
                ),
                ModuleStyle::Executable,
            );
            for name in ["local", "imported"] {
                let name = Name::new(name);
                assert_eq!(exports.is_dunder_all_export(&name), has_export);
                assert!(!exports.is_explicit_reexport(&name));
            }
            let imported = Name::new("imported");
            assert_eq!(exports.is_implicit_reexport(&imported), !has_export);
            let redundant = Name::new("redundant");
            assert!(exports.is_explicit_reexport(&redundant));
            assert!(!exports.is_dunder_all_export(&redundant));
            assert!(!exports.is_implicit_reexport(&redundant));
            let unlisted = Name::new("unlisted");
            assert!(!exports.is_explicit_reexport(&unlisted));
            assert!(!exports.is_dunder_all_export(&unlisted));
            assert!(exports.is_implicit_reexport(&unlisted));
        }
    }

    #[test]
    fn test_exports() {
        let simple = mk_exports("simple_val = 1\n_simple_val = 2", ModuleStyle::Executable);
        eq_wildcards(&simple, &SmallMap::new(), &["simple_val"]);

        let imports = smallmap! {ModuleName::from_str("simple") => simple};
        let contents = r#"
from simple import *
from bar import X, Y as Z, Q as Q
import baz
import test as test

x = 1
_x = 2
"#;

        let executable = mk_exports(contents, ModuleStyle::Executable);
        let interface = mk_exports(contents, ModuleStyle::Interface);

        eq_wildcards(
            &executable,
            &imports,
            &["simple_val", "X", "Z", "Q", "baz", "test", "x"],
        );
        eq_wildcards(&interface, &imports, &["simple_val", "Q", "test", "x"]);

        for x in [&executable, &interface] {
            assert!(contains(x, &imports, "Z"));
            assert!(contains(x, &imports, "baz"));
            assert!(!contains(x, &imports, "magic"));
        }
        assert!(contains(&executable, &imports, "simple_val"));
    }

    #[test]
    fn test_reexport() {
        // `a` is not in the `import *` of `b`, but it can be used as `b.a`
        let a = mk_exports("a = 1", ModuleStyle::Interface);
        let b = mk_exports("from a import *", ModuleStyle::Interface);
        let imports = smallmap! {ModuleName::from_str("a") => a};
        assert!(contains(&b, &imports, "a"));
        eq_wildcards(&b, &imports, &["a"]);
    }

    #[test]
    fn test_cyclic() {
        let a = mk_exports("from b import *", ModuleStyle::Interface);
        let b = mk_exports("from a import *\nx = 1", ModuleStyle::Interface);
        let imports = smallmap! {
                ModuleName::from_str("a") => a.dupe(),
                ModuleName::from_str("b") => b.dupe(),
        };
        eq_wildcards(&a, &imports, &["x"]);
        eq_wildcards(&b, &imports, &["x"]);
        assert!(contains(&b, &imports, "x"));
        assert!(!contains(&b, &imports, "y"));
    }

    #[test]
    fn over_export() {
        let a = mk_exports("from b import *", ModuleStyle::Executable);
        let b = mk_exports("from a import magic\n__all__ = []", ModuleStyle::Executable);
        let imports = smallmap! {
                ModuleName::from_str("a") => a.dupe(),
                ModuleName::from_str("b") => b.dupe(),
        };
        eq_wildcards(&a, &imports, &[]);
        eq_wildcards(&b, &imports, &[]);
        assert!(!contains(&a, &imports, "magic"));
        assert!(contains(&b, &imports, "magic"));
    }

    #[test]
    fn changed_exports_keeps_added_name_under_environment_as_existence() {
        let old = mk_exports(
            "import sys\nif sys.version_info >= (3, 0):\n    y = 1",
            ModuleStyle::Executable,
        );
        let new = mk_exports(
            "import sys\nif sys.version_info >= (3, 0):\n    y = 1\n    x = 1",
            ModuleStyle::Executable,
        );
        let lookup = SmallMap::new();
        old.environment_wildcard(&lookup);
        let mut changed = ModuleChanges::default();
        old.changed_exports(&new, &lookup, &mut changed);
        assert!(
            changed
                .0
                .names
                .get(&Name::new("x"))
                .is_some_and(|dep| !dep.type_ && !dep.metadata),
            "a name added under an environment check is still an added name"
        );
    }

    #[test]
    fn changed_exports_detects_finality_change() {
        let old = mk_exports("x: Final = 1", ModuleStyle::Executable);
        let new = mk_exports("x = 1", ModuleStyle::Executable);
        let lookup = SmallMap::new();
        let mut changed = ModuleChanges::default();
        old.changed_exports(&new, &lookup, &mut changed);
        assert!(
            changed
                .0
                .names
                .get(&Name::new("x"))
                .is_some_and(|dep| dep.metadata),
            "changing Final status should be detected as a metadata change"
        );
    }

    #[test]
    fn changed_exports_detects_import_target_change() {
        let old = mk_exports("from a import x", ModuleStyle::Executable);
        let new = mk_exports("from b import x", ModuleStyle::Executable);
        let lookup = SmallMap::new();
        let mut changed = ModuleChanges::default();
        old.changed_exports(&new, &lookup, &mut changed);
        assert!(
            changed
                .0
                .names
                .get(&Name::new("x"))
                .is_some_and(|dep| dep.metadata),
            "changing import target should be detected as a metadata change"
        );
    }
}
