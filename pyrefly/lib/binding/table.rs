/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! Things that abstract over the binding types.

pub(crate) trait TableKeyed<K> {
    type Value;
    fn get(&self) -> &Self::Value;
    fn get_mut(&mut self) -> &mut Self::Value;
}

#[macro_export]
macro_rules! table {
    (#[$($derive:tt)*] $struct_vis:vis struct $name:ident(pub $t:tt)) => {
        table!(@impl, [pub(crate)], #[$($derive)*] $struct_vis struct $name($t));
    };
    (#[$($derive:tt)*] $struct_vis:vis struct $name:ident($t:tt)) => {
        table!(@impl, [], #[$($derive)*] $struct_vis struct $name($t));
    };
    (@impl, [$($vis:tt)*], #[$($derive:tt)*] $struct_vis:vis struct $name:ident($t:tt)) => {
        #[$($derive)*]
        $struct_vis struct $name {
            $($vis)* types: $t<$crate::binding::binding::Key>,
            $($vis)* expectations: $t<$crate::binding::binding::KeyExpect>,
            $($vis)* type_aliases: $t<$crate::binding::binding::KeyTypeAlias>,
            $($vis)* tparam_restrictions: $t<$crate::binding::binding::KeyTParamRestriction>,
            $($vis)* tparam_defaults: $t<$crate::binding::binding::KeyTParamDefault>,
            $($vis)* sentinel_names: $t<$crate::binding::binding::KeySentinelName>,
            $($vis)* tparam_variances: $t<$crate::binding::binding::KeyTParamVariance>,
            $($vis)* exports: $t<$crate::binding::binding::KeyExport>,
            $($vis)* decorators: $t<$crate::binding::binding::KeyDecorator>,
            $($vis)* decorated_functions: $t<$crate::binding::binding::KeyDecoratedFunction>,
            $($vis)* undecorated_functions: $t<$crate::binding::binding::KeyUndecoratedFunction>,
            $($vis)* classes: $t<$crate::binding::binding::KeyClass>,
            $($vis)* tparams: $t<$crate::binding::binding::KeyTParams>,
            $($vis)* class_base_types: $t<$crate::binding::binding::KeyClassBaseType>,
            $($vis)* class_fields: $t<$crate::binding::binding::KeyClassField>,
            $($vis)* class_synthesized_fields: $t<$crate::binding::binding::KeyClassSynthesizedFields>,
            $($vis)* variance: $t<$crate::binding::binding::KeyVariance>,
            $($vis)* class_checks: $t<$crate::binding::binding::KeyClassChecks>,
            $($vis)* annotations: $t<$crate::binding::binding::KeyAnnotation>,
            $($vis)* class_metadata: $t<$crate::binding::binding::KeyClassMetadata>,
            $($vis)* class_deprecations: $t<$crate::binding::binding::KeyClassDeprecation>,
            $($vis)* django_relations: $t<$crate::binding::binding::KeyDjangoRelations>,
            $($vis)* single_dispatch_registry: $t<$crate::binding::binding::KeySingleDispatchRegistry>,
            $($vis)* class_mros: $t<$crate::binding::binding::KeyClassMro>,
            $($vis)* class_disjoint_bases: $t<$crate::binding::binding::KeyClassDisjointBase>,
            $($vis)* abstract_class_check: $t<$crate::binding::binding::KeyAbstractClassCheck>,
            $($vis)* legacy_tparams: $t<$crate::binding::binding::KeyLegacyTypeParams>,
            $($vis)* yields: $t<$crate::binding::binding::KeyYield>,
            $($vis)* yield_froms: $t<$crate::binding::binding::KeyYieldFrom>,
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::Key> for $name {
            type Value = $t<$crate::binding::binding::Key>;
            fn get(&self) -> &Self::Value { &self.types }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.types }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyExpect> for $name {
            type Value = $t<$crate::binding::binding::KeyExpect>;
            fn get(&self) -> &Self::Value { &self.expectations }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.expectations }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyTypeAlias> for $name {
            type Value = $t<$crate::binding::binding::KeyTypeAlias>;
            fn get(&self) -> &Self::Value { &self.type_aliases }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.type_aliases }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyTParamRestriction> for $name {
            type Value = $t<$crate::binding::binding::KeyTParamRestriction>;
            fn get(&self) -> &Self::Value { &self.tparam_restrictions }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.tparam_restrictions }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyTParamDefault> for $name {
            type Value = $t<$crate::binding::binding::KeyTParamDefault>;
            fn get(&self) -> &Self::Value { &self.tparam_defaults }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.tparam_defaults }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeySentinelName> for $name {
            type Value = $t<$crate::binding::binding::KeySentinelName>;
            fn get(&self) -> &Self::Value { &self.sentinel_names }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.sentinel_names }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyTParamVariance> for $name {
            type Value = $t<$crate::binding::binding::KeyTParamVariance>;
            fn get(&self) -> &Self::Value { &self.tparam_variances }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.tparam_variances }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyClassChecks> for $name {
            type Value = $t<$crate::binding::binding::KeyClassChecks>;
            fn get(&self) -> &Self::Value { &self.class_checks }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.class_checks }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyExport> for $name {
            type Value = $t<$crate::binding::binding::KeyExport>;
            fn get(&self) -> &Self::Value { &self.exports }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.exports }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyDecorator> for $name {
            type Value = $t<$crate::binding::binding::KeyDecorator>;
            fn get(&self) -> &Self::Value { &self.decorators }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.decorators }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyDecoratedFunction> for $name {
            type Value = $t<$crate::binding::binding::KeyDecoratedFunction>;
            fn get(&self) -> &Self::Value { &self.decorated_functions }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.decorated_functions }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyUndecoratedFunction> for $name {
            type Value = $t<$crate::binding::binding::KeyUndecoratedFunction>;
            fn get(&self) -> &Self::Value { &self.undecorated_functions }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.undecorated_functions }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyClass> for $name {
            type Value = $t<$crate::binding::binding::KeyClass>;
            fn get(&self) -> &Self::Value { &self.classes }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.classes }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyTParams> for $name {
            type Value = $t<$crate::binding::binding::KeyTParams>;
            fn get(&self) -> &Self::Value { &self.tparams }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.tparams }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyClassBaseType> for $name {
            type Value = $t<$crate::binding::binding::KeyClassBaseType>;
            fn get(&self) -> &Self::Value { &self.class_base_types }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.class_base_types }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyClassField> for $name {
            type Value = $t<$crate::binding::binding::KeyClassField>;
            fn get(&self) -> &Self::Value { &self.class_fields }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.class_fields }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyClassSynthesizedFields> for $name {
            type Value = $t<$crate::binding::binding::KeyClassSynthesizedFields>;
            fn get(&self) -> &Self::Value { &self.class_synthesized_fields }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.class_synthesized_fields }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyVariance> for $name {
            type Value = $t<$crate::binding::binding::KeyVariance>;
            fn get(&self) -> &Self::Value { &self.variance }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.variance }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyAnnotation> for $name {
            type Value = $t<$crate::binding::binding::KeyAnnotation>;
            fn get(&self) -> &Self::Value { &self.annotations }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.annotations }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyClassDeprecation> for $name {
            type Value = $t<$crate::binding::binding::KeyClassDeprecation>;
            fn get(&self) -> &Self::Value { &self.class_deprecations }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.class_deprecations }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyClassMetadata> for $name {
            type Value = $t<$crate::binding::binding::KeyClassMetadata>;
            fn get(&self) -> &Self::Value { &self.class_metadata }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.class_metadata }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyDjangoRelations> for $name {
            type Value = $t<$crate::binding::binding::KeyDjangoRelations>;
            fn get(&self) -> &Self::Value { &self.django_relations }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.django_relations }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeySingleDispatchRegistry> for $name {
            type Value = $t<$crate::binding::binding::KeySingleDispatchRegistry>;
            fn get(&self) -> &Self::Value { &self.single_dispatch_registry }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.single_dispatch_registry }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyClassMro> for $name {
            type Value = $t<$crate::binding::binding::KeyClassMro>;
            fn get(&self) -> &Self::Value { &self.class_mros }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.class_mros }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyClassDisjointBase> for $name {
            type Value = $t<$crate::binding::binding::KeyClassDisjointBase>;
            fn get(&self) -> &Self::Value { &self.class_disjoint_bases }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.class_disjoint_bases }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyAbstractClassCheck> for $name {
            type Value = $t<$crate::binding::binding::KeyAbstractClassCheck>;
            fn get(&self) -> &Self::Value { &self.abstract_class_check }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.abstract_class_check }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyLegacyTypeParams> for $name {
            type Value = $t<$crate::binding::binding::KeyLegacyTypeParams>;
            fn get(&self) -> &Self::Value { &self.legacy_tparams }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.legacy_tparams }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyYield> for $name {
            type Value = $t<$crate::binding::binding::KeyYield>;
            fn get(&self) -> &Self::Value { &self.yields }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.yields }
        }

        impl $crate::binding::table::TableKeyed<$crate::binding::binding::KeyYieldFrom> for $name {
            type Value = $t<$crate::binding::binding::KeyYieldFrom>;
            fn get(&self) -> &Self::Value { &self.yield_froms }
            fn get_mut(&mut self) -> &mut Self::Value { &mut self.yield_froms }
        }

        impl $name {
            #[allow(dead_code)]
            fn get<K>(&self) -> &<Self as $crate::binding::table::TableKeyed<K>>::Value
            where
                Self: $crate::binding::table::TableKeyed<K>,
            {
                $crate::binding::table::TableKeyed::<K>::get(self)
            }

            #[allow(dead_code)]
            fn get_mut<K>(&mut self) -> &mut <Self as $crate::binding::table::TableKeyed<K>>::Value
            where
                Self: $crate::binding::table::TableKeyed<K>,
            {
                $crate::binding::table::TableKeyed::<K>::get_mut(self)
            }
        }
    };
}

#[macro_export]
macro_rules! table_for_each(
    ($e:expr, $f:expr) => {
        $f(&($e).types);
        $f(&($e).expectations);
        $f(&($e).type_aliases);
        $f(&($e).tparam_restrictions);
        $f(&($e).tparam_defaults);
        $f(&($e).sentinel_names);
        $f(&($e).tparam_variances);
        $f(&($e).exports);
        $f(&($e).decorators);
        $f(&($e).decorated_functions);
        $f(&($e).undecorated_functions);
        $f(&($e).classes);
        $f(&($e).tparams);
        $f(&($e).class_base_types);
        $f(&($e).class_fields);
        $f(&($e).class_synthesized_fields);
        $f(&($e).variance);
        $f(&($e).class_checks);
        $f(&($e).annotations);
        $f(&($e).class_metadata);
        $f(&($e).class_deprecations);
        $f(&($e).django_relations);
        $f(&($e).single_dispatch_registry);
        $f(&($e).class_mros);
        $f(&($e).class_disjoint_bases);
        $f(&($e).abstract_class_check);
        $f(&($e).legacy_tparams);
        $f(&($e).yields);
        $f(&($e).yield_froms);
    };
);

#[macro_export]
macro_rules! table_mut_for_each(
    ($e:expr, $f:expr) => {
        $f(&mut ($e).types);
        $f(&mut ($e).expectations);
        $f(&mut ($e).type_aliases);
        $f(&mut ($e).tparam_restrictions);
        $f(&mut ($e).tparam_defaults);
        $f(&mut ($e).sentinel_names);
        $f(&mut ($e).tparam_variances);
        $f(&mut ($e).exports);
        $f(&mut ($e).decorators);
        $f(&mut ($e).decorated_functions);
        $f(&mut ($e).undecorated_functions);
        $f(&mut ($e).classes);
        $f(&mut ($e).tparams);
        $f(&mut ($e).class_base_types);
        $f(&mut ($e).class_fields);
        $f(&mut ($e).class_synthesized_fields);
        $f(&mut ($e).variance);
        $f(&mut ($e).class_checks);
        $f(&mut ($e).annotations);
        $f(&mut ($e).class_metadata);
        $f(&mut ($e).class_deprecations);
        $f(&mut ($e).django_relations);
        $f(&mut ($e).single_dispatch_registry);
        $f(&mut ($e).class_mros);
        $f(&mut ($e).class_disjoint_bases);
        $f(&mut ($e).abstract_class_check);
        $f(&mut ($e).legacy_tparams);
        $f(&mut ($e).yields);
        $f(&mut ($e).yield_froms);
    };
);

#[macro_export]
macro_rules! table_try_for_each(
    ($e:expr, $f:expr) => {
        $f(&($e).types)?;
        $f(&($e).expectations)?;
        $f(&($e).type_aliases)?;
        $f(&($e).tparam_restrictions)?;
        $f(&($e).tparam_defaults)?;
        $f(&($e).sentinel_names)?;
        $f(&($e).tparam_variances)?;
        $f(&($e).exports)?;
        $f(&($e).decorators)?;
        $f(&($e).decorated_functions)?;
        $f(&($e).undecorated_functions)?;
        $f(&($e).classes)?;
        $f(&($e).tparams)?;
        $f(&($e).class_base_types)?;
        $f(&($e).class_fields)?;
        $f(&($e).class_synthesized_fields)?;
        $f(&($e).variance)?;
        $f(&($e).class_checks)?;
        $f(&($e).annotations)?;
        $f(&($e).class_metadata)?;
        $f(&($e).class_deprecations)?;
        $f(&($e).django_relations)?;
        $f(&($e).single_dispatch_registry)?;
        $f(&($e).class_mros)?;
        $f(&($e).class_disjoint_bases)?;
        $f(&($e).abstract_class_check)?;
        $f(&($e).legacy_tparams)?;
        $f(&($e).yields)?;
        $f(&($e).yield_froms)?;
    };
);
