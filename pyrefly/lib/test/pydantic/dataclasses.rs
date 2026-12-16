/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use crate::pydantic_testcase;

pydantic_testcase!(
    test_basic,
    r#"
from pydantic.dataclasses import dataclass
@dataclass
class A:
    x: int
A(x=0)
    "#,
);

pydantic_testcase!(
    test_lax_mode_default,
    r#"
from pydantic.dataclasses import dataclass
@dataclass
class A:
    x: int
# Pydantic dataclasses default to strict=False (lax mode), so coercion is allowed
A(x='0')
    "#,
);

pydantic_testcase!(
    test_property_override_init_false_field,
    r#"
from pydantic.dataclasses import dataclass
from dataclasses import field
@dataclass
class A:
    foo: int = field(init=False)
@dataclass
class B(A):
    @property
    def foo(self) -> int:  # E: Class member `B.foo` overrides parent class `A` in an inconsistent manner
        return 1
# `foo` is `init=False`, inherited from `A`: not a constructor parameter.
B()
B(foo=2)  # E: Unexpected keyword argument `foo`
    "#,
);

pydantic_testcase!(
    test_private_attr_is_frozen,
    r#"
from pydantic import dataclasses
@dataclasses.dataclass(frozen=True)
class C:
  _x: int = 0
c = C()
# Unlike regular pydantic models, pydantic dataclasses treat private attributes as regular fields,
# so they respect frozen-ness.
c._x = 1  # E: frozen
    "#,
);

pydantic_testcase!(
    test_pydantic_dataclass_hash_inheritance,
    r#"
from typing import assert_type, reveal_type
from pydantic.dataclasses import dataclass

@dataclass
class Base:
    id: int

    def __hash__(self) -> int:
        return hash(self.id)

class PlainChild(Base):
    pass

reveal_type(PlainChild.__hash__)  # E: revealed type: (self: PlainChild) -> int
{PlainChild(id=1)}

# Re-decorated pydantic dataclass delegates to stdlib @dataclass, setting __hash__ = None.
@dataclass
class DecoratedChild(Base):
    name: str

assert_type(DecoratedChild.__hash__, None)
{DecoratedChild(id=1, name="a")}  # E: Set element of type `DecoratedChild` is not hashable
    "#,
);
