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
    test_decorator_config,
    r#"
from typing import Callable, TypeVar
from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass

T = TypeVar("T")

@dataclass(config=ConfigDict(strict=True))
class Strict:
    x: int
Strict(x="1")  # E: Argument `Literal['1']` is not assignable to parameter `x` with type `int`

@dataclass(config=ConfigDict(validate_by_name=True))
class ByName:
    x: int = Field(validation_alias="y")
ByName(x=1)
ByName(y=1)

@dataclass(config=ConfigDict(frozen=True))
class Frozen:
    x: int
Frozen(x=1).x = 2  # E: Cannot set field `x`

def register(config: object) -> Callable[[T], T]: ...

# Only the config passed to the pydantic decorator configures the class.
@register(config=object())
@dataclass(config=ConfigDict(frozen=True))
class Registered:
    x: int
Registered(x=1).x = 2  # E: Cannot set field `x`
    "#,
);

pydantic_testcase!(
    test_dunder_pydantic_config,
    r#"
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

@dataclass
class Strict:
    __pydantic_config__ = ConfigDict(strict=True)
    x: int
Strict(x="1")  # E: Argument `Literal['1']` is not assignable to parameter `x` with type `int`

# The decorator's `config` argument takes priority over `__pydantic_config__`.
@dataclass(config=ConfigDict(strict=False))
class Lax:
    __pydantic_config__ = ConfigDict(strict=True)
    x: int
Lax(x="1")
    "#,
);

pydantic_testcase!(
    test_model_config_is_ignored,
    r#"
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

# Unlike a model, a pydantic dataclass does not read `model_config`.
@dataclass
class A:
    model_config = ConfigDict(strict=True)
    x: int
A(x="1")
    "#,
);

pydantic_testcase!(
    test_inherited_config,
    r#"
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

@dataclass(config=ConfigDict(strict=True))
class Parent:
    x: int

@dataclass
class Child(Parent):
    y: int = 0
Child(x="1")  # E: Argument `Literal['1']` is not assignable to parameter `x` with type `int`

# A subclass's own config replaces the inherited one as a whole.
@dataclass(config=ConfigDict(validate_by_name=True))
class LaxChild(Parent):
    y: int = 0
LaxChild(x="1")

@dataclass(config=ConfigDict(frozen=True))
class FrozenParent:
    x: int

# The inherited config makes this subclass frozen too.
@dataclass
class FrozenByConfig(FrozenParent):
    y: int = 0
FrozenByConfig(x=1).y = 1  # E: Cannot set field `y`

# The decorator's `frozen` argument takes priority over the config.
@dataclass(frozen=False)
class NotFrozen(FrozenParent):  # E: Cannot inherit non-frozen dataclass `NotFrozen` from frozen dataclass `FrozenParent`
    y: int = 0
    "#,
);

pydantic_testcase!(
    test_frozen_inheritance,
    r#"
from pydantic.dataclasses import dataclass

@dataclass(frozen=True)
class Frozen:
    x: int

# Like a standard dataclass, this raises a `TypeError` at runtime.
@dataclass
class NotFrozen(Frozen):  # E: Cannot inherit non-frozen dataclass `NotFrozen` from frozen dataclass `Frozen`
    y: int
NotFrozen(x=1, y=1).x = 2  # E: Cannot set field `x`

@dataclass
class Base:
    x: int

@dataclass(frozen=True)
class FrozenChild(Base):  # E: Cannot inherit frozen dataclass `FrozenChild` from non-frozen dataclass `Base`
    y: int
    "#,
);

pydantic_testcase!(
    test_field_frozen_is_ignored,
    r#"
from pydantic import Field
from pydantic.dataclasses import dataclass

# Unlike on a model, `Field(frozen=True)` has no effect on a pydantic dataclass.
@dataclass
class A:
    x: int = Field(default=0, frozen=True)
A().x = 1
    "#,
);

pydantic_testcase!(
    test_stdlib_dataclass_subclass,
    r#"
import dataclasses
from pydantic import Field
from pydantic.dataclasses import dataclass

@dataclass
class A:
    x: int = Field(gt=1)

# The standard decorator gives `B` the standard `__init__`, which does not validate.
@dataclasses.dataclass
class B(A):
    y: int = 0
B(x=0)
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
