/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use crate::pydantic_testcase;

pydantic_testcase!(
    test_config_conditional_extra,
    r#"
from pydantic import BaseModel

class User(BaseModel):
    name: str
    age: int

u = User(name="Alice", age=30)
print(u)
"#,
);

pydantic_testcase!(
    test_model_config,
    r#"
from pydantic import BaseModel, ConfigDict

class Model(BaseModel):
    model_config = ConfigDict(frozen=True)
    x: int = 42

m = Model()
m.x = 10 # E: Cannot set field `x`
"#,
);

pydantic_testcase!(
    test_model_config_dict_func,
    r#"
from pydantic import BaseModel

class Model(BaseModel):
    model_config = dict(frozen=True)

    x: int = 42

m = Model()
m.x = 10 # E: Cannot set field `x`
"#,
);

pydantic_testcase!(
    test_model_config_dict_display,
    r#"
from pydantic import BaseModel

class Model(BaseModel):
    model_config = {'frozen': True}

    x: int = 42

m = Model()
m.x = 10 # E: Cannot set field `x`
"#,
);

pydantic_testcase!(
    test_not_a_pydantic_model,
    r#"
from pydantic import ConfigDict

class Model:
    model_config = ConfigDict(frozen=True)
    x: int = 42

m = Model()
m.x = 10 
"#,
);

// This is a corner case, but since y is annotated, we consider it a field
pydantic_testcase!(
    test_model_config_alias,
    r#"
from pydantic import BaseModel, ConfigDict

class Model(BaseModel):
    y: ConfigDict = ConfigDict(frozen=True)
    model_config = y
    x: int = 42

m = Model()
m.x = 10
"#,
);

pydantic_testcase!(
    bug = "We should raise an error on y because all model fields require an annotation.",
    test_model_config_y,
    r#"
from pydantic import BaseModel, ConfigDict

class Model(BaseModel):
    y = ConfigDict(frozen=True)
    x: int = 42

m = Model()
m.x = 10 
"#,
);

// Only the last config is considered
pydantic_testcase!(
    test_model_two_config,
    r#"
from pydantic import BaseModel, ConfigDict

class Model(BaseModel):
    model_config = ConfigDict(frozen=True)
    model_config = ConfigDict(frozen=False)
    x: int = 42

m = Model()
m.x = 10
"#,
);

pydantic_testcase!(
    test_frozen_model_subclass,
    r#"
from pydantic import BaseModel, ConfigDict

class Model(BaseModel):
    model_config = ConfigDict(frozen=True)
    x: int = 42

class Model2(Model):
    model_config = ConfigDict(frozen=False)

m = Model2()
m.x = 10
"#,
);

pydantic_testcase!(
    test_frozen_model_subclass_assignment,
    r#"
from typing import Literal, assert_type
from pydantic import BaseModel, ConfigDict

class Model(BaseModel):
    model_config = ConfigDict(frozen=True)
    x: int = 42

class Model2(Model):
    model_config = ConfigDict(frozen=False)

m = Model2()
m.x = "oops"  # E: `Literal['oops']` is not assignable to attribute `x` with type `int`
m.x = 10
assert_type(m.x, Literal[10])
"#,
);

pydantic_testcase!(
    test_non_frozen_model_keeps_other_read_only_fields,
    r#"
from typing import ClassVar, Final
from pydantic import BaseModel, ConfigDict

class Model(BaseModel):
    x: Final[int] = 1
    y: Final[int]
    cv: ClassVar[int] = 0
    class Inner: ...

m = Model(y=1)
m.x = 2  # E: Cannot set field `x`
m.y = 2  # E: Cannot set field `y`
m.cv = 1  # E: Cannot set field `cv`
m.Inner = Model.Inner  # E: Cannot set field `Inner`

class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)
    a: int
    b: Final[int] = 1

class Child(Frozen):
    model_config = ConfigDict(frozen=False)

c = Child(a=1)
c.a = 2
c.b = 2  # E: Cannot set field `b`
"#,
);

pydantic_testcase!(
    test_frozen_model_default,
    r#"
from pydantic import BaseModel
class A(BaseModel, frozen=True):
    x: int

a = A(x=0)
a.x = 1 # E: Cannot set field `x`

class B(A):
    pass

b = B(x=0)
b.x = 1 # E: Cannot set field `x`
"#,
);

pydantic_testcase!(
    test_config_inheritance,
    r#"
from pydantic import BaseModel, ConfigDict

class Base(BaseModel):
    model_config = ConfigDict(extra='forbid')

class Sub(Base):
    a: int

class Sub2(Sub):
    a: int
    
Sub(a=1, y=2) # E: Unexpected keyword argument `y` in function `Sub.__init__`
Sub2(a=1, y=2) # E: Unexpected keyword argument `y` in function `Sub2.__init__`

class Base3(BaseModel):
    model_config = ConfigDict(extra='allow')

class Sub3(Base3):
    a: int
    
Sub3(a=1, y=2) 
"#,
);

pydantic_testcase!(
    test_two_config_values,
    r#"
from pydantic import BaseModel, ConfigDict
class A(BaseModel):
    x: int
    model_config = ConfigDict(frozen=True, strict=True)
a = A(x=0)
a.x = 1  # E: Cannot set field `x`
A(x='oops')  # E: `Literal['oops']` is not assignable to parameter `x`
    "#,
);

pydantic_testcase!(
    test_hashable_model_inheritance,
    r#"
from typing import Hashable, assert_type, reveal_type
from pydantic import BaseModel, ConfigDict, RootModel
from pydantic_settings import BaseSettings

class Plain(BaseModel):
    id: int

assert_type(Plain.__hash__, None)
{Plain(id=1)}  # E: Set element of type `Plain` is not hashable

class PlainChild(Plain):
    name: str

assert_type(PlainChild.__hash__, None)
{PlainChild(id=1, name="a")}  # E: Set element of type `PlainChild` is not hashable

class CustomHashBase(BaseModel):
    id: int

    def __hash__(self) -> int:
        return hash(self.id)

class CustomHashChild(CustomHashBase):
    name: str

reveal_type(CustomHashBase.__hash__)  # E: revealed type: (self: CustomHashBase) -> int
reveal_type(CustomHashChild.__hash__)  # E: revealed type: (self: CustomHashChild) -> int
h1: Hashable = CustomHashChild(id=1, name="a")
{CustomHashChild(id=1, name="a")}

class FrozenBase(BaseModel, frozen=True):
    id: int

class FrozenChild(FrozenBase):
    name: str

class FrozenConfigDict(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: int

{FrozenBase(id=1)}
{FrozenChild(id=1, name="a")}
{FrozenConfigDict(id=1)}

# Non-frozen subclass of a frozen model inherits the base's generated __hash__ at runtime.
class UnfrozenChild(FrozenBase, frozen=False):
    name: str

{UnfrozenChild(id=1, name="a")}

class PlainRoot(RootModel[int]):
    pass

assert_type(PlainRoot.__hash__, None)
{PlainRoot(1)}  # E: Set element of type `PlainRoot` is not hashable

class CustomHashRoot(RootModel[int]):
    def __hash__(self) -> int:
        return hash(self.root)

class CustomHashRootChild(CustomHashRoot):
    pass

reveal_type(CustomHashRootChild.__hash__)  # E: revealed type: (self: CustomHashRootChild) -> int
{CustomHashRootChild(1)}

class FrozenRoot(RootModel[int], frozen=True):
    pass

{FrozenRoot(1)}

class PlainSettings(BaseSettings):
    id: int = 1

assert_type(PlainSettings.__hash__, None)
{PlainSettings()}  # E: Set element of type `PlainSettings` is not hashable

class CustomHashSettings(BaseSettings):
    id: int = 1

    def __hash__(self) -> int:
        return hash(self.id)

class CustomHashSettingsChild(CustomHashSettings):
    name: str = "a"

reveal_type(CustomHashSettingsChild.__hash__)  # E: revealed type: (self: CustomHashSettingsChild) -> int
{CustomHashSettingsChild()}
    "#,
);
