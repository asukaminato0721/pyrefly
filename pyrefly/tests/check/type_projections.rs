/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use crate::testcase;

// https://github.com/pyrefly-org/pyrefly/issues/1172
testcase!(
    test_isinstance_narrows_to_star_projection,
    r#"
from typing import assert_type, reveal_type

class A[T]:
    def get(self) -> T: ...
    def set(self, value: T): ...

def f(a: object):
    if isinstance(a, A):
        assert_type(a.get(), object)
        a.set(1)  # E: Argument `Literal[1]` is not assignable to parameter `value` with type `Never`
        reveal_type(a)  # E: revealed type: A[*]

a = A[str]()
f(a)
assert_type(a.get() + ", world!", str)
"#,
);

testcase!(
    test_isinstance_star_projection_bounded_and_constrained,
    r#"
from typing import assert_type, reveal_type

class Bounded[T: int]:
    def get(self) -> T: ...
    def set(self, value: T) -> None: ...

class Constrained[T: (int, str)]:
    def get(self) -> T: ...
    def set(self, value: T) -> None: ...

def check_bounded(x: object) -> None:
    if isinstance(x, Bounded):
        reveal_type(x)  # E: revealed type: Bounded[*]
        assert_type(x.get(), int)
        x.set(1)  # E: Argument `Literal[1]` is not assignable to parameter `value` with type `Never`

def check_constrained(x: object) -> None:
    if isinstance(x, Constrained):
        reveal_type(x)  # E: revealed type: Constrained[*]
        assert_type(x.get(), int | str)
        x.set(1)  # E: Argument `Literal[1]` is not assignable to parameter `value` with type `Never`
"#,
);

testcase!(
    test_isinstance_partial_constraint_keeps_known_and_projects_unknown,
    r#"
from typing import Any, assert_type, reveal_type

class Base[T]:
    def get_t(self) -> T: ...

class Sub[T, U](Base[T]):
    def get_u(self) -> U: ...
    def set_u(self, value: U) -> None: ...

def from_base(x: Base[str]) -> None:
    if isinstance(x, Sub):
        reveal_type(x)  # E: revealed type: Sub[str, *]
        assert_type(x.get_t(), str)
        assert_type(x.get_u(), object)
        x.set_u(1)  # E: Argument `Literal[1]` is not assignable to parameter `value` with type `Never`

def from_any(x: Any) -> None:
    if isinstance(x, Sub):
        reveal_type(x)  # E: revealed type: Sub[Unknown, Unknown]
"#,
);

testcase!(
    test_out_in_star_subtyping_and_methods,
    r#"
from typing import Any, Never, assert_type, reveal_type
from pyrefly_extensions import In, Out, Star

class Box[T]:
    def get(self) -> T: ...
    def set(self, value: T) -> None: ...

def check_out(b: Box[Out[int]]) -> None:
    reveal_type(b)  # E: revealed type: Box[out int]
    assert_type(b.get(), int)
    b.set(1)  # E: Argument `Literal[1]` is not assignable to parameter `value` with type `Never`
    x: Box[int] = b  # E: `Box[out int]` is not assignable to `Box[int]`
    y: Box[Out[object]] = b
    z: Box[Star] = b

def check_in(b: Box[In[int]]) -> None:
    reveal_type(b)  # E: revealed type: Box[in int]
    assert_type(b.get(), object)
    b.set(1)
    b.set("hi")  # E: Argument `Literal['hi']` is not assignable to parameter `value` with type `int`
    x: Box[int] = b  # E: `Box[in int]` is not assignable to `Box[int]`
    y: Box[In[bool]] = b
    z: Box[Star] = b

def check_star(b: Box[Star]) -> None:
    reveal_type(b)  # E: revealed type: Box[*]
    assert_type(b.get(), object)
    b.set(1)  # E: Argument `Literal[1]` is not assignable to parameter `value` with type `Never`
    assert_type(b, Box[Out[object]])
    # Star is not equivalent to Any.
    assert_type(b, Box[Any])  # E: assert_type

def check_assignments(
    b_bool: Box[bool],
    b_int: Box[int],
    b_obj: Box[object],
) -> None:
    out_int: Box[Out[int]] = b_bool
    out_int2: Box[Out[int]] = b_int
    out_int_err: Box[Out[int]] = b_obj  # E: `Box[object]` is not assignable to `Box[out int]`

    in_int: Box[In[int]] = b_obj
    in_int2: Box[In[int]] = b_int
    in_int_err: Box[In[int]] = b_bool  # E: `Box[bool]` is not assignable to `Box[in int]`

    star1: Box[Star] = b_bool
    star2: Box[Star] = b_obj
    star3: Box[Star] = out_int
    star4: Box[Star] = in_int
"#,
);

testcase!(
    test_bounded_in_and_out_projections,
    r#"
from typing import assert_type
from pyrefly_extensions import In, Out, Star

class NumBox[T: int]:
    def get(self) -> T: ...
    def set(self, value: T) -> None: ...

def f(b_in: NumBox[In[bool]], b_star: NumBox[Star]) -> None:
    assert_type(b_in.get(), int)
    b_in.set(True)
    b_in.set(1)  # E: Argument `Literal[1]` is not assignable to parameter `value` with type `bool`

    assert_type(b_star.get(), int)
    assert_type(b_star, NumBox[Out[int]])
    err: NumBox[Out[bool]] = b_star  # E: `NumBox[*]` is not assignable to `NumBox[out bool]`
"#,
);

testcase!(
    test_projected_mutable_attributes_and_properties,
    r#"
from typing import assert_type
from pyrefly_extensions import In, Out, Star

class Box[T]:
    value: T

    @property
    def prop(self) -> T: ...
    @prop.setter
    def prop(self, v: T) -> None: ...

def check_out(b: Box[Out[int]]) -> None:
    assert_type(b.value, int)
    b.value = 1  # E: `Literal[1]` is not assignable to attribute `value` with type `Never`
    assert_type(b.prop, int)
    b.prop = 1  # E: Argument `Literal[1]` is not assignable to parameter `v` with type `Never`

def check_in(b: Box[In[int]]) -> None:
    assert_type(b.value, object)
    b.value = 1
    b.value = "bad"  # E: `Literal['bad']` is not assignable to attribute `value` with type `int`
    assert_type(b.prop, object)
    b.prop = 1
    b.prop = "bad"  # E: Argument `Literal['bad']` is not assignable to parameter `v` with type `int`

def check_star(b: Box[Star]) -> None:
    assert_type(b.value, object)
    b.value = 1  # E: `Literal[1]` is not assignable to attribute `value` with type `Never`
    assert_type(b.prop, object)
    b.prop = 1  # E: Argument `Literal[1]` is not assignable to parameter `v` with type `Never`
"#,
);

testcase!(
    test_higher_order_and_nested_generic_projections,
    r#"
from collections.abc import Callable
from typing import Never, assert_type, reveal_type
from pyrefly_extensions import In, Out, Star

class Box[T]:
    def apply(self, cb: Callable[[T], None]) -> None: ...
    def make_setter(self) -> Callable[[T], None]: ...
    def get_list(self) -> list[T]: ...
    def take_list(self, xs: list[T]) -> None: ...
    def copy_into(self, dst: list[In[T]]) -> None: ...

def accept_int(x: int) -> None: ...
def accept_bool(x: bool) -> None: ...

def check_out(b: Box[Out[int]], objs: list[object]) -> None:
    b.apply(accept_int)
    b.apply(accept_bool)  # E: Argument `(x: bool) -> None` is not assignable to parameter `cb` with type `(int) -> None`
    setter = b.make_setter()
    assert_type(setter, Callable[[Never], None])

    xs = b.get_list()
    reveal_type(xs)  # E: revealed type: list[out int]
    assert_type(xs[0], int)
    xs.append(1)  # E: Argument `Literal[1]` is not assignable to parameter `object` with type `Never`

    b.take_list([1])  # E: Argument `list[int]` is not assignable to parameter `xs` with type `Never`
    b.copy_into(objs)

def check_in(b: Box[In[int]]) -> None:
    xs = b.get_list()
    reveal_type(xs)  # E: revealed type: list[in int]
    assert_type(xs[0], object)
    xs.append(1)
    xs.append("bad")  # E: Argument `Literal['bad']` is not assignable to parameter `object` with type `int`

def check_star(b: Box[Star]) -> None:
    xs = b.get_list()
    reveal_type(xs)  # E: revealed type: list[*]
    assert_type(xs[0], object)
    xs.append(1)  # E: Argument `Literal[1]` is not assignable to parameter `object` with type `Never`
"#,
);

testcase!(
    test_builtin_containers_with_projections,
    r#"
from collections.abc import Sequence
from typing import assert_type, reveal_type
from pyrefly_extensions import In, Out, Star

def check_list_out(xs: list[Out[int]]) -> None:
    assert_type(xs[0], int)
    for x in xs:
        assert_type(x, int)
    xs.append(1)  # E: Argument `Literal[1]` is not assignable to parameter `object` with type `Never`
    xs[0] = 1  # E: Argument `Literal[1]` is not assignable to parameter `value` with type `Never`
    seq: Sequence[int] = xs
    copied = xs.copy()
    reveal_type(copied)  # E: revealed type: list[out int]

def check_list_in(xs: list[In[int]]) -> None:
    assert_type(xs[0], object)
    xs.append(1)
    xs.append("bad")  # E: Argument `Literal['bad']` is not assignable to parameter `object` with type `int`
    xs[0] = 1

def check_isinstance_list(x: object) -> None:
    if isinstance(x, list):
        reveal_type(x)  # E: revealed type: list[*]
        assert_type(x[0], object)
        x.append(1)  # E: Argument `Literal[1]` is not assignable to parameter `object` with type `Never`
        seq: Sequence[object] = x

def check_dict_projections(d: dict[Out[str], Out[int]], obj: object) -> None:
    merged = {**d}
    assert_type(merged, dict[str, int])
    d["a"] = 1  # E: Argument `Literal['a']` is not assignable to parameter `key` with type `Never`  # E: Argument `Literal[1]` is not assignable to parameter `value` with type `Never`
    if isinstance(obj, dict):
        reveal_type(obj)  # E: revealed type: dict[*, *]
        copied = {**obj}
        assert_type(copied, dict[object, object])
        obj["a"] = 1  # E: Argument `Literal['a']` is not assignable to parameter `key` with type `Never`  # E: Argument `Literal[1]` is not assignable to parameter `value` with type `Never`
"#,
);

testcase!(
    test_superclass_and_protocol_subtyping_with_projections,
    r#"
from typing import Protocol, assert_type
from pyrefly_extensions import In, Out, Star

class Base[T]:
    def get(self) -> T: ...
    def set(self, value: T) -> None: ...

class Sub[U](Base[U]): ...
class SubList[U](Base[list[U]]): ...

class Readable[T](Protocol):
    def get(self) -> T: ...

class Writable[T](Protocol):
    def set(self, value: T) -> None: ...

def check_inheritance(s: Sub[Out[int]], sl: SubList[Out[int]]) -> None:
    b1: Base[Out[int]] = s
    b2: Base[Star] = s
    b3: Base[int] = s  # E: `Sub[out int]` is not assignable to `Base[int]`

    bl1: Base[Out[list[Out[int]]]] = sl
    bl2: Base[list[Out[int]]] = sl  # E: `SubList[out int]` is not assignable to `Base[list[out int]]`

def check_protocols(b_out: Base[Out[int]], b_in: Base[In[int]], b_star: Base[Star]) -> None:
    r1: Readable[int] = b_out
    r2: Readable[object] = b_star
    w1: Writable[int] = b_in
    w_err: Writable[int] = b_out  # E: `Base[out int]` is not assignable to `Writable[int]`
    r_err: Readable[int] = b_in  # E: `Base[in int]` is not assignable to `Readable[int]`
"#,
);

testcase!(
    test_declaration_site_variance_interaction,
    r#"
from collections.abc import Sequence
from typing import Never, assert_type
from pyrefly_extensions import In, Out, Star

class Sink[T]:
    def put(self, value: T) -> None: ...

def check_covariant(s_out: Sequence[Out[int]], s_star: Sequence[Star], s_int: Sequence[int]) -> None:
    assert_type(s_out, Sequence[int])
    assert_type(s_star, Sequence[object])
    a: Sequence[Out[int]] = s_int

def check_contravariant(k_in: Sink[In[int]], k_star: Sink[Star], k_int: Sink[int]) -> None:
    assert_type(k_in, Sink[int])
    assert_type(k_star, Sink[Never])
    a: Sink[In[int]] = k_int
"#,
);

testcase!(
    test_generic_function_inference_with_projections,
    r#"
from typing import assert_type
from pyrefly_extensions import In, Out, Star

class Box[T]:
    def get(self) -> T: ...
    def set(self, value: T) -> None: ...

def read[T](b: Box[Out[T]]) -> T:
    return b.get()

def write[T](b: Box[In[T]], val: T) -> None:
    b.set(val)

def mutate[T](b: Box[T]) -> None: ...

def test_calls(b_int: Box[int], b_obj: Box[object], b_bool: Box[bool], b_out: Box[Out[str]]) -> None:
    assert_type(read(b_int), int)
    assert_type(read(b_out), str)
    write(b_obj, 1)
    write(b_int, True)
    mutate(b_out)  # E: Argument `Box[out str]` is not assignable to parameter `b` with type `Box[str]`
"#,
);

testcase!(
    test_variance_inference_and_type_aliases_with_projections,
    r#"
from typing import assert_type
from pyrefly_extensions import In, Out, Star

class Reader[T]:
    def items(self) -> list[Out[T]]: ...

class Writer[T]:
    def items(self) -> list[In[T]]: ...

def check_inferred_variance(r_bool: Reader[bool], w_int: Writer[int]) -> None:
    r_int: Reader[int] = r_bool
    w_bool: Writer[bool] = w_int

type MyList[T] = list[T]

def check_alias(xs: MyList[Out[int]], ys: MyList[Star]) -> None:
    assert_type(xs, list[Out[int]])
    assert_type(ys, list[Star])
    assert_type(xs[0], int)
    xs.append(1)  # E: Argument `Literal[1]` is not assignable to parameter `object` with type `Never`
"#,
);

testcase!(
    test_invalid_type_projection_uses,
    r#"
from pyrefly_extensions import In, Out, Star

class Box[T]: ...
class NumBox[T: int]: ...
class WithParamSpec[**P]: ...
class WithTypeVarTuple[*Ts]: ...

x1: Out[int]  # E: Type projections (`Out`, `In`, `Star`) are only allowed as type arguments
x2: In[int]  # E: Type projections (`Out`, `In`, `Star`) are only allowed as type arguments
x3: Star  # E: Type projections (`Out`, `In`, `Star`) are only allowed as type arguments

bad_nested1: Box[Out[Out[int]]]  # E: Type projections (`Out`, `In`, `Star`) are only allowed as type arguments
bad_nested2: Box[Out[Star]]  # E: Type projections (`Out`, `In`, `Star`) are only allowed as type arguments
bad_nested3: Box[In[Out[int]]]  # E: Type projections (`Out`, `In`, `Star`) are only allowed as type arguments
bad_star_sub: Box[Star[int]]  # E: `Star` may not be subscripted
bad_out_arity: Box[Out[int, str]]  # E: Expected 1 type argument for `Out`, got 2
bad_in_arity: Box[In[int, str]]  # E: Expected 1 type argument for `In`, got 2

class BadBase(Box[Out[int]]): ...  # E: Type projections (`Out`, `In`, `Star`) are only allowed as type arguments

bad_bound1: NumBox[Out[str]]  # E: `str` is not assignable to upper bound `int` of type variable `T`
bad_bound2: NumBox[In[str]]  # E: `str` is not assignable to upper bound `int` of type variable `T`
ok_bound1: NumBox[Out[bool]]
ok_bound2: NumBox[In[bool]]
ok_bound3: NumBox[Star]

bad_ps: WithParamSpec[Star]  # E: Type projections cannot be used for a `ParamSpec` parameter
bad_tvt: WithTypeVarTuple[Star]  # E: Type projections cannot be used for a `TypeVarTuple` parameter
"#,
);
