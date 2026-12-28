/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use crate::test::util::TestEnv;
use crate::testcase;

testcase!(
    test_first_use_reads_name_twice,
    r#"
def f():
    x = ["test"]
    y = g(x, x)  # E: Argument `list[str]` is not assignable to parameter `b` with type `list[int]` in function `g`
def g(a: list[str], b: list[int]) -> None:
    pass
"#,
);

testcase!(
    test_first_use_reads_name_twice_narrowing,
    r#"
from typing import assert_type
def test(x: list[int]) -> tuple[list[int], int]:
    y = x
    return (y, 0 if 0 in assert_type(y, list[int]) else 1)
"#,
);

testcase!(
    test_empty_list_class,
    r#"
from typing import assert_type, Any
x = []
assert_type(x, list[Any])
"#,
);

testcase!(
    test_simple_int_operation_in_loop,
    r#"
from typing import assert_type, Literal
x = 5
while True:
  x = x + 1
y = x  # E: This code is unreachable
assert_type(y, int)
"#,
);

testcase!(
    test_empty_list_is_generic,
    r#"
from typing import assert_type
def foo[T](x: list[T], y: list[T]) -> T: ...
r = foo([], [1])
assert_type(r, int)
"#,
);

testcase!(
    test_empty_list_append,
    r#"
from typing import assert_type
x = []
x.append(4)
assert_type(x, list[int])
"#,
);

testcase!(
    test_empty_list_check,
    r#"
from typing import Literal, assert_type
x = []
def f(x: list[Literal[4]]): ...
f(x)
assert_type(x, list[Literal[4]])
"#,
);

testcase!(
    test_empty_list_append_pow,
    r#"
from typing import assert_type
def f(a: int, b: int, c: int) -> None:
    x = []
    x.append(pow(a, b, c))
    assert_type(x, list[int])
"#,
);

// NOTE(grievejia): There's also an argument to be made that `y` should be inferred as
// `list[int] | list[Any]`, and `e` inferred as `int | Any`. The test case here is to ensure
// that if we ever want to take the alternative behavior, an explicit acknowledgement (of
// changing this test case) is required.
testcase!(
    test_or_empty_list,
    r#"
from typing import assert_type
def test(x: list[int]) -> None:
    y = x or []
    assert_type(y, list[int])
    for e in y:
        assert_type(e, int)
"#,
);

// Like `x or []`: without an ambient hint, the typed branch of a conditional
// expression serves as a soft hint so the empty display pins its element type.
testcase!(
    test_if_exp_empty_list,
    r#"
from typing import assert_type

def condition() -> bool:
    return True

result = list[int]() if condition() else []
assert_type(result, list[int])
"#,
);

testcase!(
    test_if_exp_empty_set_and_dict,
    r#"
from typing import assert_type

def condition() -> bool:
    return True

set_result = set[int]() if condition() else set()
assert_type(set_result, set[int])

dict_result = {"a": 1} if condition() else {}
assert_type(dict_result, dict[str, int])
"#,
);

testcase!(
    test_if_exp_empty_list_nested,
    r#"
from typing import assert_type

def condition() -> bool:
    return True

nested = [[1]] if condition() else []
assert_type(nested, list[list[int]])
"#,
);

testcase!(
    test_if_exp_ambient_hint_wins,
    r#"
from typing import assert_type

class A: ...
class B(A): ...

def condition() -> bool:
    return True

xs: list[A] = [B()] if condition() else []
assert_type(xs, list[A])
"#,
);

testcase!(
    test_if_exp_unrelated_branches_unaffected,
    r#"
from typing import Literal, assert_type

def condition() -> bool:
    return True

unrelated = 1 if condition() else "s"
assert_type(unrelated, Literal[1, "s"])
"#,
);

testcase!(
    test_if_exp_both_branches_empty,
    r#"
from typing import reveal_type

def condition() -> bool:
    return True

both_empty = [] if condition() else []
reveal_type(both_empty)  # E: revealed type: list[Unknown]
"#,
);

// Reverse ordering also pins, mirroring `[] or list[int]()`: the orelse hint
// solves the body's element variable.
testcase!(
    test_if_exp_empty_list_reverse,
    r#"
from typing import assert_type

def condition() -> bool:
    return True

reverse = [] if condition() else list[int]()
assert_type(reverse, list[int])
"#,
);

testcase!(
    test_solver_variables,
    r#"
from typing import assert_type, Any

def foo[T](x: list[T]) -> T: ...

def bar():
    if False:
        return foo([])  # E: This code is unreachable
    return foo([])

assert_type(bar(), Any)
"#,
);

testcase!(
    test_solver_variables_2,
    r#"
from typing import assert_type, Any
def foo[T](x: list[T]) -> T: ...
def bar(random: bool):
    if random:
        x = foo([])
    else:
        x = foo([1])
    assert_type(x, int | Any)
    "#,
);

testcase!(
    test_deferred_type_for_user_defined_generic,
    r#"
from typing import assert_type
class Box[T]:
    x: T | None = None
b = Box()
b.x = 1
assert_type(b, Box[int])
    "#,
);

testcase!(
    test_no_infer_with_first_use_for_user_defined_generic,
    TestEnv::new_with_infer_with_first_use(false),
    r#"
from typing import Any, assert_type
class Box[T]:
    x: T | None = None
b = Box()
b.x = 1
assert_type(b, Box[Any])
    "#,
);

testcase!(
    test_reveal_type_does_not_pin_user_defined_generic,
    r#"
from typing import reveal_type
class Box[T]:
    value: T
def f() -> Box[int]:
    x = Box()
    reveal_type(x)  # E: revealed type: Box[int]
    return x
    "#,
);

testcase!(
    test_reveal_type_does_not_pin_empty_list_return,
    r#"
from typing import reveal_type
def f() -> list[int]:
    x = list()
    reveal_type(x)  # E: revealed type: list[int]
    return x
    "#,
);

testcase!(
    test_reveal_type_unimported_does_not_pin,
    r#"
def f() -> list[int]:
    x = list()
    reveal_type(x)  # E: revealed type: list[int]  # E: `reveal_type` must be imported from `typing` for runtime usage
    return x
    "#,
);

testcase!(
    test_reveal_type_nested_expression_still_pins,
    r#"
from typing import assert_type, reveal_type
def takes_list(x: list[int]) -> None: ...
x = []
reveal_type(takes_list(x))  # E: revealed type: None
assert_type(x, list[int])
    "#,
);

testcase!(
    test_reveal_type_keyword_arg_is_analyzed_normally,
    r#"
from typing import reveal_type
reveal_type(obj=missing)  # E: reveal_type needs 1 positional argument, got 0  # E: `reveal_type` got an unexpected keyword argument `obj`  # E: Could not find name `missing`
    "#,
);

testcase!(
    test_deferred_type_for_indeterminate_generic_function_output,
    r#"
from typing import assert_type
def new_empty_list[T]() -> list[T]:
    ...
x = new_empty_list()
x.append(1)
assert_type(x, list[int])
"#,
);

testcase!(
    test_inference_when_first_use_does_not_determine_type,
    r#"
from typing import assert_type, Any
x = []
print(x)
x.append(1)
assert_type(x, list[Any])
"#,
);

// This used to fail when merging branches that all pointed to the same idx produced
// a Forward, because the equality check wouldn't compose across nested branches.
testcase!(
    test_inference_when_first_use_comes_after_nested_control_flow,
    r#"
from typing import assert_type, Any
x = []
if True:
    if False:
        pass  # E: This code is unreachable
x.append(1)
assert_type(x, list[int])
"#,
);

// A loop that writes no name on its way back to its head leaves every name, on its `break`s
// too, as it entered the loop, so the merges after it introduce nothing between `out` and its
// first use.
testcase!(
    test_inference_when_first_use_comes_after_a_loop_with_a_break,
    r#"
from typing import assert_type
def f(xs: list[list[int]], c: bool, ys: list[int]) -> None:
    out = []
    for x in xs:
        if c:
            for y in ys:
                if y in x:
                    break
        out.append(len(x))
    assert_type(out, list[int])
"#,
);

testcase!(
    test_inference_when_first_use_comes_after_loops_and_a_break,
    r#"
from typing import assert_type
def f(xs: list[list[int]], seen: set[int], c: bool, ys: list[int]) -> None:
    out = []
    for x in xs:
        for y in x:
            seen.add(y)
        if c:
            for y in ys:
                break
        out.append(len(x))
    assert_type(out, list[int])
"#,
);

testcase!(
    test_inference_when_first_use_comes_after_a_while_true_loop,
    r#"
from typing import assert_type
def f(xs: list[int], c: bool) -> None:
    out = []
    for x in xs:
        if c:
            while True:
                break
        out.append(x)
    assert_type(out, list[int])
"#,
);

// Where a `try` body may raise inside a loop that the body closed, a name the loop does not
// change holds the value it had entering the loop, so the `except` clause, and the loop around
// the statement, see `out` as it was assigned up to its first use.
testcase!(
    test_inference_when_first_use_is_in_a_loop_in_a_try_body,
    TestEnv::new().enable_implicit_any_empty_container_error(),
    r#"
from typing import assert_type
def f(xs: list[list[str]]) -> None:
    out = []
    for x in xs:
        try:
            for y in x:
                out.append(int(y))
        except ValueError:
            pass
    assert_type(out, list[int])
"#,
);

// An `except` clause sees the value that a name had at the start of its `try` statement where the
// body may raise before assigning the name, so a read in the clause is a use of that value.
testcase!(
    test_inference_when_first_use_is_in_an_except_clause,
    TestEnv::new().enable_implicit_any_empty_container_error(),
    r#"
from typing import assert_type
def send() -> dict[str, tuple[int, bytes]]: ...
def close() -> None: ...
def f(keys: list[str]) -> None:
    failed = {}
    try:
        try:
            failed = send()
        finally:
            close()
    except OSError:
        for key in keys:
            failed[key] = (1, b"")
    assert_type(failed, dict[str, tuple[int, bytes]])
"#,
);

// A `finally` body sees the value that a name had at the start of its `try` statement where the
// body may raise, so a read in the body is a use of that value.
testcase!(
    test_inference_when_first_use_is_in_a_finally_body,
    TestEnv::new().enable_implicit_any_empty_container_error(),
    r#"
from typing import assert_type
def f(xs: list[list[int]]) -> None:
    out = []
    for x in xs:
        try:
            for y in x:
                if out:
                    pass
        finally:
            out.append(1)
    assert_type(out, list[int])
"#,
);

// A read in an `except` clause is not the first use of a value that the body used first, nor of
// one that no state where the body may raise holds.
testcase!(
    test_inference_when_except_clause_reads_another_value,
    TestEnv::new().enable_implicit_any_empty_container_error(),
    r#"
from typing import assert_type
def risky() -> None: ...
def used_in_body() -> None:
    out = []
    try:
        out.append(1)
        out = [""]
        risky()
    except OSError:
        out.append(2)  # E: `Literal[2]` is not assignable to parameter `object` with type `str`
    assert_type(out, list[int] | list[str])
def assigned_before_raising() -> None:
    out = []  # E: Cannot infer type of empty container
    try:
        out = [1]
        risky()
        out = ["a"]
        risky()
    except OSError:
        out.append(2)  # E: `Literal[2]` is not assignable to parameter `object` with type `str`
"#,
);

fn env_two_exported_pins() -> TestEnv {
    TestEnv::one(
        "two_exported_pins",
        r#"
x = []
y = x.append(1)
z = x.append("1") # E: `Literal['1']` is not assignable to parameter `object` with type `int`
"#,
    )
}

testcase!(
    first_use_pins_type_when_exporting_simple_a,
    env_two_exported_pins(),
    r#"
from typing import assert_type
from two_exported_pins import y
assert_type(y, None)
from two_exported_pins import x
assert_type(x, list[int])
"#,
);

testcase!(
    first_use_pins_type_when_exporting_simple_b,
    env_two_exported_pins(),
    r#"
from typing import assert_type
from two_exported_pins import z
assert_type(z, None)
from two_exported_pins import x
assert_type(x, list[int])
"#,
);

fn env_first_use_nonpin_and_two_exported_pins() -> TestEnv {
    TestEnv::one(
        "first_use_nonpin_and_two_exported_pins",
        r#"
x = []
print(x)  # (first use does not pin type of x)
y = x.append(1)
z = x.append("1")
"#,
    )
}

testcase!(
    first_use_nonpin_and_two_exported_pins_a,
    env_first_use_nonpin_and_two_exported_pins(),
    r#"
from typing import assert_type, Any
from first_use_nonpin_and_two_exported_pins import y
assert_type(y, None)
from first_use_nonpin_and_two_exported_pins import x
assert_type(x, list[Any])
"#,
);

testcase!(
    first_use_nonpin_and_two_exported_pins_b,
    env_first_use_nonpin_and_two_exported_pins(),
    r#"
from typing import assert_type, Any
from first_use_nonpin_and_two_exported_pins import z
assert_type(z, None)
from first_use_nonpin_and_two_exported_pins import x
assert_type(x, list[Any])
"#,
);

fn env_inconsistent_pins_for_non_name_assign_placeholder() -> TestEnv {
    TestEnv::one(
        "inconsistent_pins_for_non_name_assign_placeholder",
        r#"
x, _ = [], 5
y = x.append(1)
z = x.append("1")
"#,
    )
}

testcase!(
    inconsistent_pins_for_non_name_assign_placeholder_a,
    env_inconsistent_pins_for_non_name_assign_placeholder(),
    r#"
from typing import assert_type, Any
from inconsistent_pins_for_non_name_assign_placeholder import y
assert_type(y, None)
from inconsistent_pins_for_non_name_assign_placeholder import x
assert_type(x, list[Any])
"#,
);

testcase!(
    inconsistent_pins_for_non_name_assign_placeholder_b,
    env_inconsistent_pins_for_non_name_assign_placeholder(),
    r#"
from typing import assert_type, Any
from inconsistent_pins_for_non_name_assign_placeholder import z
assert_type(z, None)
from inconsistent_pins_for_non_name_assign_placeholder import x
assert_type(x, list[Any])
"#,
);

fn env_chained_first_use_with_inconsistent_pins() -> TestEnv {
    TestEnv::one(
        "chained_first_use_with_inconsistent_pins",
        r#"
x = []
w = x
y = x.append(1)
z = w.append("1")
"#,
    )
}

testcase!(
    chained_first_use_with_inconsistent_pins_a,
    env_chained_first_use_with_inconsistent_pins(),
    r#"
from typing import assert_type, Any
from chained_first_use_with_inconsistent_pins import y
assert_type(y, None)
from chained_first_use_with_inconsistent_pins import x
assert_type(x, list[Any])
"#,
);

testcase!(
    chained_first_use_with_inconsistent_pins_b,
    env_chained_first_use_with_inconsistent_pins(),
    r#"
from typing import assert_type, Any
from chained_first_use_with_inconsistent_pins import z
assert_type(z, None)
from chained_first_use_with_inconsistent_pins import x
assert_type(x, list[Any])
"#,
);

// Tests for partial type inference in loops.
// These tests verify that first-use detection works correctly through phi nodes
// when reads are recorded after AST traversal.

testcase!(
    test_partial_type_first_use_in_for_loop,
    r#"
from typing import assert_type
x = []
for i in range(5):
    x.append(i)
assert_type(x, list[int])
"#,
);

testcase!(
    test_partial_type_first_use_in_while_loop,
    r#"
from typing import assert_type
x = []
i = 0
while i < 5:
    x.append(i)
    i += 1
assert_type(x, list[int])
"#,
);

testcase!(
    test_partial_type_first_use_in_nested_loops,
    r#"
from typing import assert_type
x = []
for i in range(5):
    for j in range(3):
        x.append(i + j)
assert_type(x, list[int])
"#,
);

testcase!(
    test_partial_type_secondary_read_in_loop,
    r#"
from typing import assert_type
x = []
for i in range(5):
    x.append(i)
    y = len(x)  # secondary read of x, doesn't reassign
assert_type(x, list[int])
"#,
);

testcase!(
    test_empty_container_constructor_call,
    r#"
from typing import assert_type

x = list()
x.append(1)
assert_type(x, list[int])

y = set()
y.add(2)
assert_type(y, set[int])

z = dict()
z['k'] = 3
assert_type(z, dict[str, int])
    "#,
);

testcase!(
    test_redundant_empty_container_constructor_call,
    r#"
from typing import assert_type

x = list([])
x.append(1)
assert_type(x, list[int])

y = dict({})
y['k'] = 3
assert_type(y, dict[str, int])
    "#,
);

testcase!(
    test_container_of_unknown_function_parameter,
    r#"
from typing import Any, assert_type
def f(a):
    x = list(a)
    x.append(1)
    assert_type(x, list[Any])

    y = set(a)
    y.add(2)
    assert_type(y, set[Any])

    z = dict(a)
    z['k'] = 3
    assert_type(z, dict[Any, Any])
    "#,
);

testcase!(
    test_partial_quantified_in_function,
    r#"
from typing import assert_type

def f[T](x: T | None) -> list[T]: ...

x = f(None)
x.append(5)
assert_type(x, list[int])
    "#,
);

testcase!(
    test_partial_quantified_in_class_constructor,
    r#"
from typing import assert_type

class A[T]:
    def __new__[T2](cls, x: T2 | None) -> "A[T2]": ...
    def add(self, x: T): ...

a = A(None)
a.add(5)
assert_type(a, A[int])
    "#,
);

testcase!(
    test_should_not_infer_on_first_use_if_solved_to_any,
    r#"
from typing import Any, assert_type

def f[T](x: list[T]) -> list[T]:
    return x

def g(x: Any):
    y = f(x)
    y.append(1)
    assert_type(y, list[Any])

# Make sure Any::Error behaves the same way as Any::Explicit
def h(x: ThisIsANameError):  # E: Could not find name
    y = f(x)
    y.append(1)
    assert_type(y, list[Any])
    "#,
);

// Regression test for https://github.com/pyrefly-org/pyrefly/issues/3088
testcase!(
    test_dict_with_initial_none_values,
    r#"
def parse(obj):
    data = {"a": None, "b": None, "c": None, "d": None, "e": None, "f": None, "g": None}

    for item in obj.select("div"):
        child = item.next_sibling.select_one("span")

        if item.string == "list_case":
            value = [x.strip() for x in child.strings][:-1]
        elif item.string == "update_case":
            data.update(
                {"a": child.select_one("a"), "b": child.select_one("b"), "c": None}
            )
            continue
        else:
            value = child.text

        data[item.string] = value
    return data
    "#,
);

testcase!(
    test_partial_inference_of_dict_through_overload,
    r#"
from typing import assert_type, overload, TypeVar

T = TypeVar('T')
d = {}

@overload
def f(x: dict[T, T], flag: str) -> None: ...
@overload
def f(x: dict[str, int], flag: int) -> None: ...
def f(x, flag) -> None: ...

f(d, 42)
assert_type(d, dict[str, int])
    "#,
);

// An index of unknown type matches both the `int` and the `slice` overload of
// `list.__getitem__`, which return `T` and `list[T]`. The result is `Any`, as it is for a list
// whose element type is known, and the call does not solve `T`.
testcase!(
    test_empty_list_with_unknown_index,
    r#"
from typing import Any, assert_type

def test(q, r: Any, known: list[int]):
    assert_type(known[q], Any)
    assert_type([][q], Any)

    foo = []
    assert_type(foo[q], Any)
    assert_type(foo, list[Any])

    bar = [[]]
    bar[q].append(1)
    bar[q].append("")
    assert_type(bar, list[list[Any]])

    baz = [[] for _ in range(3)]
    baz[r].append(1)
    assert_type(baz, list[list[Any]])

    qux = [[]]
    qux[q][q] = 1
    assert_type(qux, list[list[Any]])
    "#,
);

// `dict.get` has overloads that return `V | None`, `V`, and `V | T`. Choosing between them must not
// solve `V`.
testcase!(
    test_empty_dict_get_with_unknown_default,
    r#"
from typing import Any, assert_type

def test(q):
    foo = {}
    foo.get("a", q).bar
    assert_type(foo, dict[str, Any])
    "#,
);

testcase!(
    test_ambiguous_overload_does_not_solve_type_argument,
    r#"
from typing import Any, Callable, assert_type, overload

class Foo[T]:
    @overload
    def foo(self, x: int) -> T: ...
    @overload
    def foo(self, x: str) -> int: ...
    def foo(self, x) -> Any: ...

    @overload
    def bar(self, x: int) -> list[T]: ...
    @overload
    def bar(self, x: str) -> list[list[T]]: ...
    def bar(self, x) -> Any: ...

    def baz(self, x: T) -> None: ...

def apply[A, B](f: Callable[[A], B], x: A) -> B: ...

def test(q):
    x = Foo()
    assert_type(x.foo(q), Any)
    x.baz("")
    assert_type(x, Foo[Any])

    # `apply` chooses between the overloads of `bar` once it has solved `A`.
    y = Foo()
    apply(y.bar, q)
    assert_type(y, Foo[Any])
    "#,
);

// Two type parameters that are both unsolved can still be solved to different types, so the return
// types of the overloads are not the same, and the call does not make the type parameters the same.
testcase!(
    test_ambiguous_overload_keeps_type_arguments_apart,
    r#"
from typing import Any, assert_type, overload

class Foo[K, V]:
    @overload
    def foo(self, x: int) -> list[K]: ...
    @overload
    def foo(self, x: str) -> list[V]: ...
    def foo(self, x) -> Any: ...

    def bar(self, k: K, v: V) -> None: ...

def test(q):
    x = Foo()
    x.foo(q).append(1)
    assert_type(x, Foo[Any, Any])

    y = Foo()
    (y.foo(q), y.bar(1, ""))
    assert_type(y, Foo[int, str])
    "#,
);

// These overloads have the same return type whatever `T` is, so the result is not `Any`, and using
// it solves `T`.
testcase!(
    test_overloads_with_same_unsolved_return_type,
    r#"
from typing import Any, assert_type, overload

@overload
def foo[T](x: int, y: list[T]) -> list[T]: ...
@overload
def foo[T](x: str, y: list[T]) -> list[T]: ...
def foo(x, y) -> Any: ...

@overload
def bar[T](x: int) -> list[T]: ...
@overload
def bar[T](x: str) -> list[T]: ...
def bar(x) -> Any: ...

def test(q):
    x = []
    foo(q, x).append(1)
    assert_type(x, list[int])

    y = bar(q)
    y.append(1)
    assert_type(y, list[int])
    "#,
);

testcase!(
    test_container_literal_no_implicit_any,
    TestEnv::new().enable_implicit_any_error(),
    r#"
from typing import assert_type

foo = {"a": 1, "b": None}
assert_type(foo["a"], int)
assert_type(foo["b"], None)
assert_type(foo, dict[str, int | None])

bar = [1, None]
assert_type(bar, list[int | None])
    "#,
);

// Regression test: narrowing reads (like `item not in values`) should not block
// first-use inference. The `append` call after the narrowing should pin
// the empty list's element type.
testcase!(
    test_narrowing_does_not_block_first_use_inference,
    TestEnv::new().enable_implicit_any_error(),
    r#"
from typing import assert_type

values = []
for item in [1, 1, 2, 2, 3]:
    if item not in values:
        values.append(item)
assert_type(values, list[int])
    "#,
);

testcase!(
    test_list_of_or,
    r#"
from typing import assert_type, Sequence
def f(x: Sequence[object] | None):
    y = list(x or [])  # this should *not* pin on first use
    assert_type(y, list[object])
    y.append(1)
    y.append("")
    assert_type(y, list[object])
    "#,
);

// https://github.com/pyrefly-org/pyrefly/issues/3397
testcase!(
    test_if_else_empty_container_inferred_from_sibling_branch,
    r#"
from typing import assert_type, reveal_type

if input():
    x = ["a"]
    reveal_type(x)  # E: revealed type: list[str]
else:
    x = []
    reveal_type(x)  # E: revealed type: list[str]

assert_type(x, list[str])

y = [] if input() else ["a"]
assert_type(y, list[str])
"#,
);

testcase!(
    test_if_else_empty_container_variants,
    r#"
from typing import Literal, Mapping, Sequence, assert_type

class Box[T]:
    value: T | None = None

class SubList[T](list[T]):
    pass

def f(
    cond: bool,
    xs: list[str],
    lit_xs: list[Literal["a"]],
    seq: Sequence[int],
    mapping: Mapping[str, int],
    sub: SubList[int],
) -> None:
    # Empty container in first branch, typed in second
    if cond:
        a = []
    else:
        a = ["a"]
    assert_type(a, list[str])

    # Reassignment in one branch (both orders)
    b = ["a"]
    if cond:
        b = []
    assert_type(b, list[str])

    c = []
    if cond:
        c = ["a"]
    assert_type(c, list[str])

    # Dict, set, heterogeneous dict literal, nested container, and user-defined generic
    if cond:
        d = {"a": 1}
    else:
        d = {}
    assert_type(d, dict[str, int])

    if cond:
        d2 = {"a": 1, "b": "x"}
    else:
        d2 = {}
    assert_type(d2, dict[str, int | str])

    if cond:
        s = {1}
    else:
        s = set()
    assert_type(s, set[int])

    if cond:
        nested = [["a"]]
    else:
        nested = [[]]
    assert_type(nested, list[list[str]])

    if cond:
        box = Box[int]()
    else:
        box = Box()
    assert_type(box, Box[int])

    # Variable, literal-element list, supertype, and subclass siblings
    if cond:
        v = xs
    else:
        v = []
    assert_type(v, list[str])

    if cond:
        lit = lit_xs
    else:
        lit = []
    assert_type(lit, list[Literal["a"]])

    if cond:
        from_seq = seq
    else:
        from_seq = []
    assert_type(from_seq, Sequence[int])

    if cond:
        from_map = mapping
    else:
        from_map = {}
    assert_type(from_map, Mapping[str, int])

    if cond:
        from_sub = sub
    else:
        from_sub = []
    assert_type(from_sub, list[int])
"#,
);

testcase!(
    test_if_exp_empty_container_reverse_variants,
    r#"
from typing import Literal, assert_type

class Box[T]:
    value: T | None = None

def f(
    cond: bool,
    xs: list[str],
    lit_xs: list[Literal["a"]],
    ds: dict[str, int],
    ss: set[int],
) -> None:
    assert_type([] if cond else ["a"], list[str])
    assert_type([] if cond else xs, list[str])
    assert_type([] if cond else lit_xs, list[Literal["a"]])
    assert_type({} if cond else ds, dict[str, int])
    assert_type(set() if cond else {1}, set[int])
    assert_type(set() if cond else ss, set[int])
    assert_type(Box() if cond else Box[int](), Box[int])
"#,
);

testcase!(
    test_if_elif_else_empty_container_and_first_use_precedence,
    r#"
from typing import Any, assert_type

def f(c1: bool, c2: bool) -> None:
    # Unrelated branch does not interfere with sibling pinning
    if c1:
        a = None
    elif c2:
        a = []
    else:
        a = ["a"]
    assert_type(a, list[str] | None)

    # Multiple typed container branches plus an empty branch
    if c1:
        b = ["a"]
    elif c2:
        b = [1]
    else:
        b = []
    assert_type(b, list[str] | list[int])

    # Intra-branch first use takes precedence over sibling branches
    if c1:
        c = ["a"]
    else:
        c = []
        c.append(1)
    assert_type(c, list[str] | list[int])

    # Non-pinning intra-branch first use (like print) still finalizes to Unknown
    if c1:
        d = ["a"]
    else:
        d = []
        print(d)
    assert_type(d, list[str] | list[Any])

    # Sibling branch pinned by its own first use pins the empty sibling branch
    if c1:
        e = []
        e.append("a")
    else:
        e = []
    assert_type(e, list[str])
"#,
);

testcase!(
    test_if_else_empty_container_implicit_any_and_unreachable,
    TestEnv::new().enable_implicit_any_empty_container_error(),
    r#"
from typing import assert_type, reveal_type

def f(cond: bool) -> None:
    if cond:
        ok = ["a"]
    else:
        ok = []
    assert_type(ok, list[str])

    # Both branches empty: both remain uninferred and report the empty-container error
    if cond:
        both = []  # E: Cannot infer type of empty container
    else:
        both = []  # E: Cannot infer type of empty container
    reveal_type(both)  # E: revealed type: list[Unknown]

    # Unreachable sibling branch does not pin the empty container
    if False:
        dead = ["a"]  # E: This code is unreachable
    else:
        dead = []  # E: Cannot infer type of empty container
    reveal_type(dead)  # E: revealed type: list[Unknown]

    if cond:
        raised = ["a"]
        raise ValueError()
    else:
        raised = []  # E: Cannot infer type of empty container
    reveal_type(raised)  # E: revealed type: list[Unknown]

# Sequential module-level reassignments are not control-flow branches and must not
# cross-pin through Key::Anywhere.
seq = ["a"]
seq = []  # E: Cannot infer type of empty container
reveal_type(seq)  # E: revealed type: list[Unknown]
"#,
);

testcase!(
    test_if_else_empty_container_no_cycle_on_self_read,
    r#"
from typing import reveal_type

def f(cond: bool) -> None:
    x = []
    if cond:
        x = [reveal_type(x)]  # E: revealed type: list[Unknown]
    reveal_type(x)  # E: revealed type: list[list[Unknown]] | list[Unknown]

    y = []
    if y:
        y = ["a"]
    reveal_type(y)  # E: revealed type: list[str] | list[Unknown]
"#,
);

testcase!(
    test_if_exp_empty_list_reverse_no_infer_with_first_use,
    TestEnv::new_with_infer_with_first_use(false),
    r#"
from typing import assert_type

def f(cond: bool) -> None:
    y = [] if cond else ["a"]
    assert_type(y, list[str])

    # With infer_with_first_use=false, intra-branch mutations are not tracked, so
    # an empty list in else must not be pinned to the if branch's type.
    if cond:
        x = ["a"]
    else:
        x = []
        x.append(1)
"#,
);
