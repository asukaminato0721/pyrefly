/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use crate::test::util::TestEnv;
use crate::testcase;

testcase!(
    test_target_string_checked,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import patch

with patch("other.foo"):  # E: No attribute `foo` in module `other`
    pass
"#,
);

testcase!(
    test_current_module_checked,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import patch

with patch("main.foo"):  # E: No attribute `foo` in module `main`
    pass
"#,
);

// `mock.patch` adds `create=True` for us when patching a builtin name on a module, so these
// targets are legal despite `other` defining neither name.
testcase!(
    test_builtin_name_on_module_skipped,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import patch

with patch("other.open"):
    pass

with patch("other.ValueError"):
    pass
"#,
);

testcase!(
    test_implicit_builtin_reexport_checked,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import patch

with patch("other.sys"):  # E: No attribute `sys` in module `other`
    pass
"#,
);

// Mirrors the shape seen in the wild (mkdocs, flake8): decorator form, with a replacement passed
// positionally.
testcase!(
    test_builtin_name_on_module_decorator_skipped,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import mock_open, patch

@patch("other.open", mock_open(read_data="x"))
def test() -> None:
    pass
"#,
);

testcase!(
    test_decorator_target_checked,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import patch

@patch("other.foo")  # E: No attribute `foo` in module `other`
def test() -> None:
    pass
"#,
);

// `create=True` is forced regardless of what the caller passed, so an explicit `create=False`
// does not bring the check back.
testcase!(
    test_builtin_name_with_create_false_skipped,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import patch

with patch("other.open", create=False):
    pass
"#,
);

// The rule applies only when the patch target is a module, not a class.
testcase!(
    test_builtin_name_on_class_checked,
    TestEnv::one("other", "class C:\n    existing = 0"),
    r#"
from unittest.mock import patch

with patch("other.C.open"):  # E: Class `C` has no class attribute `open`
    pass
"#,
);

// Only the final component is fetched with `getattr`; intermediate ones are imported, so a
// builtin name in the middle of a target gets no exemption.
testcase!(
    test_builtin_name_as_intermediate_checked,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import patch

with patch("other.open.write"):  # E: No attribute `open` in module `other`
    pass
"#,
);

testcase!(
    test_create_true_skipped,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import patch

with patch("other.foo", create=True):
    pass
"#,
);

testcase!(
    test_unknown_create_skipped,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import patch

def test(create: bool) -> None:
    with patch("other.foo", create=create):
        pass
"#,
);

testcase!(
    test_positional_create_skipped,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import DEFAULT, patch

with patch("other.foo", DEFAULT, None, True):
    pass
"#,
);

testcase!(
    test_kwargs_create_skipped,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import patch

with patch("other.foo", **{"create": True}):
    pass
"#,
);

testcase!(
    test_create_false_checked,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import patch

with patch("other.foo", create=False):  # E: No attribute `foo` in module `other`
    pass
"#,
);

testcase!(
    test_private_checked,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import patch

with patch("other._MAXLINE"):  # E: No attribute `_MAXLINE` in module `other`
    pass
"#,
);

testcase!(
    test_private_valid,
    TestEnv::one("other", "_private = 0"),
    r#"
from unittest.mock import patch

with patch("other._private"):
    pass
"#,
);

testcase!(
    test_nested_attributes_checked,
    TestEnv::one("other", "class C:\n    existing = 0\ninstance = C()"),
    r#"
from unittest.mock import patch

with patch("other.C.missing"):  # E: Class `C` has no class attribute `missing`
    pass

with patch("other.instance.missing"):  # E: Object of class `C` has no attribute `missing`
    pass
"#,
);

testcase!(
    test_nested_attributes_valid,
    TestEnv::one("other", "class C:\n    existing = 0\ninstance = C()"),
    r#"
from unittest.mock import patch

with patch("other.C.existing"):
    pass

with patch("other.instance.existing"):
    pass
"#,
);

testcase!(
    test_module_getattr,
    TestEnv::one("other", "def __getattr__(name: str) -> int: ..."),
    r#"
from unittest.mock import patch

with patch("other.dynamic"):
    pass
"#,
);

testcase!(
    test_keyword_checked,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import patch

with patch(target="other.foo"):  # E: No attribute `foo` in module `other`
    pass
"#,
);

testcase!(
    test_other_module_valid,
    TestEnv::one("other", "def foo() -> None: ..."),
    r#"
from unittest.mock import patch

with patch("other.foo"):
    pass
"#,
);

testcase!(
    test_patch_object_not_treated_as_patch,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import patch

with patch.object("other.missing", "attribute"):
    pass
"#,
);

testcase!(
    test_patch_multiple_not_treated_as_patch,
    TestEnv::one("other", ""),
    r#"
from unittest.mock import DEFAULT, patch

with patch.multiple("other.missing", attribute=DEFAULT):
    pass
"#,
);

// https://github.com/pyrefly-org/pyrefly/issues/3913
testcase!(
    bug = "Mock assertions do not check the target signature",
    test_assert_called_with_checks_target_signature,
    TestEnv::one("other", "def foo(x: int, *, y: str) -> None: ..."),
    r#"
from unittest.mock import patch

with patch("other.foo") as mock_foo:
    mock_foo.assert_called_with(1, y="ok")
    mock_foo.assert_called_once_with("bad", y="ok")  # BUG: This should report that x requires int, not str.
    mock_foo.assert_any_call(1, y=2)  # BUG: This should report that y requires str, not int.
"#,
);

// Calling a mock for `assert_type` must use its ordinary signature instead of the type checker's
// special handling for direct `assert_type` calls.
testcase!(
    test_patch_special_function_call_uses_target_signature,
    r#"
from unittest.mock import patch

with patch("typing.assert_type") as mock_assert_type:
    mock_assert_type("not an int", int)
"#,
);

// https://github.com/pyrefly-org/pyrefly/issues/3913
testcase!(
    bug = "Mock assertions do not check the target signature",
    test_patch_start_checks_target_signature,
    TestEnv::one("other", "def foo(x: int) -> None: ..."),
    r#"
from unittest.mock import patch

patcher = patch("other.foo")
mock_foo = patcher.start()
mock_foo.assert_called_with("bad")  # BUG: This should report that x requires int, not str.
patcher.stop()
"#,
);

// https://github.com/pyrefly-org/pyrefly/issues/3913
testcase!(
    bug = "Mock assertions do not check the target signature",
    test_async_patch_checks_await_assertion,
    TestEnv::one("other", "async def foo(x: int) -> None: ..."),
    r#"
from unittest.mock import patch

with patch("other.foo") as mock_foo:
    mock_foo.assert_awaited_with(1)
    mock_foo.assert_awaited_once_with("bad")  # BUG: This should report that x requires int, not str.
"#,
);

// https://github.com/pyrefly-org/pyrefly/issues/3913
testcase!(
    bug = "Mock assertions do not check the target signature",
    test_patch_bound_method_checks_bound_signature,
    TestEnv::one(
        "other",
        "class C:\n    def method(self, x: int) -> None: ...\ninstance = C()",
    ),
    r#"
from unittest.mock import patch

with patch("other.instance.method") as mock_method:
    mock_method.assert_called_once_with("bad")  # BUG: This should report that x requires int, not str.
"#,
);

testcase!(
    test_patch_new_callable_keeps_declared_result,
    TestEnv::one("other", "def foo(x: int) -> None: ..."),
    r#"
from unittest.mock import patch

class Replacement:
    marker: str

with patch("other.foo", new_callable=Replacement) as replacement:
    replacement.marker = "ok"
"#,
);

testcase!(
    test_with_patch_object_narrows_and_restores,
    r#"
from typing import assert_type
from unittest.mock import patch

class Queue:
    def get_task_key(self) -> str:
        return ""

q = Queue()
with patch.object(q, "get_task_key"):
    q.get_task_key.return_value = "existing-key"
    q.get_task_key.side_effect = RuntimeError("boom")
    q.get_task_key.assert_called_once()

# Restored after exiting `with`.
q.get_task_key.return_value = "outside"  # E: has no attribute `return_value`
assert_type(q.get_task_key(), str)
"#,
);

testcase!(
    test_with_patch_object_nested_target_and_new_value,
    r#"
from typing import assert_type
from unittest.mock import patch

class Queue:
    def get_task_key(self) -> str:
        return ""

class Proxy:
    def __init__(self) -> None:
        self.queue = Queue()

p = Proxy()
with patch.object(p.queue, "get_task_key"):
    p.queue.get_task_key.return_value = "existing-key"
p.queue.get_task_key.return_value = "outside"  # E: has no attribute `return_value`

q = Queue()
with patch.object(q, "get_task_key", new=1):
    assert_type(q.get_task_key, int)
    with patch.object(q, "get_task_key", new="hi"):
        assert_type(q.get_task_key, str)
    assert_type(q.get_task_key, int)
assert_type(q.get_task_key(), str)
"#,
);

testcase!(
    test_with_patch_object_multiple_items,
    r#"
from unittest.mock import patch

class Queue:
    def a(self) -> int:
        return 1
    def b(self) -> int:
        return 2

q = Queue()
with patch.object(q, "a"), patch.object(q, "b"):
    q.a.return_value = 10
    q.b.return_value = 20

q.a.return_value = 1  # E: has no attribute `return_value`
q.b.return_value = 2  # E: has no attribute `return_value`
"#,
);

testcase!(
    test_with_patch_string_module_and_imported_class,
    TestEnv::one(
        "other",
        "def foo() -> int:\n    return 1\nclass C:\n    def method(self) -> str:\n        return ''",
    ),
    r#"
import other
from other import C, foo
from typing import assert_type
from unittest.mock import patch

with patch("other.foo"):
    other.foo.return_value = 42
    # Patching `other.foo` does not rebind local `foo` imported via `from other import foo`.
    foo.return_value = 42  # E: has no attribute `return_value`

other.foo.return_value = 0  # E: has no attribute `return_value`
assert_type(other.foo(), int)

with patch("other.C.method"):
    other.C.method.return_value = "ok"
    C.method.return_value = "ok"

other.C.method.return_value = "outside"  # E: has no attribute `return_value`
C.method.return_value = "outside"  # E: has no attribute `return_value`
"#,
);

testcase!(
    test_with_patch_string_current_module,
    r#"
from typing import assert_type
from unittest.mock import patch

def helper() -> int:
    return 1

with patch("main.helper"):
    helper.return_value = 2

helper.return_value = 3  # E: has no attribute `return_value`
assert_type(helper(), int)
"#,
);

testcase!(
    test_patch_decorators_narrow_function_body,
    TestEnv::one("other", "def foo() -> int:\n    return 1"),
    r#"
import other
from unittest.mock import patch

class Queue:
    def get_task_key(self) -> str:
        return ""

@patch("other.foo")
@patch.object(Queue, "get_task_key")
def test_patched(mock_key, mock_foo) -> None:
    other.foo.return_value = 10
    Queue.get_task_key.return_value = "k"

# Outside the decorated function, neither is narrowed.
other.foo.return_value = 1  # E: has no attribute `return_value`
Queue.get_task_key.return_value = "k"  # E: has no attribute `return_value`

# A parameter shadowing the patched module name is not narrowed.
@patch("other.foo")
def test_shadowed(other: Queue) -> None:
    other.foo  # E: has no attribute `foo`
"#,
);

testcase!(
    test_non_patch_context_manager_does_not_narrow,
    r#"
from types import TracebackType

class CustomCtx:
    def __init__(self, target: object, attribute: str) -> None: ...
    def __enter__(self) -> None: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...

class Queue:
    def get_task_key(self) -> str:
        return ""

q = Queue()
with CustomCtx(q, "get_task_key"):
    q.get_task_key.return_value = "x"  # E: has no attribute `return_value`
"#,
);

testcase!(
    test_with_patch_root_reassignment_and_as_shadowing,
    r#"
from typing import assert_type
from unittest.mock import AsyncMock, MagicMock, patch

class Queue:
    def get_task_key(self) -> str:
        return ""

class Other:
    value: int = 1

q: Queue | Other = Queue()
with patch.object(q, "get_task_key"):
    q = Other()
assert_type(q, Other)

q2 = Queue()
with patch.object(q2, "get_task_key") as q2:
    assert_type(q2, MagicMock | AsyncMock)
assert_type(q2, MagicMock | AsyncMock)
"#,
);

testcase!(
    test_patch_class_keeps_type_annotations_valid,
    TestEnv::one("other", "class Client:\n    pass"),
    r#"
import other
from typing import assert_type
from unittest.mock import patch

class Client:
    pass

def test_with() -> None:
    with patch("main.Client"):
        c: Client = Client()
        assert_type(c, Client)
        Client.return_value = c

    with patch("other.Client"):
        oc: other.Client = other.Client()
        assert_type(oc, other.Client)
        other.Client.return_value = oc

@patch("main.Client")
def test_decorator(mock_client) -> None:
    c: Client = Client()
    assert_type(c, Client)
    Client.return_value = c
"#,
);

testcase!(
    test_with_patch_restored_after_loop_and_break,
    r#"
from typing import assert_type
from unittest.mock import patch

class Q:
    def run(self) -> int:
        return 1

def test_for_loop_inside_with() -> None:
    q = Q()
    with patch.object(q, "run", new=None):
        for _ in range(3):
            assert_type(q.run, None)
    assert_type(q.run(), int)

def test_while_break_inside_with(cond: bool) -> None:
    q = Q()
    with patch.object(q, "run", new=None):
        while True:
            assert_type(q.run, None)
            if cond:
                break
    assert_type(q.run(), int)

def test_unconditional_while_break_inside_with() -> None:
    q = Q()
    with patch.object(q, "run", new=None):
        while True:
            assert_type(q.run, None)
            break
    assert_type(q.run(), int)

def test_break_out_of_with_inside_while(cond: bool) -> None:
    q = Q()
    while True:
        with patch.object(q, "run", new=None):
            assert_type(q.run, None)
            if cond:
                break
        assert_type(q.run(), int)
    assert_type(q.run(), int)

def test_continue_out_of_with_inside_for() -> None:
    q = Q()
    for _ in range(3):
        with patch.object(q, "run", new=None):
            assert_type(q.run, None)
            continue
    assert_type(q.run(), int)
"#,
);

testcase!(
    test_patch_string_does_not_narrow_shadowed_local_or_closure,
    r#"
from typing import assert_type
from unittest.mock import patch

def helper() -> int:
    return 1

def test_param_shadow(helper: str) -> None:
    with patch("main.helper", new=1):
        assert_type(helper.upper(), str)

def test_enclosing_local_shadow() -> None:
    helper: str = "local"

    def inner_with() -> None:
        with patch("main.helper", new=1):
            assert_type(helper.upper(), str)

    @patch("main.helper", new=1)
    def inner_dec() -> None:
        assert_type(helper.upper(), str)
"#,
);

testcase!(
    test_patch_multiple_does_not_turn_target_into_any,
    TestEnv::one(
        "other",
        "class C:\n    def method(self) -> int:\n        return 1"
    ),
    r#"
import other
from unittest.mock import DEFAULT, patch

with patch.multiple("other.C", method=DEFAULT):
    other.C.nonexistent  # E: Class `C` has no class attribute `nonexistent`
"#,
);

testcase!(
    test_with_patch_does_not_leak_through_finally_or_except_or_unrelated_attr,
    r#"
from typing import assert_type
from unittest.mock import patch

class Q:
    other: int | None = None
    def run(self) -> int:
        return 1

def test_break_through_finally(c: bool) -> None:
    q = Q()
    while True:
        with patch.object(q, "run", new=None):
            try:
                if c:
                    break
            finally:
                assert_type(q.run, None)
    assert_type(q.run(), int)

def test_raise_caught_outside_with() -> None:
    q = Q()
    try:
        with patch.object(q, "run", new=None):
            assert_type(q.run, None)
            raise RuntimeError("boom")
    except RuntimeError:
        assert_type(q.run(), int)

def test_unrelated_attr_assign_inside_with(val: int) -> None:
    q = Q()
    with patch.object(q, "run", new=None):
        q.other = val
        assert_type(q.other, int)
        assert_type(q.run, None)
    assert_type(q.other, int)
    assert_type(q.run(), int)
"#,
);

testcase!(
    test_patch_class_with_multiple_definitions_keeps_annotations_valid,
    TestEnv::one("other", "class Client:\n    pass\nclass C:\n    pass"),
    r#"
import sys
from typing import assert_type
from unittest.mock import patch

if sys.argv:
    from other import Client
else:
    from other import C as Client

def test_with() -> None:
    with patch("main.Client"):
        c: Client = Client()
        assert_type(c, Client)
        Client.return_value = c

@patch("main.Client")
def test_decorator(mock_client) -> None:
    c: Client = Client()
    assert_type(c, Client)
    Client.return_value = c
"#,
);
