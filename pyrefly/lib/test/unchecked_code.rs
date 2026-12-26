/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! Unchecked code reports none of the errors that depend on it running. It is labeled unreachable
//! when no configuration runs it and inactive when a test of the environment rules it out under the
//! configuration being checked; the operands after one that decides a boolean operation have no
//! label. See `BindingsBuilder::record_unchecked`.

use pyrefly_python::sys_info::PythonVersion;

use crate::test::util::TestEnv;
use crate::testcase;

testcase!(
    test_no_errors_after_return,
    r#"
def f() -> None:
    return
    x: int = "foo"  # E: This code is unreachable
    undefined_name
    import nonexistent_module
"#,
);

// The code after a call that never returns is labeled, but its errors are reported, because the values
// that it assigns still reach checked code.
testcase!(
    bug = "Code after a call that never returns gives `x` a value and looks like it ends the function",
    test_code_after_noreturn_call_is_checked,
    r#"
from typing import Literal, NoReturn, assert_type

def stop() -> NoReturn:
    raise ValueError()

def f(c: bool) -> None:
    x = "foo"
    if c:
        stop()
        x = 1  # E: This code is unreachable
        undefined_name  # E: Could not find name `undefined_name`
    assert_type(x, Literal["foo", 1])

def g() -> int:  # E: missing an explicit `return`
    stop()
    x = 1  # E: This code is unreachable
"#,
);

testcase!(
    test_syntax_errors_in_unchecked_code_are_kept,
    r#"
def f() -> None:
    return
    await f()  # E: This code is unreachable  # E: `await` can only be used inside an async function
"#,
);

// The operands after one that always decides a boolean operation never run. Like other
// checkers, Pyrefly does not report them.
testcase!(
    test_no_errors_in_operands_after_deciding_operand,
    r#"
import sys
from typing import reveal_type

def foo() -> int: ...

if False and foo(undefined_name):
    pass  # E: This code is unreachable
x = True or foo(1) or undefined_name or (y := foo(2))
if sys.platform == "win32" and foo(undefined_name):
    pass
y = foo() or foo(1)  # E: Expected 0 positional arguments
reveal_type(x)  # E: revealed type: Literal[True]
"#,
);

testcase!(
    test_unchecked_code_at_end_of_function,
    r#"
def f() -> int:
    return 1
    x = 1  # E: This code is unreachable
"#,
);

// The errors that do not depend on the code running are reported in unchecked code too: those that
// CPython reports at compile time, wherever the code is, and those about the unchecked code itself.
testcase!(
    test_compile_time_errors_in_unchecked_code,
    r#"
def global_in_dead_suite() -> None:
    x = 1
    if False:
        global x  # E: This code is unreachable  # E: `x` was assigned in the current scope before the global declaration

def global_in_dead_loop() -> None:
    x = 1
    while False:
        global x  # E: This code is unreachable  # E: `x` was assigned in the current scope before the global declaration

def global_after_return() -> None:
    x = 1
    return
    global x  # E: This code is unreachable  # E: `x` was assigned in the current scope before the global declaration

def outer() -> None:
    def inner() -> None:
        if False:
            nonlocal missing  # E: This code is unreachable  # E: Could not find name `missing`

# CPython needs no binding for a `global` declaration, so its absence depends on the code running.
def global_without_binding() -> None:
    return
    global missing_global  # E: This code is unreachable
"#,
);

testcase!(
    test_compile_time_syntax_errors_in_unchecked_code,
    TestEnv::new_with_version(PythonVersion::new(3, 14, 0)),
    r#"
def foo() -> None:
    try:
        pass
    finally:
        return  # E: `return` in a `finally` block will silence exceptions
        return  # E: This code is unreachable  # E: `return` in a `finally` block will silence exceptions
"#,
);
