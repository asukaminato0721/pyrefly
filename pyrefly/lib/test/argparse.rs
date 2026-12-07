/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use crate::state::lsp::ImportFormat;
use crate::state::require::Require;
use crate::test::util::extract_cursors_for_test;
use crate::test::util::mk_multi_file_state;
use crate::testcase;

testcase!(
    test_argparse_basic_fields_and_missing_attr,
    r#"
import argparse
from pathlib import Path
from typing import assert_type

parser = argparse.ArgumentParser()
parser.add_argument("input")
parser.add_argument("-n", "--count", type=int, default=0)
parser.add_argument("--output-dir", type=Path)
parser.add_argument("--required-port", type=int, required=True)
parser.add_argument("-x", dest="custom", type=float, default=1.5)
parser.add_argument("--dest-none", dest=None, default="ok")
action = parser.add_argument("--str-default-int", type=int, default="8080")
args = parser.parse_args()

assert_type(action, argparse.Action)
assert_type(args.input, str)
assert_type(args.count, int)
assert_type(args.output_dir, Path | None)
assert_type(args.required_port, int)
assert_type(args.custom, float)
assert_type(args.dest_none, str)
assert_type(args.str_default_int, int)
assert_type(getattr(args, "count"), int)

args.missing  # E: Object of class `Namespace` has no attribute `missing`
args.typo = 1  # E: Object of class `Namespace` has no attribute `typo`
args.count = 42
args.count = "bad"  # E: `Literal['bad']` is not assignable to attribute `count` with type `int`
"#,
);

testcase!(
    test_argparse_actions,
    r#"
import argparse
from typing import Any, assert_type

class CustomAction(argparse.Action):
    pass

parser = argparse.ArgumentParser()
parser.add_argument("--verbose", action="store_true")
parser.add_argument("--no-cache", action="store_false")
parser.add_argument("--const-val", action="store_const", const=42)
parser.add_argument("--const-req", action="store_const", const="yes", default="no")
parser.add_argument("-v", action="count")
parser.add_argument("-q", action="count", default=0)
parser.add_argument("--tag", action="append", type=str)
parser.add_argument("--num", action="append", type=int, default=[])
parser.add_argument("--pair", action="append", nargs=2, type=int, default=[])
parser.add_argument("--items", action="extend", nargs="+", type=int, default=[])
parser.add_argument("--flag-const", action="append_const", const=1, default=[])
parser.add_argument("--color", action=argparse.BooleanOptionalAction)
parser.add_argument("--color-default", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--ver", action="version", version="1.0")
parser.add_argument("--custom", action=CustomAction)
args = parser.parse_args()

assert_type(args.verbose, bool)
assert_type(args.no_cache, bool)
assert_type(args.const_val, int | None)
assert_type(args.const_req, str)
assert_type(args.v, int | None)
assert_type(args.q, int)
assert_type(args.tag, list[str] | None)
assert_type(args.num, list[int])
assert_type(args.pair, list[list[int]])
assert_type(args.items, list[int])
assert_type(args.flag_const, list[int])
assert_type(args.color, bool | None)
assert_type(args.color_default, bool)
assert_type(args.custom, Any)
args.ver  # E: Object of class `Namespace` has no attribute `ver`
"#,
);

testcase!(
    test_argparse_nargs_and_suppress,
    r#"
import argparse
from typing import Any, assert_type

def f(dynamic_nargs: int | str) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pos_star", nargs="*")
    parser.add_argument("pos_plus", nargs="+", type=int)
    parser.add_argument("pos_opt", nargs="?")
    parser.add_argument("--opt-q", nargs="?", const="c", default="d")
    parser.add_argument("--opt-star", nargs="*", type=int)
    parser.add_argument("--opt-star-def", nargs="*", type=int, default=[])
    parser.add_argument("--opt-one", nargs=1, type=int, required=True)
    parser.add_argument("--dyn", nargs=dynamic_nargs)
    parser.add_argument("--hidden", dest=argparse.SUPPRESS)
    parser.add_argument("--suppressed-default", type=int, default=argparse.SUPPRESS)
    args = parser.parse_args()

    assert_type(args.pos_star, list[str])
    assert_type(args.pos_plus, list[int])
    assert_type(args.pos_opt, str | None)
    assert_type(args.opt_q, str)
    assert_type(args.opt_star, list[int] | None)
    assert_type(args.opt_star_def, list[int])
    assert_type(args.opt_one, list[int])
    assert_type(args.dyn, Any | None)
    assert_type(args.suppressed_default, int)
    args.hidden  # E: Object of class `Namespace` has no attribute `hidden`
"#,
);

testcase!(
    test_argparse_parse_variants_and_custom_namespace,
    r#"
import argparse
from typing import assert_type

class CustomNS(argparse.Namespace):
    extra: int

parser = argparse.ArgumentParser()
parser.add_argument("--count", type=int, default=0)

ns1 = parser.parse_args()
assert_type(ns1.count, int)
ns1.nope  # E: Object of class `Namespace` has no attribute `nope`

ns2, rest2 = parser.parse_known_args()
assert_type(ns2.count, int)
assert_type(rest2, list[str])
ns2.nope  # E: Object of class `Namespace` has no attribute `nope`

ns3 = parser.parse_intermixed_args()
assert_type(ns3.count, int)
ns3.nope  # E: Object of class `Namespace` has no attribute `nope`

ns4, rest4 = parser.parse_known_intermixed_args()
assert_type(ns4.count, int)
assert_type(rest4, list[str])
ns4.nope  # E: Object of class `Namespace` has no attribute `nope`

custom = parser.parse_args(namespace=CustomNS())
assert_type(custom, CustomNS)
assert_type(custom.extra, int)

# Passing an existing Namespace preserves dynamic attributes without false positives.
existing = argparse.Namespace(preexisting=123)
ns5 = parser.parse_args(namespace=existing)
ns5.preexisting
"#,
);

testcase!(
    test_argparse_set_defaults_and_shared_dest,
    r#"
import argparse
from typing import assert_type

def handler(x: int) -> str:
    return str(x)

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int)
parser.add_argument("--fast", dest="mode", action="store_const", const="fast", default="normal")
parser.add_argument("--slow", dest="mode", action="store_const", const="slow")
parser.set_defaults(port=8080, func=handler)
args = parser.parse_args()

assert_type(args.port, int)
assert_type(args.mode, str)
assert_type(args.func(1), str)
args.missing  # E: Object of class `Namespace` has no attribute `missing`
"#,
);

testcase!(
    test_argparse_helper_functions,
    r#"
import argparse
from typing import Any, assert_type

def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8080)
    return p

def get_args():
    p = make_parser()
    return p.parse_args()

def add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--verbose", action="store_true")

# Factory helper preserves full schema and field checking.
args1 = get_args()
assert_type(args1.host, str)
assert_type(args1.port, int)
args1.typo  # E: Object of class `Namespace` has no attribute `typo`

# Passing parser to a mutator helper degrades to partial: known fields stay typed,
# and helper-added fields do not produce false positives.
parser2 = argparse.ArgumentParser()
parser2.add_argument("--name", required=True)
add_common(parser2)
args2 = parser2.parse_args()
assert_type(args2.name, str)
assert_type(args2.verbose, Any)

# Adding arguments to an annotated parser parameter still tracks newly added fields.
def extend_and_parse(p: argparse.ArgumentParser) -> None:
    p.add_argument("--extra", type=int, default=1)
    ns = p.parse_args()
    assert_type(ns.extra, int)
    assert_type(ns.unknown_from_caller, Any)
"#,
);

testcase!(
    test_argparse_subparsers_and_groups_partial,
    r#"
import argparse
from typing import Any, assert_type

parser = argparse.ArgumentParser()
parser.add_argument("--global-flag", action="store_true")
subparsers = parser.add_subparsers(dest="command", required=True)
sub = subparsers.add_parser("run")
sub.add_argument("--target", type=str)
args = parser.parse_args()
assert_type(args.global_flag, bool)
assert_type(args.command, str)
assert_type(args.target, Any)

parser2 = argparse.ArgumentParser()
parser2.add_argument("--a", type=int, default=1)
group = parser2.add_argument_group("g")
group.add_argument("--b", type=str)
args2 = parser2.parse_args()
assert_type(args2.a, int)
assert_type(args2.b, Any)

parser3 = argparse.ArgumentParser()
parser3.add_argument("--a", type=int, default=1)
mx = parser3.add_mutually_exclusive_group()
mx.add_argument("--x", action="store_true")
args3 = parser3.parse_args()
assert_type(args3.a, int)
assert_type(args3.x, Any)
"#,
);

testcase!(
    test_argparse_parents_and_constructor_options,
    r#"
import argparse
from typing import Any, assert_type

parent = argparse.ArgumentParser(add_help=False)
parent.add_argument("--verbose", action="store_true")

child = argparse.ArgumentParser(parents=[parent])
child.add_argument("--count", type=int, default=1)
args = child.parse_args()
assert_type(args.verbose, bool)
assert_type(args.count, int)
args.typo  # E: Object of class `Namespace` has no attribute `typo`

def with_opaque_parent(opaque: argparse.ArgumentParser) -> None:
    p = argparse.ArgumentParser(parents=[opaque])
    p.add_argument("--count", type=int, default=1)
    ns = p.parse_args()
    assert_type(ns.count, int)
    assert_type(ns.from_parent, Any)

plus_parser = argparse.ArgumentParser(prefix_chars="+", argument_default=argparse.SUPPRESS)
plus_parser.add_argument("++flag", type=int)
plus_args = plus_parser.parse_args()
assert_type(plus_args.flag, int)
plus_args.other  # E: Object of class `Namespace` has no attribute `other`
"#,
);

testcase!(
    test_argparse_control_flow_and_dynamic_flags,
    r#"
import argparse
from typing import Any, assert_type

def conditional(flag: bool) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", type=int, default=0)
    if flag:
        parser.add_argument("--b", type=int, default=1)
    else:
        parser.add_argument("--b", type=str, default="x")
    if flag:
        parser.add_argument("--only-true", action="store_true")
    args = parser.parse_args()
    assert_type(args.a, int)
    assert_type(args.b, int | str)
    args.only_true  # E: Object of class `Namespace` has no attribute `only_true`

def dynamic_flag(flag_name: str) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--known", type=int, default=0)
    parser.add_argument(flag_name)
    args = parser.parse_args()
    assert_type(args.known, int)
    assert_type(args.anything, Any)
"#,
);

testcase!(
    test_argparse_protocol_namespace_compat_and_subclass,
    r#"
import argparse
from typing import Protocol, assert_type

class HasCount(Protocol):
    count: int

class BadProto(Protocol):
    count: str

def take_ns(ns: argparse.Namespace) -> None:
    pass

def take_proto(ns: HasCount) -> None:
    pass

def take_bad_proto(ns: BadProto) -> None:
    pass

parser = argparse.ArgumentParser()
parser.add_argument("--count", type=int, default=0)
parser.add_argument("--opt", type=str)
args = parser.parse_args()

take_ns(args)
take_proto(args)
take_bad_proto(args)  # E: Argument `Namespace[count: int, opt: str | None]` is not assignable to parameter `ns` with type `BadProto`
assert_type("count" in args, bool)
assert_type(args == argparse.Namespace(), bool)
if args.opt is None:
    args.opt = "fallback"
assert_type(args.opt, str)

# Subclasses of ArgumentParser may add arguments in __init__, so leave them unchecked.
class MyParser(argparse.ArgumentParser):
    def __init__(self) -> None:
        super().__init__()
        self.add_argument("--hidden", type=int, default=0)

sub_args = MyParser().parse_args()
sub_args.hidden
"#,
);

#[test]
fn test_argparse_namespace_completion() {
    let code = r#"
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--count", type=int, default=0)
parser.add_argument("--verbose", action="store_true")
args = parser.parse_args()
args.
#    ^
"#;
    let (handles, state) = mk_multi_file_state(&[("main", code)], Require::Exports, false);
    let handle = handles.get("main").unwrap();
    let positions = extract_cursors_for_test(code);
    let txn = state.transaction();
    let completions = txn.completion(handle, positions[0], ImportFormat::Absolute, true, None);
    let labels: Vec<&str> = completions.iter().map(|c| c.label.as_str()).collect();
    assert!(
        labels.contains(&"count"),
        "expected `count` in completions: {labels:?}"
    );
    assert!(
        labels.contains(&"verbose"),
        "expected `verbose` in completions: {labels:?}"
    );
}
