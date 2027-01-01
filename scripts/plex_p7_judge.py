"""Trusted child for plex_p7_sandbox. Only run as /fixture.py inside Bubblewrap.

Read bounded JSON, close the input and lock down the process before parsing any
candidate. There is no module execution, file import or test oracle in the child.
"""
import ast
import builtins
import ctypes
import errno
import json
import os
import sys
import types


def lock_down():
    """Default-deny Linux syscalls, including process/thread creation and exec."""
    lib = ctypes.CDLL("libseccomp.so.2")
    ptr = ctypes.c_void_p
    uint = ctypes.c_uint
    lib.seccomp_init.argtypes = [uint]
    lib.seccomp_init.restype = ptr
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes = [ptr, uint, ctypes.c_int, uint]
    lib.seccomp_load.argtypes = [ptr]
    lib.seccomp_release.argtypes = [ptr]
    deny = 0x00050000 | errno.EPERM  # SCMP_ACT_ERRNO
    allow = 0x7fff0000  # SCMP_ACT_ALLOW
    ctx = lib.seccomp_init(deny)
    if not ctx:
        raise RuntimeError("Cannot initialize syscall filter")
    try:
        # Single-threaded in-memory CPython plus the two output descriptors.
        for name in ("write", "close", "brk", "mmap", "mremap", "munmap", "madvise",
                     "futex", "rt_sigreturn", "rt_sigprocmask", "exit", "exit_group"):
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number < 0 or lib.seccomp_rule_add(ctx, allow, number, 0):
                raise RuntimeError("Cannot configure syscall filter")
        if lib.seccomp_load(ctx):
            raise RuntimeError("Cannot install syscall filter")
    finally:
        lib.seccomp_release(ctx)
    try:
        os.open("/fixture.py", os.O_RDONLY)
    except PermissionError as exc:
        if exc.errno == errno.EPERM:
            return
    raise RuntimeError("Syscall filter probe failed")


BUILTINS = {name: getattr(builtins, name) for name in (
    "abs", "all", "any", "bool", "chr", "dict", "divmod", "enumerate", "filter",
    "float", "int", "len", "list", "map", "max", "min", "next", "ord", "range",
    "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
)}
METHODS = frozenset("""
    append capitalize casefold copy count endswith extend find fromkeys get index
    isalnum isalpha isascii isdecimal isdigit islower isnumeric isspace isupper
    items join keys ljust lower lstrip partition pop removeprefix removesuffix
    replace reverse rfind rindex rjust rpartition rsplit rstrip sort split startswith
    strip upper values zfill add
""".split())
ALLOWED = (
    ast.arguments, ast.arg, ast.Assign, ast.AugAssign, ast.If, ast.Return, ast.Expr,
    ast.For, ast.While, ast.Break, ast.Continue, ast.Pass, ast.Name, ast.Load, ast.Store,
    ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Subscript, ast.Slice,
    ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp, ast.comprehension,
    ast.Call, ast.keyword, ast.IfExp, ast.Compare, ast.UnaryOp, ast.BinOp, ast.BoolOp,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.BitAnd, ast.BitOr,
    ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE,
    ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.JoinedStr, ast.FormattedValue,
)


class Unsupported(Exception):
    pass


def validate(tree):
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise Unsupported
    fn = tree.body[0]
    args = fn.args
    if (fn.decorator_list or fn.returns or getattr(fn, "type_params", None)
            or args.vararg or args.kwarg or args.kwonlyargs
            or not all(isinstance(d, ast.Constant) for d in args.defaults)):
        raise Unsupported
    methods = set()
    for i, node in enumerate(ast.walk(fn)):
        if i > 512:
            raise Unsupported
        if node is fn:
            continue
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in METHODS:
                methods.add(node.func)
            elif not (isinstance(node.func, ast.Name) and node.func.id in BUILTINS):
                raise Unsupported
        if isinstance(node, ast.Attribute) and node in methods:
            continue
        if not isinstance(node, ALLOWED):
            raise Unsupported
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise Unsupported
        if isinstance(node, ast.arg) and (node.annotation or node.arg.startswith("__")):
            raise Unsupported
        if isinstance(node, ast.keyword) and (not node.arg or node.arg.startswith("__")):
            raise Unsupported
        if isinstance(node, ast.comprehension) and node.is_async:
            raise Unsupported
    return fn


def plain(value, budget, depth=0):
    # Preserve exact return types across JSON. A tuple must not pass as a list.
    budget[0] -= 1
    if depth > 16 or budget[0] < 0:
        raise OverflowError
    if type(value) is list:
        return all(plain(v, budget, depth + 1) for v in value)
    if type(value) is dict:
        return all(type(k) is str and plain(v, budget, depth + 1) for k, v in value.items())
    return type(value) in (str, int, float, bool, type(None))


def judge(source, name, calls):
    try:
        tree = ast.parse(source)
        fn = validate(tree)
        if fn.name != name:
            return {"status": "wrong_name"}
        # Build the one validated function directly. No module-level statements,
        # decorators, evaluated defaults, annotations or ambient Python globals.
        module = compile(tree, "<validated function>", "exec", dont_inherit=True)
        code, = (obj for obj in module.co_consts if isinstance(obj, types.CodeType))
        function = types.FunctionType(code, {"__builtins__": BUILTINS},
                                      name, tuple(d.value for d in fn.args.defaults))
    except Unsupported:
        return {"status": "unsupported"}
    except (SyntaxError, ValueError, UnicodeError):
        return {"status": "syntax_error"}
    results = []
    for args in calls:
        before = json.dumps(args)
        value = function(*args)
        if before != json.dumps(args):
            return {"status": "mutated_input"}
        if not plain(value, [1024]):
            return {"status": "wrong_type"}
        results.append(value)
    return {"status": "returned", "values": results}


def main():
    if __file__ != "/fixture.py" or not sys.flags.isolated or not sys.flags.no_site:
        raise RuntimeError("Use the P7 sandbox launcher")
    with open("/calls.json", "rb") as f:
        raw = f.read(65537)
    if len(raw) > 65536:
        raise ValueError("Oversized request")
    lock_down()
    os.write(2, b"plex-isolated-v1\n")
    try:
        reply = json.dumps(judge(*json.loads(raw)), allow_nan=False).encode("ascii")
    except (MemoryError, OverflowError, RecursionError):
        reply = b'{"status":"resource_limit"}'
    except Exception:
        reply = b'{"status":"runtime_error"}'
    os.write(1, reply)


if __name__ == "__main__":
    main()
