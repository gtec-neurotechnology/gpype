from __future__ import annotations

import ast
import math
import re
from functools import reduce
from typing import Optional

import numpy as np

from ...common.constants import Constants
from ..core.i_port import IPort
from ..core.io_node import IONode

#: Default input port identifier
PORT_IN = Constants.Defaults.PORT_IN
#: Default output port identifier
PORT_OUT = Constants.Defaults.PORT_OUT

#: The alias substituted for the ``in`` keyword, which is not a legal
#: Python identifier. Permitted by name because the gate otherwise
#: rejects dunders, and this one is ours.
_IN_ALIAS = "__in_alias__"

#: AST nodes an arithmetic expression may contain. An allow-list rather
#: than a deny-list: a deny-list has to be revisited every time Python
#: grows syntax, and the one that is forgotten is the one that gets used.
_ALLOWED_NODES = (
    ast.Expression,
    ast.Load,
    ast.Name,
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Compare,
    ast.BoolOp,
    # Operators
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.FloorDiv,
    ast.MatMult,
    ast.UAdd,
    ast.USub,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)


def _weak(value):
    """A NumPy scalar as a Python number, an array as it is.

    A NumPy scalar decides the type of what it meets: a float32 input
    times ``np.float64(2)`` is float64. A Python number leaves the type
    to the input, as a literal in the expression does.
    """
    if np.ndim(value) == 0:
        return np.asarray(value).item()
    return value


def _log(x, base=None):
    """``log(x)``, or ``log(x, base)``: the logarithm to that base."""
    if base is None:
        return np.log(x)
    return np.true_divide(np.log(x), _weak(np.log(base)))


def _root(x, n):
    """The real ``n``-th root: negative for a negative ``x`` and odd ``n``.

    NaN for a negative ``x`` and any other ``n``, as ``x**(1/n)`` is.
    """
    magnitude = np.power(np.abs(x), _weak(np.true_divide(1.0, n)))
    odd = np.equal(np.mod(n, 2.0), 1.0)
    negative = np.where(odd, np.negative(magnitude), np.nan)
    return np.where(np.greater_equal(x, 0.0), magnitude, negative)


def _sinc(x):
    """``sin(x)/x``, and 1 at 0; NumPy's ``sinc`` is of ``pi*x``."""
    return np.sinc(np.true_divide(x, np.pi))


def _heaviside(x, at_zero=0.5):
    """0 below zero, 1 above, and ``at_zero`` at it."""
    return np.heaviside(x, at_zero)


def _minimum(*values):
    """The element-wise minimum of any number of values."""
    return reduce(np.minimum, values)


def _maximum(*values):
    """The element-wise maximum of any number of values."""
    return reduce(np.maximum, values)


def _truth(holds, operands):
    """1.0 where ``holds``, 0.0 elsewhere, in the operands' float type.

    NumPy's booleans would not do as numbers: ``True + True`` is True,
    and ``-True`` raises.
    """
    kinds = {
        operand.dtype
        for operand in operands
        if isinstance(operand, (np.ndarray, np.generic))
    }
    return np.asarray(holds).astype(np.result_type(*kinds, 0.0))


def _all_of(*values):
    """``a and b and ...``, element-wise: 1.0 where every one holds."""
    return _truth(reduce(np.logical_and, values), values)


def _any_of(*values):
    """``a or b or ...``, element-wise: 1.0 where any one holds."""
    return _truth(reduce(np.logical_or, values), values)


def _chained(comparisons: list):
    """``a < b <= c``, element-wise: 1.0 where every comparison holds."""

    def compare(*operands):
        holds = reduce(
            np.logical_and,
            (
                comparison(left, right)
                for comparison, left, right in zip(
                    comparisons, operands, operands[1:]
                )
            ),
        )
        return _truth(holds, operands)

    return compare


#: Functions an expression may call, with the NumPy function computing
#: each and the fewest and most arguments it takes (None: any number).
#: Element-wise maths only; anything else is refused. The names are
#: SymPy's, which expressions were written in before D-NODE-85, and so
#: are the meanings, except that ``cbrt`` and ``root`` are real roots.
_FUNCTIONS = {
    "sin": (np.sin, 1, 1),
    "cos": (np.cos, 1, 1),
    "tan": (np.tan, 1, 1),
    "asin": (np.arcsin, 1, 1),
    "acos": (np.arccos, 1, 1),
    "atan": (np.arctan, 1, 1),
    "atan2": (np.arctan2, 2, 2),
    "sinh": (np.sinh, 1, 1),
    "cosh": (np.cosh, 1, 1),
    "tanh": (np.tanh, 1, 1),
    "asinh": (np.arcsinh, 1, 1),
    "acosh": (np.arccosh, 1, 1),
    "atanh": (np.arctanh, 1, 1),
    "exp": (np.exp, 1, 1),
    "log": (_log, 1, 2),
    "log10": (np.log10, 1, 1),
    "log2": (np.log2, 1, 1),
    "sqrt": (np.sqrt, 1, 1),
    "cbrt": (np.cbrt, 1, 1),
    "root": (_root, 2, 2),
    "Abs": (np.abs, 1, 1),
    "abs": (np.abs, 1, 1),
    "sign": (np.sign, 1, 1),
    "floor": (np.floor, 1, 1),
    "ceiling": (np.ceil, 1, 1),
    "Min": (_minimum, 1, None),
    "Max": (_maximum, 1, None),
    "clip": (np.clip, 3, 3),
    "hypot": (np.hypot, 2, 2),
    "sinc": (_sinc, 1, 1),
    "Heaviside": (_heaviside, 1, 2),
    "Mod": (np.mod, 2, 2),
    "matmul": (np.matmul, 2, 2),
}

#: The names an expression may call.
_ALLOWED_CALLS = frozenset(_FUNCTIONS)

#: What each operator computes. A comparison, ``and`` and ``or`` give 1.0
#: where they hold and 0.0 elsewhere, element-wise (:func:`_truth`).
_OPERATORS = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.true_divide,
    ast.Pow: np.power,
    ast.Mod: np.mod,
    ast.FloorDiv: np.floor_divide,
    ast.MatMult: np.matmul,
    ast.UAdd: np.positive,
    ast.USub: np.negative,
    ast.Eq: np.equal,
    ast.NotEq: np.not_equal,
    ast.Lt: np.less,
    ast.LtE: np.less_equal,
    ast.Gt: np.greater,
    ast.GtE: np.greater_equal,
    ast.And: _all_of,
    ast.Or: _any_of,
}

#: The longest expression accepted, in characters. A plot or an equation
#: is one line; this refuses only text built to exhaust the parser.
_MAX_LENGTH = 4096

#: Names that stand for numbers rather than inputs, and their values.
_CONSTANTS = {"pi": math.pi, "E": math.e}


def _reject_unsafe(expression: str, original: str) -> ast.Expression:
    """Refuse an expression that is not plain arithmetic, and parse it.

    An expression used to be handed to SymPy's ``parse_expr``, which is
    ``eval``: attribute access on a literal reached ``tuple`` and from
    there arbitrary code, ``__import__('os')`` resolved, and SymPy
    computed with the numbers it found, so ``x + 9**9**9`` never
    finished. Since D-NODE-85 nothing reaches ``eval`` or SymPy:
    :func:`_compile_arithmetic` turns the tree this returns into NumPy
    calls, and knows only what this check allows. The check stays the
    definition of an expression, and gives each refusal its message:
    names, real numbers, operators, comparisons, and calls of
    ``_ALLOWED_CALLS``, in at most ``_MAX_LENGTH`` characters.

    Args:
        expression: The expression to check, after the ``in``
            substitution, so it parses as Python.
        original: What the author wrote, for the error message.

    Returns:
        The syntax tree of ``expression``.

    Raises:
        ValueError: If the expression contains anything but arithmetic.
    """
    if len(original) > _MAX_LENGTH:
        raise ValueError(
            f"expression {original[:40]!r}... is longer than "
            f"{_MAX_LENGTH} characters, which is refused."
        )
    try:
        return _check(expression, original)
    # Python's parser gives up on deep nesting with either, depending on
    # its version and on brackets.
    except (RecursionError, MemoryError) as e:
        raise ValueError(
            f"expression {original[:40]!r}... is nested too deeply, "
            f"which is refused."
        ) from e


def _check(expression: str, original: str) -> ast.Expression:
    """The checks of :func:`_reject_unsafe`; parsing may recurse deeply."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ValueError(
            f"expression {original!r} is not valid syntax: {e.msg}"
        ) from e

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(
                f"expression {original!r} contains "
                f"{type(node).__name__}, which is not arithmetic. An "
                f"expression may use names, numbers, operators and "
                f"function calls -- attribute access, indexing, "
                f"lambdas and comprehensions are refused because they "
                f"reach Python itself rather than the maths."
            )

        # A string has no meaning in a numeric expression, and it is what
        # every reachable escape needs as its payload.
        if isinstance(node, ast.Constant) and (
            isinstance(node.value, bool)
            or not isinstance(node.value, (int, float))
        ):
            raise ValueError(
                f"expression {original!r} contains a "
                f"{type(node.value).__name__} literal. Only real numbers "
                f"are allowed."
            )

        # Dunders are how the interpreter is addressed: __import__,
        # __builtins__, __class__. None of them is arithmetic.
        if isinstance(node, ast.Name):
            name = node.id
            if name != _IN_ALIAS and name.startswith("__"):
                raise ValueError(
                    f"expression {original!r} refers to {name!r}. Names "
                    f"beginning with '__' address the interpreter, not "
                    f"the maths, and are refused."
                )

        # sin(a) is a call to a name. ().__class__() would be a call to
        # something else, and there is no arithmetic reason for one.
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
            raise ValueError(
                f"expression {original!r} calls something other than a "
                f"named function, which is refused."
            )
        if isinstance(node, ast.Call) and node.func.id not in _ALLOWED_CALLS:
            raise ValueError(
                f"expression {original!r} calls {node.func.id!r}, which "
                f"is not one of the element-wise maths functions an "
                f"expression may use: "
                f"{', '.join(sorted(_ALLOWED_CALLS))}."
            )
    return tree


#: The kinds of step a compiled expression takes.
_NUMBER, _INPUT, _APPLY = range(3)


class _Arithmetic:
    """A checked expression, compiled to a sequence of NumPy calls.

    Called with the inputs, in the order of the names
    :func:`_compile_arithmetic` returned with it, it computes the
    expression. The steps run on a stack rather than by recursion, so
    a sum of hundreds of channels runs as a short one does.
    """

    __slots__ = ("_steps",)

    def __init__(self, steps: list):
        self._steps = tuple(steps)

    def __call__(self, *inputs):
        stack = []
        for kind, item, count in self._steps:
            if kind == _NUMBER:
                stack.append(item)
            elif kind == _INPUT:
                stack.append(inputs[item])
            else:
                start = len(stack) - count
                arguments = stack[start:]
                del stack[start:]
                stack.append(item(*arguments))
        return stack[0]


def _operands(node: ast.AST) -> list:
    """The nodes whose values an operation takes, in order."""
    if isinstance(node, ast.BinOp):
        return [node.left, node.right]
    if isinstance(node, ast.UnaryOp):
        return [node.operand]
    if isinstance(node, ast.Call):
        return list(node.args)
    if isinstance(node, ast.Compare):
        return [node.left, *node.comparators]
    if isinstance(node, ast.BoolOp):
        return list(node.values)
    return []


def _operation(node: ast.AST, original: str) -> tuple:
    """What an operation computes, and how many operands it takes."""
    if isinstance(node, ast.Call):
        name = node.func.id
        function, fewest, most = _FUNCTIONS[name]
        count = len(node.args)
        if count < fewest or (most is not None and count > most):
            if most is None:
                takes = f"at least {fewest}"
            elif most == fewest:
                takes = f"{fewest}"
            else:
                takes = f"{fewest} or {most}"
            raise ValueError(
                f"expression {original!r} calls {name} with {count} "
                f"argument(s); it takes {takes}."
            )
        return function, count
    if isinstance(node, ast.Compare):
        comparisons = [_OPERATORS[type(op)] for op in node.ops]
        return _chained(comparisons), len(comparisons) + 1
    return _OPERATORS[type(node.op)], len(_operands(node))


def _fold(function, numbers: list, original: str):
    """Compute an operation on numbers alone, once, in float64.

    Floats overflow to inf rather than grow, so no number an expression
    holds can take long. The result is a Python number, see
    :func:`_weak`.
    """
    with np.errstate(all="ignore"):
        try:
            value = np.asarray(function(*numbers), dtype=np.float64)
        except (ArithmeticError, TypeError, ValueError) as e:
            raise ValueError(
                f"expression {original!r} holds a part made of numbers "
                f"alone that cannot be computed: {e}"
            ) from e
    return _weak(value)


def _compile_arithmetic(expression: str) -> tuple:
    """Check an expression and compile it for NumPy (D-NODE-85).

    The one way an ``Equation`` expression or a ``TriggerScope`` plot is
    read. Nothing reaches ``eval`` or SymPy: the checked syntax tree
    becomes a sequence of NumPy calls. Numbers are floats, and every name
    but ``pi`` and ``E`` is an input, ``in`` included. A part made of
    numbers alone is computed once, here; NumPy computes the rest each
    time the expression runs.

    Args:
        expression: What the author wrote.

    Returns:
        ``(function, names)``: the compiled expression, and its inputs,
        sorted by name, in the order the function takes them.

    Raises:
        ValueError: If the expression is refused by :func:`_reject_unsafe`,
            uses a name both as a function and as a value, calls a
            function with the wrong number of arguments, holds an integer
            no float can, or holds a part made of numbers alone that
            NumPy cannot compute.
    """
    # "in" is a Python keyword, so it cannot survive the parser as itself.
    replaced = re.sub(r"\bin\b", _IN_ALIAS, expression)
    tree = _reject_unsafe(replaced, expression)

    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    functions = {node.func.id for node in calls}
    called = {id(node.func) for node in calls}
    values = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and id(node) not in called
    }
    if values & functions:
        raise ValueError(
            f"expression {expression!r} uses "
            f"{', '.join(sorted(values & functions))} both as a function "
            f"and as a value, which is refused."
        )

    def port(name: str) -> str:
        return PORT_IN if name == _IN_ALIAS else name

    names = sorted({port(name) for name in values if name not in _CONSTANTS})
    position = {name: i for i, name in enumerate(names)}

    steps: list = []
    # One entry per value the steps so far leave: the step its own steps
    # begin at, and its number if it is made of numbers alone.
    produced: list = []
    variable = object()

    def number(value: float) -> None:
        produced.append((len(steps), value))
        steps.append((_NUMBER, value, 0))

    # Post-order, without recursion: a node is visited once before its
    # operands and once after them.
    pending = [(tree.body, False)]
    while pending:
        node, ready = pending.pop()
        if not ready:
            pending.append((node, True))
            children = reversed(_operands(node))
            pending.extend((child, False) for child in children)
        elif isinstance(node, ast.Constant):
            try:
                number(float(node.value))
            except OverflowError as e:
                raise ValueError(
                    f"expression {expression!r} contains a number too "
                    f"large for a float."
                ) from e
        elif isinstance(node, ast.Name) and node.id in _CONSTANTS:
            number(_CONSTANTS[node.id])
        elif isinstance(node, ast.Name):
            produced.append((len(steps), variable))
            steps.append((_INPUT, position[port(node.id)], 0))
        else:
            function, count = _operation(node, expression)
            split = len(produced) - count
            operands = produced[split:]
            del produced[split:]
            start = operands[0][0]
            if all(value is not variable for _, value in operands):
                value = _fold(function, [v for _, v in operands], expression)
                del steps[start:]
                produced.append((start, value))
                steps.append((_NUMBER, value, 0))
            else:
                produced.append((start, variable))
                steps.append((_APPLY, function, count))
    return _Arithmetic(steps), names


class Equation(IONode):
    """Mathematical expression evaluation node for data transformation.

    Applies an arithmetic expression to its inputs, computed with NumPy in
    floating point. Every name in the expression but ``pi`` and ``E`` is
    an input port, ``in`` included.

    The output records no unit unless ``unit`` names one: an expression
    can square, divide or mix its inputs, and nothing here can tell which.
    """

    #: The input ports are the free variables of the expression, so
    #: there is no port list to declare: ``a+b`` has two inputs and
    #: ``eeg1*2 - eeg2`` has two differently named ones. Naming the
    #: parameter that decides them is the whole truth. Publishing one
    #: expression's answer as the class's port set -- which is what
    #: building an instance to find out did -- is correct for exactly
    #: one expression out of infinitely many.
    INPUT_PORTS_FROM = "expression"

    class Configuration(IONode.Configuration):
        """Configuration class for Equation parameters."""

        class Keys(IONode.Configuration.Keys):
            """Configuration key constants for the Equation."""

            #: Configuration key for mathematical expression string
            EXPRESSION = "expression"

        class OptionalKeys(IONode.Configuration.OptionalKeys):
            """Optional configuration keys."""

            #: Physical unit of every output channel
            UNIT = "unit"

    def __init__(self, expression: str, unit: Optional[str] = None, **kwargs):
        """Initialize Equation node with mathematical expression.

        Checks the expression, creates an input port for each name in it,
        and compiles it to NumPy calls.

        Args:
            expression: Arithmetic over the inputs, computed in floating
                point: names, real numbers, operators and element-wise
                maths functions such as ``sin``, ``log10`` or ``clip``.
                Every name but ``pi`` and ``E`` becomes an input port. A
                comparison is 1.0 where it holds and 0.0 elsewhere.
            unit: Physical unit of every output channel, e.g. ``"uV"``.
                None records no unit.
            **kwargs: Additional configuration parameters for IONode.

        Raises:
            ValueError: If expression is None or empty, is not
                arithmetic of that kind, or unit is not a non-empty string.
        """
        # Validate that expression is provided
        if expression is None:
            raise ValueError("Expression must be specified.")
        if unit is not None:
            if not isinstance(unit, str) or not unit:
                raise ValueError(
                    f"unit must be a non-empty string, got {unit!r}."
                )
            kwargs.setdefault(self.Configuration.OptionalKeys.UNIT, unit)

        # Checked and compiled to NumPy calls: nothing reaches eval or
        # SymPy, and a part made of numbers alone is computed once, in
        # floats (D-NODE-85).
        func, port_names = _compile_arithmetic(expression)

        #: The expression, as a function of the inputs in port order
        self._func = func

        #: Ordered list of input port names from expression variables
        self._port_names = port_names

        # Create input ports for each variable in the expression
        input_ports = [
            IPort.Configuration(
                name=name,
                type=np.ndarray.__name__,
                timing=Constants.Timing.INHERITED,
            )
            for name in self._port_names
        ]
        input_ports = kwargs.pop(
            Equation.Configuration.Keys.INPUT_PORTS, input_ports
        )

        # Initialize parent IONode with expression and input ports
        super().__init__(
            expression=expression, input_ports=input_ports, **kwargs
        )

    def setup(
        self, data: dict[str, np.ndarray], port_context_in: dict[str, dict]
    ) -> dict[str, dict]:
        """Setup Equation node and determine output dimensionality.

        Creates pseudo input data based on input context, runs the computation
        to determine output shape, and builds output context with correct
        channel count. This handles dimensionality changes from matrix
        operations.

        Args:
            data: Initial data dictionary for port configuration.
            port_context_in: Input port context with channel counts,
                sampling rates, and frame sizes.

        Returns:
            Output port context with validated configuration and computed
            channel count based on expression output shape.
        """
        # Get reference values from first input port
        first_port = list(port_context_in.keys())[0]
        first_context = port_context_in[first_port]

        frame_size = first_context.get(Constants.Keys.FRAME_SIZE, 1)

        # Create pseudo input data based on input context for each port
        pseudo_data = {}
        for port_name in self._port_names:
            if port_name in port_context_in:
                # Port with context - use its channel count and frame size
                ctx = port_context_in[port_name]
                cc = ctx.get(Constants.Keys.CHANNEL_COUNT, 1)
                fsz = ctx.get(Constants.Keys.FRAME_SIZE, frame_size)
                pseudo_data[port_name] = np.zeros((fsz, cc))
            else:
                # Port without context (e.g., weight matrix passed in data)
                # Use the actual data shape if available
                if port_name in data:
                    pseudo_data[port_name] = data[port_name]
                else:
                    # Fallback: assume scalar
                    pseudo_data[port_name] = np.zeros((1,))

        # Run computation with pseudo data to determine output shape
        pseudo_result = self.step(pseudo_data)
        output_data = pseudo_result[PORT_OUT]

        # Determine output channel count from result shape
        if output_data.ndim == 1:
            # 1D output: each sample produces one value
            output_channel_count = 1
        elif output_data.ndim >= 2:
            # 2D output: (samples, channels)
            output_channel_count = output_data.shape[1]

        # Call parent setup to get base context
        port_context_out = super().setup(data, port_context_in)

        # Override channel count in output context based on computed shape
        unit = self.config.get(self.Configuration.OptionalKeys.UNIT)
        for port_name in port_context_out:
            context = port_context_out[port_name]
            context[Constants.Keys.CHANNEL_COUNT] = output_channel_count
            # Whatever the inputs were in, the expression decides what
            # the output is in, and only the author knows.
            context.pop(Constants.Keys.CHANNEL_UNITS, None)
            if unit is not None:
                context[Constants.Keys.CHANNEL_UNITS] = [
                    unit
                ] * output_channel_count

        return port_context_out

    def step(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Apply mathematical expression to input data.

        Evaluates compiled function on current frame of input data in the
        order of sorted variable names from expression.

        Args:
            data: Dictionary with input data arrays for each expression
                variable. Keys are variable names, values are NumPy arrays.

        Returns:
            Dictionary with expression evaluation result on output port.
        """
        # Collect input data in the order expected by the compiled function
        inputs = [data[name] for name in self._port_names]

        # Apply the mathematical function to the input data
        result = self._func(*inputs)

        # Return result in output port format
        return {PORT_OUT: result}
