"""The tables a model's file gives its curves by, checked before a core reads one.

A step that puts a number through a curve reads the curve from a table, by the number cut to the table's range.
The cores cut the number and then read: a table shorter than its range would be read past its end, and a number
in one that the curve cannot give would be more than the step after it has room for (a sigmoid of 2^16 multiplies
a 16-bit value into 32 bits; a larger one does not stay there). A file that is a model's has each table at its
full length, as whole numbers within what its curve gives. One that is not is refused here, where either core
takes the table, with the same words.

A layer's feed-forward step has a table of its own for the curve its gate goes through, read the same way
(``of_layers``); where a model has experts, so have the experts beside a dense step, and the expert every
position goes through.

The cosines and sines a layer's heads are turned by are tables too, read by the position and the pair of
columns (``turnings``): theirs is a row for every position and a column for every pair a layer turns."""
import numpy as np

TOP = 2**15 - 1  # the limit of a value: the sigmoid and the fading's first table are read from -TOP to TOP
SLOWEST, FASTEST = -22 * 2**11, 4 * 2**11  # the logarithms of a rate, in 2^-11, the table of what a matrix keeps goes from and to
FARTHEST = 2560  # how far below the largest a score is told apart, in 2^-7: past it a score counts as one that far
ONE = 2**14  # a cosine or a sine of one, in a table of turnings
# each table: how many numbers it has, and the least and the most one of them may be
CURVES = {"sigmoid": (2 * TOP + 1, 0, 2**16),  # of 2^16
          "soft": (2 * TOP + 1, -(2**31), 2**31 - 1),  # the logarithm of a rate: any 32-bit number, cut to SLOWEST..FASTEST once a head's own is added
          "keep": (FASTEST - SLOWEST + 1, 0, 2**31 - 1),  # of 2^31, in 32 bits
          "exp": (FARTHEST + 1, 0, 2**16)}  # of 2^16: what a score counts for by how far it is below the largest
# ... and the least the first number of one may be: a score at the largest counts for something (the first of exp),
# or the parts a position's keys count for, which are divided by their sum, add up to nothing
FIRST_AT_LEAST = {"exp": 1}
OF_A_LAYER = (2 * TOP + 1, -TOP, TOP)  # the curve of a feed-forward step: read from -TOP to TOP, and a value itself


def given(arrays, name: str) -> np.ndarray:
    """The table called ``name`` as the file gives it. ValueError when the file has none, when it is not whole
    numbers at the table's full length, or when one of its numbers is outside what the curve gives."""
    table = _whole_within(arrays, name, *CURVES[name])
    if name in FIRST_AT_LEAST and int(table[0]) < FIRST_AT_LEAST[name]:
        raise ValueError(f"{name}: its first number is {int(table[0])}, and the curve gives at least {FIRST_AT_LEAST[name]} there: the file is not a model's")
    return table


def of_layers(arrays, layers: int, beside: bool, shared: bool) -> None:
    """Every layer's own curves, seen to be tables a core may read, as the file is opened: each layer's, the experts'
    own where they stand ``beside`` a dense step, and that of the expert every position goes through where the
    model has one (``shared``). ValueError as ``given`` raises it."""
    for layer in range(layers):
        for name in (f"{layer}.curve", *((f"{layer}.experts.curve",) if beside else ()), *((f"{layer}.shared.curve",) if shared else ())):
            _whole_within(arrays, name, *OF_A_LAYER)


def _whole_within(arrays, name: str, length: int, least: int, most: int) -> np.ndarray:
    if name not in arrays.keys():
        raise ValueError(f"{name}: the model reads this table and the file has none: the file is not a model's")
    table = np.asarray(arrays[name])
    if table.dtype.kind not in "iu" or table.shape != (length,):
        raise ValueError(f"{name}: a table of {length} whole numbers is read, and the file's is {table.dtype} of shape {table.shape}: the file is not a model's")
    low, high = int(table.min()), int(table.max())
    if low < least or high > most:
        raise ValueError(f"{name}: its numbers go from {low} to {high}, and the curve gives {least} to {most}: the file is not a model's")
    return table


def turnings(arrays, layouts) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The tables a model's layers turn their heads by, as the file gives them: by what follows "cos" and "sin"
    in their names (nothing, for the first), the cosines and the sines. ``layouts``: each layer's own sizes, which
    say how many of a head's columns it turns and by which table. ValueError unless each table named is there, a
    cosine and a sine for every position (as many as the first table has) and pair of columns, whole numbers
    within one either way; and unless a layer that turns finds a column in its table for every pair it turns."""
    found = {}
    for table in sorted({at.table for at in layouts}):
        cos, sin = (np.asarray(arrays[turn + table]) if turn + table in arrays.keys() else None for turn in ("cos", "sin"))
        if cos is None or sin is None:
            raise ValueError(f"cos{table}, sin{table}: the model's layers are turned by these tables and the file has not both: the file is not a model's")
        if cos.dtype.kind not in "iu" or sin.dtype.kind not in "iu" or cos.ndim != 2 or sin.ndim != 2:
            raise ValueError(f"cos{table}, sin{table}: tables of whole numbers, a row a position and a column a pair of columns, are read, and the file's are "
                             f"{cos.dtype} of shape {cos.shape} and {sin.dtype} of shape {sin.shape}: the file is not a model's")
        low, high = (min(int(turn.min()) for turn in (cos, sin) if turn.size), max(int(turn.max()) for turn in (cos, sin) if turn.size)) if cos.size or sin.size else (0, 0)
        if low < -ONE or high > ONE:
            raise ValueError(f"cos{table}, sin{table}: their numbers go from {low} to {high}, and a cosine or a sine is within {ONE} either way: the file is not a model's")
        found[table] = (cos, sin)
    positions = len(arrays["cos"]) if "cos" in arrays.keys() else 0  # (the first table says how long a text can be)
    for number, at in enumerate(layouts):
        if at.turned and not found[at.table][0].shape == found[at.table][1].shape == (positions, at.turned // 2):  # (a layer that turns nothing reads no table)
            raise ValueError(f"layer {number} turns {at.turned} columns of a head by the position, and its table of turnings (the file's 'cos{at.table}', 'sin{at.table}') "
                             f"is not of {positions} positions by {at.turned // 2} pairs of columns")
    return found
