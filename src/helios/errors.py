"""Separate faults that must stop a run from faults that may be retried."""


class HarnessFault(RuntimeError):
    """A bug, a configuration error or a broken invariant. It fails the run and is never retried."""


class RecoverableFault(RuntimeError):
    """A model, provider, storage or tool failure. Another attempt may succeed."""


class ToolArgumentError(ValueError):
    """Raised by a tool when its arguments are wrong, so that repeating the call cannot help."""


# An exception of one of these types means that code is wrong, wherever it was raised.
_BUGS = (
    AssertionError,
    AttributeError,
    ImportError,
    NameError,
    NotImplementedError,
    TypeError,
)


def describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def classify(
    exc: Exception, *, from_provider: bool = False, known: tuple[type[Exception], ...] = ()
) -> HarnessFault | RecoverableFault:
    """Map an exception to its family.

    ``from_provider`` says that the exception came out of a model call. Providers raise many types
    that we cannot list, so there only an evident bug is fatal. Everywhere else the burden is
    reversed: only a type known to be transient is recoverable.
    """
    if isinstance(exc, HarnessFault | RecoverableFault):
        return exc
    if from_provider:
        recoverable = not isinstance(exc, _BUGS)
    else:
        # OSError includes TimeoutError and ConnectionError.
        recoverable = isinstance(exc, (OSError, *known))
    return RecoverableFault(describe(exc)) if recoverable else HarnessFault(describe(exc))
