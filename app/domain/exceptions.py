"""Domain errors. The API layer maps each one to an HTTP status in a single place."""


class PortfolioError(Exception):
    """Base class for every expected error in the domain."""


class InvalidReturnsDataError(PortfolioError):
    """The returns data cannot be used (empty, too short, non numeric...)."""


class InvalidConstraintsError(PortfolioError):
    """A constraint value is out of its valid range (e.g. negative risk)."""


class InfeasibleConstraintsError(PortfolioError):
    """The constraints are valid one by one, but no portfolio satisfies all of them."""


class OptimizationFailedError(PortfolioError):
    """The numerical solver did not converge."""
