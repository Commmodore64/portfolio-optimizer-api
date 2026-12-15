"""Domain errors. The API layer maps each one to an HTTP status."""


class PortfolioError(Exception):
    """Base class for every expected error in the domain."""


class InvalidReturnsDataError(PortfolioError):
    """The returns matrix cannot be used (empty, too short, non numeric...)."""


class InfeasibleConstraintsError(PortfolioError):
    """No portfolio satisfies the requested constraints."""


class OptimizationFailedError(PortfolioError):
    """The numerical solver did not converge."""
