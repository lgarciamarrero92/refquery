"""RefQuery: Stage I training and NILMTK-compatible Stage II/III adaptation."""

from .refquery_stage_i import RefQuery as StageIRefQuery
from .refquery_stage_ii_iii import RefQuery as RefQuery

__all__ = ["StageIRefQuery", "RefQuery"]
