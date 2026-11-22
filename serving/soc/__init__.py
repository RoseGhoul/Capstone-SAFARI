"""
SAFARI Stage D1 — Financial Fraud SOC Dashboard MVP Backend Package.

Provides strictly separated synthetic-demo-first SOC event ingestion, alert triage,
case investigation persistence (SQLite), honest multi-model monitoring, FL/governance
read-only visibility, and isolated synthetic NPA / live APP workbench endpoints.
"""

from .router import router as soc_router

__all__ = ["soc_router"]
