"""Durable single-host reservation limits; not provider billing or token accounting."""
from dataclasses import dataclass
from contextlib import closing
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import sqlite3

from src.handlers.error_handler import BudgetError, ConfigError

MAX_AMOUNT = 10**12  # integer micro-USD, at most $1m
MAX_ATTEMPTS = 10**6
MAX_RATE = 10**12  # integer micro-USD per million tokens
TOKEN_LIMIT = 10**7


def _int(value, minimum, maximum, label):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ConfigError(f"Invalid budget {label}.")
    return value


@dataclass(frozen=True)
class Quote:
    """Operator-supplied exact-model planning rates and fixed input reservation.

    One USD = 1,000,000 micro-USD. Rates are micro-USD per million tokens.
    No default/current provider price is assumed.
    """
    provider: str
    model: str
    input_micro_usd_per_million: int
    output_micro_usd_per_million: int
    input_token_reservation: int

    def __post_init__(self):
        if self.provider not in ("gpt", "claude") or not isinstance(self.model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", self.model):
            raise ConfigError("Budget quote requires an exact provider and model.")
        _int(self.input_micro_usd_per_million, 1, MAX_RATE, "input rate")
        _int(self.output_micro_usd_per_million, 1, MAX_RATE, "output rate")
        _int(self.input_token_reservation, 1, TOKEN_LIMIT, "input reservation")

    def reserve_micro_usd(self, output_tokens: int) -> int:
        _int(output_tokens, 1, 8192, "output reservation")
        # Integer ceiling; avoids rounding down fractional micro-dollar charges.
        n = self.input_token_reservation * self.input_micro_usd_per_million + output_tokens * self.output_micro_usd_per_million
        amount = (n + 999_999) // 1_000_000
        return _int(amount, 1, MAX_AMOUNT, "request amount")


@dataclass(frozen=True)
class DailyLimits:
    attempts: int
    reserved_micro_usd: int

    def __post_init__(self):
        _int(self.attempts, 1, MAX_ATTEMPTS, "attempt limit")
        _int(self.reserved_micro_usd, 1, MAX_AMOUNT, "reserved amount limit")


@dataclass(frozen=True)
class Reservation:
    utc_day: str
    amount_micro_usd: int
    tenant_attempts: int
    tenant_reserved_micro_usd: int
    global_attempts: int
    global_reserved_micro_usd: int


_SCHEMA = (
    "CREATE TABLE budget_metadata (version INTEGER PRIMARY KEY CHECK(version=1))",
    """CREATE TABLE budget_global (
       day TEXT PRIMARY KEY, attempt_limit INTEGER NOT NULL, amount_limit INTEGER NOT NULL,
       attempts INTEGER NOT NULL DEFAULT 0 CHECK(attempts BETWEEN 0 AND attempt_limit),
       reserved INTEGER NOT NULL DEFAULT 0 CHECK(reserved BETWEEN 0 AND amount_limit))""",
    """CREATE TABLE budget_tenant (
       day TEXT NOT NULL, scope TEXT NOT NULL, attempt_limit INTEGER NOT NULL, amount_limit INTEGER NOT NULL,
       attempts INTEGER NOT NULL DEFAULT 0 CHECK(attempts BETWEEN 0 AND attempt_limit),
       reserved INTEGER NOT NULL DEFAULT 0 CHECK(reserved BETWEEN 0 AND amount_limit), PRIMARY KEY(day,scope))""",
    """CREATE TABLE budget_quote (
       day TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
       input_rate INTEGER NOT NULL, output_rate INTEGER NOT NULL, input_tokens INTEGER NOT NULL,
       PRIMARY KEY(day,provider,model))""",
)


def _utc_day():
    return datetime.now(timezone.utc).date().isoformat()


class SQLiteBudgetLedger:
    """SQLite file shared by trusted processes on one host.

    All reservations update tenant and global counters in one transaction. The
    file is deliberately not created using a remote/network path, and must be
    placed in an operator-controlled private directory on durable storage.
    """
    def __init__(self, path, *, initialize=False):
        try:
            if type(initialize) is not bool:
                raise ConfigError("Ledger initialization requires an explicit boolean.")
            self.path = Path(path).expanduser().absolute()
            if not self.path.name or self.path.name in (":memory:", "") or self.path.is_symlink():
                raise ConfigError("Budget ledger requires a private persistent file.")
            if not self.path.parent.is_dir() or (os.name == "posix" and self.path.parent.stat().st_mode & 0o077):
                raise ConfigError("Create a private ledger directory before enabling live calls.")
            # Explicit one-time provisioning; application startup will never
            # silently recreate a lost ledger or reset a day's reservations.
            if initialize:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                os.close(fd)
            if not self.path.is_file() or self.path.is_symlink() or (os.name == "posix" and self.path.stat().st_mode & 0o077):
                raise ConfigError("Budget ledger file must be private, regular and provisioned.")
            with closing(self._connect()) as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                if initialize:
                    for statement in _SCHEMA:
                        connection.execute(statement)
                    connection.execute("INSERT INTO budget_metadata VALUES(1)")
                self._validate_schema(connection)
        except ConfigError:
            raise
        except (OSError, TypeError, ValueError, sqlite3.Error):
            raise ConfigError("Unable to initialize private budget ledger.") from None

    @staticmethod
    def _validate_schema(connection):
        if connection.execute("SELECT version FROM budget_metadata").fetchall() != [(1,)]:
            raise ConfigError("Unsupported budget ledger schema.")
        for table in ("budget_global", "budget_tenant", "budget_quote"):
            connection.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchall()

    def _connect(self):
        connection = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=5)
        try:
            connection.execute("PRAGMA busy_timeout=5000")
            return connection
        except sqlite3.Error:
            connection.close()
            raise

    def reserve(self, scope: str, quote: Quote, tenant: DailyLimits, overall: DailyLimits, *, output_tokens: int) -> Reservation:
        # Opaque random identifier only: no email, name, prompt, credential, or output.
        if not isinstance(scope, str) or not re.fullmatch(r"[a-f0-9]{32,64}", scope):
            raise ConfigError("Budget tenant scope must be a stable opaque hex identifier.")
        if not isinstance(quote, Quote) or not isinstance(tenant, DailyLimits) or not isinstance(overall, DailyLimits):
            raise ConfigError("An explicit budget policy is required.")
        if tenant.attempts > overall.attempts or tenant.reserved_micro_usd > overall.reserved_micro_usd:
            raise ConfigError("Tenant limits cannot exceed the global budget.")
        amount = quote.reserve_micro_usd(output_tokens)
        try:
            if not self.path.is_file() or self.path.is_symlink() or (os.name == "posix" and (self.path.stat().st_mode & 0o077 or self.path.parent.stat().st_mode & 0o077)):
                raise BudgetError("Budget ledger unavailable; no request sent.")
            with closing(self._connect()) as c, c:
                c.execute("BEGIN IMMEDIATE")
                self._validate_schema(c)
                day = _utc_day()
                c.execute("INSERT OR IGNORE INTO budget_global(day,attempt_limit,amount_limit) VALUES(?,?,?)",
                          (day, overall.attempts, overall.reserved_micro_usd))
                c.execute("INSERT OR IGNORE INTO budget_tenant(day,scope,attempt_limit,amount_limit) VALUES(?,?,?,?)",
                          (day, scope, tenant.attempts, tenant.reserved_micro_usd))
                c.execute("INSERT OR IGNORE INTO budget_quote VALUES(?,?,?,?,?,?)",
                          (day, quote.provider, quote.model, quote.input_micro_usd_per_million, quote.output_micro_usd_per_million, quote.input_token_reservation))
                global_row = c.execute("SELECT attempt_limit,amount_limit,attempts,reserved FROM budget_global WHERE day=?", (day,)).fetchone()
                tenant_row = c.execute("SELECT attempt_limit,amount_limit,attempts,reserved FROM budget_tenant WHERE day=? AND scope=?", (day,scope)).fetchone()
                quote_row = c.execute("SELECT input_rate,output_rate,input_tokens FROM budget_quote WHERE day=? AND provider=? AND model=?", (day,quote.provider,quote.model)).fetchone()
                # All trusted workers must share a consistent daily policy. No
                # silent increases, alternate quotes, or resetting limits mid-day.
                if (global_row[:2] != (overall.attempts,overall.reserved_micro_usd)
                    or tenant_row[:2] != (tenant.attempts,tenant.reserved_micro_usd)
                    or quote_row != (quote.input_micro_usd_per_million,quote.output_micro_usd_per_million,quote.input_token_reservation)):
                    raise BudgetError("Budget policy changed during the UTC day; no request sent.")
                g_count, g_amount = global_row[2:]
                t_count, t_amount = tenant_row[2:]
                if (g_count >= overall.attempts or t_count >= tenant.attempts
                    or amount > overall.reserved_micro_usd - g_amount
                    or amount > tenant.reserved_micro_usd - t_amount):
                    raise BudgetError("Durable daily budget reached; no request sent.")
                c.execute("UPDATE budget_global SET attempts=attempts+1,reserved=reserved+? WHERE day=?", (amount,day))
                c.execute("UPDATE budget_tenant SET attempts=attempts+1,reserved=reserved+? WHERE day=? AND scope=?", (amount,day,scope))
                # Context manager commits on normal exit, rolls back on error.
                result = Reservation(day,amount,t_count+1,t_amount+amount,g_count+1,g_amount+amount)
            return result
        except BudgetError:
            # Context manager rolls back and closes; no retries.
            raise
        except (OSError, sqlite3.Error, TypeError):
            raise BudgetError("Budget ledger unavailable; no request sent.") from None


@dataclass(frozen=True)
class BudgetGuard:
    ledger: SQLiteBudgetLedger
    scope: str
    quote: Quote
    tenant: DailyLimits
    overall: DailyLimits

    def validate(self, provider: str, model: str, max_input_bytes: int):
        if not isinstance(self.ledger, SQLiteBudgetLedger) or not isinstance(self.quote, Quote) or not isinstance(self.tenant, DailyLimits) or not isinstance(self.overall, DailyLimits):
            raise ConfigError("Live calls require a durable explicit budget guard.")
        if not isinstance(self.scope, str) or not re.fullmatch(r"[a-f0-9]{32,64}", self.scope):
            raise ConfigError("Budget tenant scope must be a stable opaque hex identifier.")
        if self.quote.provider != provider or self.quote.model != model:
            raise ConfigError("Budget quote does not match the configured provider/model.")
        # Conservative reservation policy covers maximum input byte count plus
        # framing margin; it is still not an audited tokenization upper bound.
        if self.quote.input_token_reservation < max_input_bytes + 2048:
            raise ConfigError("Input token reservation must cover the configured maximum input bytes and framing margin.")
        if self.tenant.attempts > self.overall.attempts or self.tenant.reserved_micro_usd > self.overall.reserved_micro_usd:
            raise ConfigError("Tenant limits cannot exceed the global budget.")

    def reserve(self, provider: str, model: str, max_input_bytes: int, output_tokens: int):
        self.validate(provider, model, max_input_bytes)
        return self.ledger.reserve(self.scope,self.quote,self.tenant,self.overall,output_tokens=output_tokens)
