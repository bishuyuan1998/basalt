"""Standalone regression tests for ThinkWatch 5-gram and longer-span progress checks."""
from __future__ import annotations

import json
import re
import unittest

from serve.service_think import ThinkWatch


class ThinkWatchNgramTest(unittest.TestCase):
    @staticmethod
    def _replay(text: str, limit: int = 256):
        vocab: dict[str, int] = {}
        w = ThinkWatch(limit)
        for idx, piece in enumerate(re.findall(r"\w+|[^\w]", text), 1):
            tid = vocab.setdefault(piece, len(vocab) + 1)
            w.token(tid, True)
            w.stagnated(piece, True, 0)
            hit = w.looping(limit)
            if hit:
                return idx, hit
        return None

    def test_watch_history_expires_and_resets_after_reasoning(self):
        """A long passage expires once pushed past history, repeats immediately, and resets after leaving reasoning."""
        w = ThinkWatch(256)
        passage = list(range(1000, 1640))
        filler = list(range(10000, 10000 + w._history + w._window + 256))
        for t in passage + filler + passage:
            w.token(t, True)
            self.assertEqual(w.looping(256), "")
        hit = ""
        for t in passage + passage:
            w.token(t, True)
            hit = w.looping(256)
            if hit:
                break
        self.assertIn("5-grams", hit)
        w.token(4, False)
        for t in passage:
            w.token(t, True)
            self.assertEqual(w.looping(256), "")

    def test_long_records_sql_and_prose_progress_vs_repeats(self):
        """Structured records, SQL statements, and numbered prose advance freely, while repeats still stop."""
        # 1. Compact JSON records > 512 chars whose changing field (`invoice_id`) appears after char 512
        pad = {f"field_{j:02d}": f"constant_value_{j:02d}_payload" for j in range(18)}
        long_distinct = [json.dumps({**pad, "invoice_id": i}, separators=(",", ":")) for i in range(40)]
        self.assertGreater(len(long_distinct[0]), 550)
        self.assertIsNone(self._replay(", ".join(long_distinct)))
        self.assertIsNone(self._replay(",\n".join(long_distinct)))
        long_dup = [long_distinct[0]] * 40
        self.assertIsNotNone(self._replay(", ".join(long_dup)))
        self.assertIsNotNone(self._replay(",\n".join(long_dup)))

        # 2. Single-line space-separated SQL statements advancing on account_id vs identical repeat control
        sql_tmpl = (
            "UPDATE accounts SET state = 'processed', updated_at = CURRENT_TIMESTAMP "
            "WHERE tenant_id = 42 AND account_id = %d AND state = 'pending' AND deleted_at IS NULL "
            "AND billing_country = 'US' AND last_login_at IS NOT NULL AND email_verified = TRUE "
            "AND created_at < CURRENT_TIMESTAMP - INTERVAL '30 days' "
            "AND EXISTS (SELECT 1 FROM payments WHERE payments.account_id = accounts.id "
            "AND payments.state = 'settled');"
        )
        self.assertIsNone(self._replay(" ".join(sql_tmpl % i for i in range(60))))
        self.assertIsNotNone(self._replay(" ".join(sql_tmpl % 0 for _ in range(60))))

        # 3. Nested JSON wrapper `{"accounts": [...]}` and quoted brace `comment="{"` plus repeat controls
        def make_accounts(same_id=False, comment="sync"):
            return [dict(account_id=0 if same_id else i, state="processed", updated_at="2026-12-01T00:00:00Z",
                         payment_status="settled", source="invoices", amount=55.20,
                         billing_country="US", email_verified=True, tenant_id=42,
                         deleted_at=None, comment=comment) for i in range(100)]

        self.assertIsNone(self._replay(json.dumps({"accounts": make_accounts(False, "sync")})))
        self.assertIsNotNone(self._replay(json.dumps({"accounts": make_accounts(True, "sync")})))
        self.assertIsNone(self._replay(json.dumps(make_accounts(False, "{"))))
        self.assertIsNotNone(self._replay(json.dumps(make_accounts(True, "{"))))
        self.assertIsNone(self._replay(json.dumps({"accounts": make_accounts(False, '{"k":"}"}')})))
        self.assertIsNotNone(self._replay(json.dumps({"accounts": make_accounts(True, '{"k":"}"}')})))

        # 4. Unmatched '"' before rows (e.g. inch mark) and single-quoted '{' in SQL rows, plus repeat controls
        self.assertIsNone(self._replay('The 27" monitor rows: ' + json.dumps(make_accounts(False, "sync"))))
        self.assertIsNotNone(self._replay('The 27" monitor rows: ' + json.dumps(make_accounts(True, "sync"))))
        self.assertIsNone(self._replay('The 27" monitor rows: ' + " ".join(sql_tmpl % i for i in range(100))))
        self.assertIsNotNone(self._replay('The 27" monitor rows: ' + " ".join(sql_tmpl % 0 for _ in range(100))))
        sql_brace = sql_tmpl.replace("state = 'processed'", "state = '{'")
        self.assertIsNone(self._replay(" ".join(sql_brace % i for i in range(100))))
        self.assertIsNotNone(self._replay(" ".join(sql_brace % 0 for _ in range(100))))

        # 5. Constant JSON payload inside advancing SQL INSERT statements + constant-ID repeat control
        sql_json = (
            'INSERT INTO events (id, kind, payload) VALUES '
            "(%d, 'signup', '{\"plan\": \"basic\", \"source\": \"web\", \"region\": \"eu-west-1\", \"trial\": true}');"
        )
        self.assertIsNone(self._replay(" ".join(sql_json % i for i in range(1, 101))))
        self.assertIsNotNone(self._replay(" ".join(sql_json % 1 for _ in range(100))))

        # 6. Plain prose numbered sentences (all on one line and one per line) + identical repeat controls
        prose_row = (
            "Receipt %d shows that the tenant paid the landlord 1,500 dollars for the month in question, "
            "after the due date set in the lease, without any note about the late fee or the interest, "
            "so the amount still has to be checked against the bank statement. "
        )
        self.assertIsNone(self._replay("".join(prose_row % i for i in range(1, 101))))
        self.assertIsNone(self._replay("".join(prose_row.replace(". ", ".\n") % i for i in range(1, 101))))
        self.assertIsNotNone(self._replay("".join(prose_row % 1 for _ in range(100))))
        self.assertIsNotNone(self._replay("".join(prose_row.replace(". ", ".\n") % 1 for _ in range(100))))


if __name__ == "__main__":
    unittest.main()
