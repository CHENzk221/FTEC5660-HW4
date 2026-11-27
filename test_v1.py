"""Synthetic V1 contracts. B0 and V1 are always loaded from their own snapshots."""
import os
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
import run_ablation as ab

b0 = ab.load_candidate(ab.materialize("B0"))
v1 = ab.load_candidate(ab.materialize("V1"))


def table(headers, rows, caption="Amounts (EUR thousands)"):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return f"<table><caption>{caption}</caption><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def report(body, company="Sea Glass Inc."):
    return f"<html><body><h1>{company}</h1>\n<h2>Annual Report 2032</h2>\n{body}</body></html>"


class TableTests(unittest.TestCase):
    def test_blank_corner_and_dates_keep_units_and_original_values(self):
        cols = ["", "31 December 2032", "31 December 2031"]
        cap = "Settlement (USD millions)"
        html = table(cols, [["Receivables", "(1,234.50)", "$901.00"]], cap)
        result = v1.table_to_text(html)
        self.assertEqual(v1.table_score(result, {"caption": cap, "cells": [
            ["Receivables", cols[1], "(1,234.50)"], ["Receivables", cols[2], "$901.00"]]}), 1)
        self.assertNotIn("(1,234.50)$901.00", result)
        self.assertEqual(len([line for line in result.splitlines() if "Receivables" in line]), 1)

    def test_forecasts_empty_cells_and_percent(self):
        html = table(["Metric", "FY2030A","FY2031A","FY2032E","FY2033E"],
                     [["Yield", "7.30%", "", "9.1%", "–"]])
        line = next(s for s in v1.table_to_text(html).splitlines() if "Yield" in s)
        for item in ("FY2030A: 7.30%", "FY2031A:", "FY2032E: 9.1%", "FY2033E: –"):
            self.assertIn(item, line)
        self.assertNotIn("FY2031A: 9.1%", line)

    def test_header_spans_body_rowspan_and_group_heading(self):
        html = """<table><thead><tr><th rowspan="2">Office</th><th colspan="2">Headcount</th></tr>
        <tr><th>Actual</th><th>Estimate</th></tr></thead><tbody>
        <tr><th colspan="3">Northern sites</th></tr>
        <tr><th rowspan="2">Bay</th><td>101</td><td>112</td></tr>
        <tr><td>103</td><td>114</td></tr></tbody></table>"""
        lines = v1.table_to_text(html).splitlines()
        self.assertIn("Northern sites", lines)
        for first, second in (("101","112"), ("103","114")):
            self.assertTrue(any("Bay" in s and f"Headcount / Actual: {first}" in s
                                and f"Headcount / Estimate: {second}" in s for s in lines))

    def test_governance_without_explicit_thead(self):
        html = """<table><tr><th>Name</th><th>Title</th><th>In office since</th></tr>
          <tr><td>Ada Vale</td><td>Chief Financial Officer</td><td>2028</td></tr></table>"""
        self.assertIn("Ada Vale | Title: Chief Financial Officer | In office since: 2028", v1.table_to_text(html))

    def test_wide_rows_wrap_without_losing_columns(self):
        cols = [f"Period {n:02}" for n in range(35)]
        vals = [f"({n},123.80)" for n in range(35)]
        result = v1.table_to_text(table(["", *cols], [["Expense", *vals]]))
        data = [s for s in result.splitlines() if "Expense" in s]
        self.assertGreater(len(data), 1)
        self.assertTrue(all(len(s) <= 400 for s in data))
        for col, val in zip(cols, vals):
            self.assertTrue(any(f"{col}: {val}" in s for s in data))

    def test_indivisible_value_is_preserved(self):
        value = "X" * 405
        self.assertIn("Details | Terms: " + value, v1.table_to_text(table(["","Terms"], [["Details",value]])))

    def test_inline_markup_and_nonbreaking_numeric_separators(self):
        html = table(["","Recorded"], [["Balance","(<b>4</b>\u202f120.00)"]])
        self.assertIn("Recorded: (4\u202f120.00)", v1.table_to_text(html))


class IsolationTests(unittest.TestCase):
    def test_dom_order_and_verbatim_prose(self):
        cap = "Balances"
        t1 = table(["","FY2032"], [["Cash","123"]], cap)
        t2 = table(["","Officer"], [["Chair","Ada"]], "Board")
        html = report("prose A;  <b>inside</b>!" + t1 + "middle." + t2 + "end.")
        text = v1.chunk_document("sample.html", html)[0].page_content
        items = ["prose A;  inside!",cap,"Cash | FY2032: 123","middle.","Board","Chair | Officer: Ada","end."]
        positions = [text.index(s) for s in items]
        self.assertEqual(positions, sorted(positions))

    def test_no_table_matches_b0_exactly(self):
        html = report(("The newly appointed auditor signed the report.\n" * 250))
        self.assertEqual(b0.chunk_document("x",html), v1.chunk_document("x",html))

    def test_splitter_only_uses_this_document(self):
        html = report(table(["Item","Amount"], [[f"Category {i}",str(i)] for i in range(240)]))
        other = report(table(["Name","Role"], [["Other-Auditor","Reviewer"]]), "Other Group")
        chunks = v1.chunk_document("one",html)
        self.assertGreater(len(chunks),1)
        self.assertTrue(all(len(c.page_content)<=1500 and c.metadata["source"]=="one"
                            and "Other-Auditor" not in c.page_content for c in chunks))
        self.assertNotIn("Category 0",v1.chunk_document("two",other)[0].page_content)

    def test_prediction_is_offline_and_label_blind(self):
        example = report(table(["","Estimate"], [["Payout","84.0%"]]))
        with patch.object(Path,"open",side_effect=AssertionError("unexpected file read")), \
             patch.object(v1,"_chat",side_effect=AssertionError("model access")), \
             patch.object(v1,"generate",side_effect=AssertionError("generation")):
            p = ab.predict(v1,{"x":example},{"q":"What payout?"})
        self.assertIn("Estimate: 84.0%",p["rankings"]["q"][0].page_content)
        self.assertEqual(p["parsed"]["q"],{})

    def test_frozen_b0_and_unchanged_components(self):
        self.assertEqual(ab.digest(ab.materialize("B0")), "1285fb6ba6e329b5b71a9d7b54c78cb3bd6a2fc439a8a2d2eee642fb9c368d07")
        self.assertEqual(ab.protected(ab.materialize("B0")),ab.protected(ab.materialize("V1")))
        self.assertEqual(len(ab.protected(ab.materialize("V1"))),20449)
        for k in b0.EXPERIMENT_CONFIG.keys()-{"version","parent","text"}:
            self.assertEqual(v1.EXPERIMENT_CONFIG[k], b0.EXPERIMENT_CONFIG[k])
        import ast
        def function(source, name):
            return next(ast.dump(n) for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
        for name in ("report_metadata","parse_query","build_index","retrieve"):
            self.assertEqual(function(ab.materialize("B0"),name),function(ab.materialize("V1"),name))

if __name__ == "__main__":
    unittest.main()
