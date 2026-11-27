"""Local table provenance and bounded reranking on synthetic issuers, years and financial reports."""
import ast
import os
import unittest
from unittest.mock import patch

import run_ablation as ab
os.environ["PYTHON_DOTENV_DISABLED"]="1"
v=ab.load_candidate(ab.materialize("V8"))
p=ab.load_candidate(ab.materialize("V7"))
A="Cobalt Quay Ltd."
B="Jasper Winds Inc."
YEAR=2034


def ask(item):
    return f"What was Cobalt Quay's {item} in FY2034?"


def tab(label,value="210",cap="Consolidated income statement (USD millions)",head="FY2034A"):
    return f"{cap}\nMetric | {head}\n{label} | {head}: {value}"


def doc(body,company=A):
    return v.Document(page_content=body,metadata=dict(source=company+".html",company=company,
                      fiscal_year=YEAR,doc_type="annual_report"))


def match(q,body):
    return bool(v._row_witness(body,v._row_intent(q,v.parse_query(q))))


class FinancialRowTests(unittest.TestCase):
    def test_sales_amount_and_share_or_growth(self):
        self.assertTrue(match(ask("revenue"),tab("Sales")))
        for label,value in (("Share of revenue","12%"),("Revenue growth","1.2%"),("Sales","13%")):
            self.assertFalse(match(ask("revenue"),tab(label,value)))
        self.assertTrue(match(ask("sales growth"),tab("Revenue growth","4%")))

    def test_margin_and_profit_are_different(self):
        for money,ratio in (("gross profit","gross margin"),("operating income","operating profit margin")):
            self.assertFalse(match(ask(money),tab(ratio,"42%")))
            self.assertFalse(match(ask(ratio),tab(money)))
            self.assertTrue(match(ask(ratio),tab(ratio,"42%")))

    def test_inventory_and_risk_prose(self):
        self.assertTrue(match(ask("inventory"),tab("Inventories",cap="Group balance sheet (GBP thousands)")))
        self.assertFalse(match(ask("inventory"),"A weak market may increase inventory to GBP 210 thousand."))

    def test_balance_flow_asset_subclasses(self):
        for q,row in (("cash balance","Operating cash flow"),("operating cash flow","Cash and cash equivalents"),
                      ("total assets","Total current assets"),("net accounts receivable","Trade receivables, gross")):
            self.assertFalse(match(ask(q),tab(row)))
        self.assertTrue(match(ask("operating cash flow"),tab("Net cash provided by operating activities")))

    def test_section_label_before_first_value_and_second_table_boundary(self):
        q = ask("total liabilities")
        table = ("Group balance sheet (EUR thousands)\nMetric | FY2034A\nLiabilities\n"
                 "Current liabilities\nTotal liabilities | FY2034A: 72")
        self.assertTrue(match(q, table))
        self.assertFalse(match(q, table.replace("Current liabilities\n", "Metric | FY2034A\n")))

    def test_scope_must_be_bound_to_the_same_table(self):
        q=ask("Lantern segment revenue")
        self.assertTrue(match(q,tab("Lantern",cap="Sales by segment (USD millions)")))
        for cap in ("Revenue by region (USD millions)","Net profit by segment (USD millions)","Peer valuation"):
            self.assertFalse(match(q,tab("Lantern",cap=cap)))
        self.assertFalse(match(ask("total revenue"),tab("Lantern",cap="Sales by segment (USD millions)")))
        self.assertFalse(match(q,tab("Glass",cap="Revenue by segment (USD millions)")))

    def test_cash_flow_adjustments_and_percent_caption(self):
        cap="Consolidated cash flow statement (USD millions)"
        for item in ("inventory","borrowings","cash balance"):
            self.assertFalse(match(ask(item),tab(item,cap=cap)))
        q=ask("Lantern segment revenue")
        self.assertFalse(match(q,tab("Lantern",cap="Revenue by segment (% of sales)")))
        self.assertFalse(match(q,tab("Lantern",cap="Revenue by segment (USD millions)").replace("Metric |","Region |")))

    def test_geography_and_customer_scope(self):
        q="How much revenue did Cobalt Quay generate in Amber Coast in FY2034?"
        self.assertTrue(match(q,tab("Amber Coast",cap="Revenue by region (USD millions)")))
        self.assertFalse(match(q,tab("Ivory Coast",cap="Revenue by region (USD millions)")))
        self.assertFalse(match(ask("largest customer revenue"),tab("Revenue")))

    def test_measure_and_currency(self):
        self.assertTrue(match(ask("diluted EPS"),tab("Diluted earnings per share","1.10")))
        self.assertFalse(match(ask("basic EPS"),tab("Diluted EPS","1.10")))
        self.assertTrue(match(ask("headcount"),tab("Employees","40",cap="Financial summary (people)")))
        q="What was Cobalt Quay's revenue for FY2034 in USD millions?"
        self.assertFalse(match(q,tab("Revenue",cap="Consolidated income statement (EUR millions)")))
        self.assertFalse(match(q,tab("Revenue",cap="Consolidated income statement (USD thousands)")))
        self.assertFalse(match(ask("sales"),tab("Sales",cap="Consolidated income statement (percent)")))

    def test_year_and_column_path_provenance(self):
        q=ask("net income")
        cap="Financial summary (USD millions)"
        text=cap+"\nMetric | Actual | Forecast\nMetric | FY2034A | FY2035E\nNet profit | Actual / FY2034A: 54 | Forecast / FY2035E: 61"
        self.assertTrue(match(q,text))
        self.assertFalse(match(q,text.replace("Actual / FY2034A:", "Division C / FY2034A:")))
        self.assertFalse(match(q,tab("Net profit",head="FY2033A")))
        self.assertFalse(match(q,tab("Net profit",head="FY2034E")))

    def test_new_caption_blank_or_missing_header_breaks_binding(self):
        q=ask("Lantern segment revenue")
        first=tab("Glass",cap="Revenue by segment (USD millions)")
        row="Lantern | FY2034A: 9"
        for other in ("\n\n","\nInventory by segment\nMetric | FY2034A\n","\nMetric | FY2034A\n"):
            self.assertFalse(match(q, first+other+row))
        self.assertFalse(match(q,row))

    def test_unknown_and_nonfinancial_questions_fall_back(self):
        docs=[doc(tab("Revenue")),doc("The Chief Financial Officer is Taylor West.")]
        for q in (ask("compressor duty cycle"),"Who audited Cobalt Quay in FY2034?","Who was Cobalt Quay's CFO?"):
            self.assertFalse(match(q,docs[0].page_content))
            index=v.build_index(docs)
            self.assertEqual(list(map(id,v.retrieve(index,q))),list(map(id,p.retrieve(index,q))))

    def test_saturating_and_bounded_score(self):
        docs=[doc(tab("Revenue")) for _ in range(6)]
        parsed=v.parse_query(ask("revenue"))
        for scores in ([0]*6,[-10]*6,[-4,-3,-2,-1,0,80]):
            order=v._type_order(docs,list(range(6)),scores,parsed,None,{0,1})
            if len(set(scores))==1:
                self.assertEqual(order,list(range(6)))
            else:
                self.assertEqual(order[0],5)
        self.assertEqual(v._row_witness(docs[0].page_content,v._row_intent(ask("revenue"),parsed)),
                         v._row_witness((docs[0].page_content+"\n")*5,v._row_intent(ask("revenue"),parsed)))

    def test_identity_pair_quota_gate_and_no_external_access(self):
        docs=[doc(tab("Total assets"),name) for name in [A]*6+[B]*4]
        q="Which company had more total assets in FY2034: Cobalt Quay or Jasper Winds?"
        before=[(c.page_content,dict(c.metadata)) for c in docs]
        index=v.build_index(docs)
        with patch("builtins.open",side_effect=AssertionError),patch.object(v,"make_llm",side_effect=AssertionError):
            kept=v.retrieve(index,q)
            self.assertEqual(len(kept),5)
            self.assertEqual(len(set(map(id,kept))),5)
            self.assertTrue(set(map(id,kept))<=set(map(id,docs)))
            self.assertEqual(sorted([sum(c.metadata["company"]==n for c in kept) for n in (A,B)]),[2,3])
            missing="What was Obsidian Forge's revenue in FY2034?"
            self.assertEqual(v.retrieve(index,missing),[])
        self.assertEqual(before,[(c.page_content,c.metadata) for c in docs])

    def test_original_functions_and_shell(self):
        def funcs(ver):
            return {f.name:ast.dump(f) for f in ast.parse(ab.materialize(ver)).body if isinstance(f,ast.FunctionDef)}
        parent,child=funcs("V7"),funcs("V8")
        self.assertEqual({k for k in parent if parent[k]!=child[k]},{"retrieve","_type_order"})
        for ver in ab.VERSIONS:
            self.assertEqual(ab.protected(ab.materialize(ver)),ab.protected(ab.materialize("V7")))
