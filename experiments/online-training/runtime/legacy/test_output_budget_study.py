import unittest
from run_output_budget_study import MANDATORY_COST_FIELDS,validate_cost_record

class OutputBudgetAccountingTests(unittest.TestCase):
 def test_persisted_total_includes_materialization_and_context_not_diagnostics(self):
  row={key:i+1. for i,key in enumerate(MANDATORY_COST_FIELDS)}
  row['mandatory_update_administration_seconds']=28.
  row['diagnostic_dev_seconds']=1000.;row['current_score_seconds']=100.
  self.assertEqual(validate_cost_record(row),28.)
  row['mandatory_update_administration_seconds']-=row['postupdate_materialization_seconds']
  with self.assertRaises(ValueError):validate_cost_record(row)
 def test_missing_or_invalid_components_rejected(self):
  row={key:0. for key in MANDATORY_COST_FIELDS};row['mandatory_update_administration_seconds']=0.
  self.assertEqual(validate_cost_record(row),0.)
  del row['context_preparation_seconds']
  with self.assertRaises(KeyError):validate_cost_record(row)

if __name__=='__main__':unittest.main()
