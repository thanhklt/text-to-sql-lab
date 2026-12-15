import unittest

from metrics import evaluate_sql


class TestMetrics(unittest.TestCase):
    def test_vietnamese_qualified_names(self):
        sql = ('SELECT "nhà hàng"."tên" FROM "nhà hàng" JOIN "địa điểm" '
               'ON "nhà hàng"."id" = "địa điểm"."id nhà hàng"')
        gold = 'select t1.tên from nhà hàng as t1 join địa điểm as t2 on t1.id=t2.id nhà hàng'
        self.assertTrue(evaluate_sql(sql, gold, "restaurants")["em"])

    def test_table_aliases(self):
        gold = "select t1.id from staff t1 join dept t2 on t1.dept=t2.id"
        for sql in ("select s.id from staff as s join dept d on s.dept=d.id",
                    "select staff.id from staff join dept on staff.dept=dept.id"):
            scores = evaluate_sql(sql, gold)
            for key in ("em", "em_novalue", "component"):
                self.assertTrue(scores[key])

    def test_single_table(self):
        self.assertTrue(evaluate_sql("select e.id from emp e", "select id from emp")["em"])

    def test_self_join(self):
        sql = "select e.id from emp e join emp m on e.manager=m.id"
        gold = "select t1.id from emp t1 join emp t2 on t1.manager=t2.id"
        self.assertTrue(evaluate_sql(sql, gold)["em"])
        self.assertFalse(evaluate_sql(sql.replace("e.id", "m.id"), gold)["component"])

    def test_correlated_subquery(self):
        sql = "select a.id from emp a where exists (select 1 from emp b where b.id=a.manager)"
        gold = "select x.id from emp x where exists (select 1 from emp y where y.id=x.manager)"
        self.assertTrue(evaluate_sql(sql, gold)["em"])
        self.assertFalse(evaluate_sql(sql.replace("a.manager", "b.manager"), gold)["em"])

    def test_alias_shadowing(self):
        sql = "select a.id from emp a where exists (select 1 from emp a where a.id=1)"
        gold = "select x.id from emp x where exists (select 1 from emp y where y.id=1)"
        self.assertTrue(evaluate_sql(sql, gold)["em"])

    def test_lowercase_and_trim(self):
        result = evaluate_sql(" \nSELECT a FROM t WHERE x='HÀ NỘI'  ",
                              "\tselect A from T where x='hà nội'\n")
        for metric in ("em", "em_novalue", "component"):
            self.assertTrue(result[metric])

    def test_normalized_identifiers(self):
        result = evaluate_sql('SELECT COUNT(*) FROM "tội phạm";',
                              'select count ( * ) from tội phạm', 'perpetrator')
        self.assertTrue(result["em"])
        self.assertTrue(result["component"])

    def test_underscore_is_significant(self):
        result = evaluate_sql('select * from nhà_hàng', 'select * from nhà hàng', 'restaurants')
        self.assertFalse(result["em"])
        self.assertFalse(result["component"])

    def test_values(self):
        result = evaluate_sql("select x from t where y=-2 and z='Hanoi'",
                              "select x from t where y=3 and z='Hue'")
        self.assertFalse(result["em"])
        self.assertTrue(result["em_novalue"])
        self.assertFalse(result["component"])
        self.assertFalse(result["clauses"]["where"])

    def test_projection_set(self):
        result = evaluate_sql("select a,b from t", "select b,a from t")
        self.assertFalse(result["em"])
        self.assertTrue(result["component"])

    def test_missing_clause(self):
        result = evaluate_sql("select a from t", "select a from t order by a")
        self.assertFalse(result["component"])
        self.assertFalse(result["clauses"]["order"])

    def test_identifiers_are_not_values(self):
        self.assertFalse(evaluate_sql('select "a" from t', 'select "b" from t')["em_novalue"])

    def test_predicate_set(self):
        result = evaluate_sql("select a from t where x=1 and y=2",
                              "select a from t where y=2 and x=1")
        self.assertTrue(result["component"])
