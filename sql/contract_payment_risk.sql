-- Contract × payment method risk and annual revenue at risk
SELECT
    Contract,
    PaymentMethod,
    COUNT(*) AS n_customers,
    SUM(ChurnFlag) AS n_churned,
    ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(AVG(MonthlyCharges), 2) AS avg_monthly,
    ROUND(SUM(CASE WHEN ChurnFlag = 1 THEN MonthlyCharges * 12 ELSE 0 END), 2)
        AS annual_revenue_at_risk
FROM customers
GROUP BY Contract, PaymentMethod
ORDER BY churn_rate_pct DESC;
