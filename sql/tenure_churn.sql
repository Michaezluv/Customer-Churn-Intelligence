-- Tenure-bucket churn rates and spend
SELECT
    CASE
        WHEN tenure <= 6 THEN '0-6'
        WHEN tenure <= 12 THEN '7-12'
        WHEN tenure <= 24 THEN '13-24'
        WHEN tenure <= 48 THEN '25-48'
        ELSE '49+'
    END AS tenure_bucket,
    COUNT(*) AS n_customers,
    SUM(ChurnFlag) AS n_churned,
    ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges,
    ROUND(AVG(clv_proxy), 2) AS avg_clv_proxy
FROM customers
GROUP BY 1
ORDER BY MIN(tenure);
