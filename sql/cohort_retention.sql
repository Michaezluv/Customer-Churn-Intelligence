-- Cohort retention by tenure stage and contract type
SELECT
    CASE
        WHEN tenure <= 3 THEN 'New (0-3 mo)'
        WHEN tenure <= 12 THEN 'Growing (4-12)'
        WHEN tenure <= 36 THEN 'Established (13-36)'
        ELSE 'Mature (37+)'
    END AS cohort,
    Contract,
    COUNT(*) AS cohort_size,
    SUM(1 - ChurnFlag) AS retained,
    ROUND(100.0 * SUM(1 - ChurnFlag) / COUNT(*), 2) AS retention_pct,
    ROUND(AVG(clv_proxy), 2) AS avg_clv_proxy,
    ROUND(SUM(CASE WHEN ChurnFlag = 1 THEN MonthlyCharges * 12 ELSE 0 END), 2)
        AS revenue_at_risk_12m
FROM customers
GROUP BY 1, Contract
ORDER BY cohort, Contract;
