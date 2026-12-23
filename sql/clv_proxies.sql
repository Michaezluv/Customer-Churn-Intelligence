-- CLV proxy bands by internet service
SELECT
    CASE
        WHEN clv_proxy >= 3000 THEN 'High CLV'
        WHEN clv_proxy >= 1500 THEN 'Mid CLV'
        ELSE 'Low CLV'
    END AS clv_band,
    InternetService,
    COUNT(*) AS n_customers,
    ROUND(AVG(tenure), 1) AS avg_tenure,
    ROUND(AVG(MonthlyCharges), 2) AS avg_monthly,
    ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(SUM(clv_proxy), 2) AS total_clv_proxy
FROM customers
GROUP BY 1, InternetService
ORDER BY total_clv_proxy DESC;
