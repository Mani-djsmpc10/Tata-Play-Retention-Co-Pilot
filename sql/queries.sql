-- Q1: successful recharge revenue by plan
SELECT p.plan_name, ROUND(SUM(r.amount_inr),0) AS revenue_inr,
       ROUND(AVG(r.amount_inr),2) AS average_recharge_inr,
       COUNT(DISTINCT s.subscriber_id) AS distinct_subscribers
FROM recharges r INNER JOIN subscribers s ON s.subscriber_id=r.subscriber_id
INNER JOIN plans p ON p.plan_id=s.plan_id
WHERE r.status='success' GROUP BY p.plan_name ORDER BY revenue_inr DESC;

-- Q2: subscribers with no successful recharge
SELECT s.subscriber_id, s.tenure_months FROM subscribers s
LEFT JOIN recharges r ON r.subscriber_id=s.subscriber_id AND r.status='success'
WHERE r.recharge_id IS NULL;

-- Q3: ranking within each city
WITH totals AS (
 SELECT s.subscriber_id,s.city,SUM(r.amount_inr) AS total
 FROM subscribers s JOIN recharges r ON r.subscriber_id=s.subscriber_id
 WHERE r.status='success' GROUP BY s.subscriber_id,s.city
)
SELECT subscriber_id,city,total,
 RANK() OVER(PARTITION BY city ORDER BY total DESC) AS rank_pos,
 DENSE_RANK() OVER(PARTITION BY city ORDER BY total DESC) AS dense_rank_pos,
 ROW_NUMBER() OVER(PARTITION BY city ORDER BY total DESC,subscriber_id) AS row_num
FROM totals ORDER BY city,rank_pos,subscriber_id;

-- Q4: running total for TP00010
SELECT recharge_id,recharge_date,amount_inr,
 SUM(amount_inr) OVER(ORDER BY recharge_date,recharge_id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_total
FROM recharges WHERE subscriber_id='TP00010' AND status='success'
ORDER BY recharge_date,recharge_id;
