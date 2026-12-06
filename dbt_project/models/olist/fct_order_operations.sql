{{ config(materialized='table') }}
with items as (
    select i.order_id, count(*) as item_count,
        count(distinct i.seller_id) as seller_count,
        sum(i.price) as merchandise_value, sum(i.freight) as freight_value,
        case when count(p.weight_g) = count(*) then sum(p.weight_g) end as weight_g,
        case when count(p.length_cm*p.width_cm*p.height_cm) = count(*) then sum(p.length_cm*p.width_cm*p.height_cm) end as volume_cm3,
        count(distinct p.product_category_name) as category_count,
        case when count(distinct p.product_category_name)=1 then min(p.product_category_name) else 'mixed_or_unknown' end as category,
        case when count(s.state)=count(*) then sum(case when s.state=c.state then 1 else 0 end)::double/count(*) end as local_item_share
    from {{ ref('stg_order_items_olist') }} i
    join {{ ref('stg_orders_olist') }} o using(order_id)
    join {{ ref('dim_customers') }} c using(customer_id)
    left join {{ ref('stg_products_olist') }} p using(product_id)
    left join {{ ref('stg_sellers_olist') }} s using(seller_id)
    group by i.order_id
), reviews as (
    select order_id, avg(review_score) as review_score
    from {{ ref('stg_order_reviews_olist') }}
    group by order_id
)
select o.order_id, o.order_purchase_ts as purchased, o.order_status,
    c.state as customer_state,
    date_diff('day', o.order_purchase_ts::date, o.estimated_delivery_date) as promised_days,
    date_diff('day', o.estimated_delivery_date, o.delivered_customer_ts::date) as delay_days,
    i.* exclude(order_id), r.review_score
from {{ ref('stg_orders_olist') }} o
join items i using(order_id)
join {{ ref('dim_customers') }} c using(customer_id)
left join reviews r using(order_id)
