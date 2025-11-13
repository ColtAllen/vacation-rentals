-- Feature engineering for ML model
-- Creates all features needed for location retrieval

{{
    config(
        materialized='table',
        tags=['features', 'ml']
    )
}}

with searches as (
    select * from {{ ref('fct_searches') }}
),

listings as (
    select * from {{ ref('stg_listings') }}
),

-- Aggregate neighborhood statistics
neighborhood_stats as (
    select
        neighborhood,
        count(*) as listing_count,
        avg(price_per_night) as avg_price,
        percentile_cont(0.5) within group (order by price_per_night) as median_price
    from listings
    group by neighborhood
),

features as (
    select
        -- IDs
        s.search_id,
        s.booking_id,
        s.user_id,

        -- Target variables (bounding box around booking)
        s.booked_latitude as target_lat,
        s.booked_longitude as target_lon,
        st_distance(s.search_geom, s.booked_geom) * 111.0 as search_booking_distance_km,

        -- Search context features
        s.search_latitude,
        s.search_longitude,
        s.search_year,
        s.search_month,
        s.search_dayofweek,

        -- User preference features
        s.preferred_room_type,
        s.preferred_property_type,
        s.price_per_night,

        -- Neighborhood features
        s.booked_neighborhood,
        coalesce(ns.listing_count, 0) as neighborhood_listing_count,
        coalesce(ns.avg_price, 0.0) as neighborhood_avg_price,
        coalesce(ns.median_price, 0.0) as neighborhood_median_price,

        -- Derived features
        case
            when s.search_dayofweek in (5, 6) then 1
            else 0
        end as is_weekend,

        case
            when s.search_month in (6, 7, 8) then 1
            else 0
        end as is_summer,

        -- Split assignment (deterministic based on search_id hash)
        case
            when abs(hash(s.search_id)) % 100 < 70 then 'train'
            when abs(hash(s.search_id)) % 100 < 85 then 'val'
            else 'test'
        end as split

    from searches s
    left join neighborhood_stats ns
        on s.booked_neighborhood = ns.neighborhood
)

select * from features
